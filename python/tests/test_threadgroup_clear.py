# Threadgroup scratch clearing in the Metal kernels.

import re
import unittest
from pathlib import Path

import mlx.core as mx
import mlx_tests

KERNELS = Path(__file__).resolve().parents[2] / "mlx/backend/metal/kernels"

# NAX kernels need an M5-class GPU and are not covered by this check.
EXCLUDED_PARTS = ("nax",)

ARRAY_DECL = re.compile(
    r"(?P<align>alignas\(\s*(?P<bytes>\d+)\s*\)\s*)?"
    r"threadgroup\s+[\w:<>,\s]+?\s+(?P<name>\w+)\s*\["
)
FUNCTION_HEADER = re.compile(r"\)\s*(const\s*)?$")
MACRO = re.compile(r"^[ \t]*#[ \t]*define(?:[^\n]*\\\n)*[^\n]*", re.M)
CLEAR_CALL = "clear_threadgroup_memory("
# A return before the clear must exit the whole threadgroup before it uses
# threadgroup memory. A comment above its if statement must say so.
UNIFORM_EXIT = "whole threadgroup returns here"


def blank(match):
    # Keep the line structure so that positions stay valid.
    return re.sub(r"[^\n]", " ", match.group(0))


def strip_comments(text):
    return re.sub(r"//[^\n]*|/\*.*?\*/", blank, text, flags=re.S)


def blocks(code):
    # Map each opening brace to its closing brace.
    pairs, stack = {}, []
    for index, char in enumerate(code):
        if char == "{":
            stack.append(index)
        elif char == "}":
            pairs[stack.pop()] = index
    return pairs


def enclosing(pairs, position):
    # The blocks that contain a position, innermost last.
    return sorted(
        (start, end) for start, end in pairs.items() if start < position < end
    )


def call_end(code, start):
    depth = 0
    for index in range(start, len(code)):
        if code[index] == "(":
            depth += 1
        elif code[index] == ")":
            depth -= 1
            if depth == 0:
                return index
    raise ValueError("unbalanced call")


def block_header(code, brace):
    return code[max(0, brace - 400) : brace]


def in_clear_scope(pairs, code, call, block):
    # The clear is in the declaring block or in an if constexpr directly in it.
    scope = enclosing(pairs, call)
    if scope[-1] == block:
        return True
    header = block_header(code, scope[-1][0])
    return (
        len(scope) > 1
        and scope[-2] == block
        and re.search(r"\bif\s+constexpr\s*\([^;{}]*$", header) is not None
    )


def last_if(before, end):
    # The position of the last if in the last statement of before, the code
    # that ends at position end.
    statement = re.split(r"[;{}]", before)[-1]
    matches = list(re.finditer(r"\bif\s*\(", statement))
    return end - len(statement) + matches[-1].start() if matches else None


def condition_start(code, pairs, position):
    # Find the if statement that holds the return, with or without braces.
    brace = enclosing(pairs, position)[-1][0]
    start = last_if(code[brace + 1 : position], position)
    if start is None:
        start = last_if(block_header(code, brace), brace)
    return start


def is_uniform_exit(text, code, pairs, position):
    # Read the comment lines above the if statement that holds the return.
    start = condition_start(code, pairs, position)
    if start is None:
        return False
    lines = text[:start].split("\n")[-4:-1]
    comment = " ".join(line.strip().lstrip("/").strip() for line in lines)
    return UNIFORM_EXIT in comment


def is_function(code, brace):
    header = block_header(code, brace)
    return bool(FUNCTION_HEADER.search(header)) and not re.search(
        r"\b(if|for|while|switch)\s*\([^;{}]*$", header
    )


def check_source(path):
    text = path.read_text()
    code = strip_comments(text)
    pairs = blocks(code)
    statements = MACRO.sub(blank, code)
    problems = []
    for match in ARRAY_DECL.finditer(code):
        line = code.count("\n", 0, match.start()) + 1
        name = match.group("name")
        where = f"{path.relative_to(KERNELS)}:{line} {name}"
        if match.group("bytes") != "16":
            problems.append(f"{where}: not declared alignas(16)")
        scope = enclosing(pairs, match.start())
        if not scope:
            problems.append(f"{where}: not in a block")
            continue
        block_start, block_end = scope[-1]
        clear = None
        for call in re.finditer(re.escape(CLEAR_CALL), code):
            if not match.end() < call.start() < block_end:
                continue
            if not in_clear_scope(pairs, code, call.start(), (block_start, block_end)):
                continue
            arguments = code[call.end() : call_end(code, call.end() - 1)]
            if re.search(rf"\b{name}\b", arguments):
                clear = call.start()
                break
        if clear is None:
            problems.append(f"{where}: no clear in the declaring block")
            continue
        functions = [s for s in scope if is_function(code, s[0])]
        body_start = functions[0][0] if functions else block_start
        for ret in re.finditer(r"\breturn\b", statements[body_start:clear]):
            position = body_start + ret.start()
            if is_uniform_exit(text, code, pairs, position):
                continue
            ret_line = code.count("\n", 0, position) + 1
            problems.append(f"{where}: return at line {ret_line} skips the clear")
    return problems


def kernel_sources():
    for path in sorted(KERNELS.rglob("*")):
        if path.suffix not in (".h", ".metal"):
            continue
        if any(part in path.name for part in EXCLUDED_PARTS):
            continue
        yield path


class TestThreadgroupClear(mlx_tests.MLXTestCase):
    @unittest.skipIf(not KERNELS.is_dir(), "kernel sources are not available")
    def test_kernel_sources_clear_threadgroup_arrays(self):
        problems, arrays = [], 0
        for path in kernel_sources():
            arrays += len(ARRAY_DECL.findall(strip_comments(path.read_text())))
            problems += check_source(path)
        self.assertGreater(arrays, 100)
        self.assertEqual(problems, [])

    @unittest.skipIf(not mx.metal.is_available(), "Metal is not available")
    def test_clear_zeroes_whole_arrays(self):
        # Odd sizes check the 16-byte body and the byte tail of each array.
        source = """
            alignas(16) threadgroup half a[37];
            alignas(16) threadgroup float b[5];
            alignas(16) threadgroup uchar c[3];
            alignas(16) threadgroup float4 d[9];
            const uint lid = thread_index_in_threadgroup;
            const uint n = threads_per_threadgroup.x;
            for (uint i = lid; i < 37; i += n) a[i] = half(i + 1);
            for (uint i = lid; i < 5; i += n) b[i] = -1.0f;
            for (uint i = lid; i < 3; i += n) c[i] = 0xff;
            for (uint i = lid; i < 9; i += n) d[i] = float4(i + 1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            clear_threadgroup_memory(lid, n, a, b, c, d);
            const uint total = sizeof(a) + sizeof(b) + sizeof(c) + sizeof(d);
            const uint base = threadgroup_position_in_grid.x * total;
            for (uint i = lid; i < total; i += n) {
              uint offset = i;
              threadgroup uchar* bytes = (threadgroup uchar*)a;
              if (offset >= sizeof(a)) {
                offset -= sizeof(a);
                bytes = (threadgroup uchar*)b;
                if (offset >= sizeof(b)) {
                  offset -= sizeof(b);
                  bytes = (threadgroup uchar*)c;
                  if (offset >= sizeof(c)) {
                    offset -= sizeof(c);
                    bytes = (threadgroup uchar*)d;
                  }
                }
              }
              out[base + i] = bytes[offset];
            }
        """
        kernel = mx.fast.metal_kernel(
            name="clear_threadgroup_memory_whole_arrays",
            input_names=[],
            output_names=["out"],
            source=source,
        )
        total = 37 * 2 + 5 * 4 + 3 + 9 * 16
        for threads in [1, 7, 16, 33, 256]:
            with self.subTest(threads=threads):
                groups = 3
                (out,) = kernel(
                    inputs=[],
                    grid=(threads * groups, 1, 1),
                    threadgroup=(threads, 1, 1),
                    output_shapes=[(groups * total,)],
                    output_dtypes=[mx.uint8],
                    init_value=0xAB,
                    stream=mx.gpu,
                )
                self.assertEqual(mx.sum(out != 0).item(), 0)


if __name__ == "__main__":
    mlx_tests.MLXTestRunner()
