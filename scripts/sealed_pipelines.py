#!/usr/bin/env python3
# Copyright © 2026 Apple Inc.
"""Build the GPU code for MLX sealed pipelines offline.

Input: pipeline recordings (mlx_metal_stop_pipeline_recording, schema
"mlx-metal-pipelines/1") and the precompiled mlx.metallib. Output:

  kernels.mlxpack      the generated kernel sources compiled to metallibs
  pipelines.mtlp-json  the Metal pipelines script for metal-tt
  <arch>.mtlarchive    one Metal binary archive for each GPU architecture
  manifest.json        sizes and SHA-256 of the files above

  python3 scripts/sealed_pipelines.py build --metallib mlx.metallib \\
      --arch applegpu_g17s --macos-version 27.0 --out out rec1.json rec2.json

The archives hold a copy of the AIR of each function they use. The tool
gives metal-tt a copy of mlx.metallib that has only the recorded functions
(metal-objcopy --keep-symbol), so an archive does not hold all of mlx.metallib.
Metal finds a pipeline by the AIR of its function, so the archive also hits
when MLX loads the functions from the full mlx.metallib.

The tool only uses xcrun metal, metallib, metal-objcopy and metal-tt. It runs
no GPU code.
"""

import argparse
import hashlib
import json
import os
import struct
import subprocess
import sys
import tempfile

SCHEMA = "mlx-metal-pipelines/1"
PACK_MAGIC = b"MLXKPACK"
PACK_VERSION = 1
DEFAULT_LABEL = "mlx"
MATH_MODES = {0: "safe", 1: "relaxed", 2: "fast"}
CONSTANT_TYPES = {
    "bool": "ConstantBool",
    "int": "ConstantInt",
    "uint": "ConstantUInt",
    "short": "ConstantShort",
    "ushort": "ConstantUShort",
    "float": "ConstantFloat",
}


class ToolError(Exception):
    pass


def source_key(source, math_mode):
    header = f"mlx-sealed-source-v1\n{math_mode}\n".encode()
    return hashlib.sha256(header + source.encode()).hexdigest()


def load_recordings(paths):
    """Merge recordings. Libraries are keyed by source hash and pipelines by
    (library, specialized name)."""
    libraries = {}
    pipelines = {}
    for path in paths:
        with open(path) as f:
            rec = json.load(f)
        if rec.get("schema") != SCHEMA:
            raise ToolError(f"{path}: schema is not {SCHEMA}")
        for lib in rec.get("libraries", []):
            key = lib["key"]
            if source_key(lib["source"], lib["math_mode"]) != key:
                raise ToolError(f"{path}: library {lib['name']} key mismatch")
            libraries.setdefault(key, lib)
        for p in rec.get("pipelines", []):
            if p.get("linked_functions"):
                raise ToolError(f"{path}: pipeline {p['name']} has linked functions")
            lib = p["library"]
            if lib != DEFAULT_LABEL and lib not in libraries:
                raise ToolError(
                    f"{path}: pipeline {p['name']} names unknown library {lib}"
                )
            id = (lib, p["name"])
            old = pipelines.get(id)
            if old is not None and (
                old["function"] != p["function"] or old["constants"] != p["constants"]
            ):
                raise ToolError(f"{path}: pipeline {p['name']} differs")
            pipelines.setdefault(id, p)
    return libraries, pipelines


def run(cmd, cwd=None):
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise ToolError(
            f"{' '.join(cmd)} failed ({proc.returncode}):\n{proc.stdout}{proc.stderr}"
        )


def compile_library(key, lib, workdir, deployment_target):
    src = os.path.join(workdir, f"{key}.metal")
    air = os.path.join(workdir, f"{key}.air")
    out = os.path.join(workdir, f"{key}.metallib")
    with open(src, "w") as f:
        f.write(lib["source"])
    math = MATH_MODES.get(lib["math_mode"])
    if math is None:
        raise ToolError(f"library {lib['name']}: unknown math mode")
    cmd = ["xcrun", "-sdk", "macosx", "metal", "-x", "metal", "-c", src]
    cmd += [f"-fmetal-math-mode={math}", "-Wno-everything", "-o", air]
    if deployment_target:
        cmd.append(f"-mmacosx-version-min={deployment_target}")
    run(cmd)
    cmd = ["xcrun", "-sdk", "macosx", "metallib", air, "-o", out]
    run(cmd)
    return out


def write_pack(entries, path):
    """entries: list of (key hex, bytes), sorted by key."""
    header = PACK_MAGIC + struct.pack("<II", PACK_VERSION, len(entries))
    index_size = len(entries) * (32 + 8 + 8)
    offset = len(header) + index_size
    index = b""
    for key, data in entries:
        index += bytes.fromhex(key) + struct.pack("<QQ", offset, len(data))
        offset += len(data)
    with open(path, "wb") as f:
        f.write(header)
        f.write(index)
        for _, data in entries:
            f.write(data)


def library_label(key):
    return DEFAULT_LABEL if key == DEFAULT_LABEL else f"g_{key}"


def prune_metallib(metallib, functions, out):
    """Copy metallib with only the given functions."""
    cmd = ["xcrun", "-sdk", "macosx", "metal-objcopy"]
    cmd += [f"--keep-symbol={f}" for f in sorted(functions)]
    cmd += [metallib, out]
    run(cmd)
    return out


def pipelines_script(metallib, library_paths, pipelines):
    paths = []
    if metallib:
        paths.append({"label": DEFAULT_LABEL, "path": os.path.abspath(metallib)})
    for key in sorted(library_paths):
        paths.append(
            {"label": library_label(key), "path": os.path.abspath(library_paths[key])}
        )
    specialized = []
    compute = []
    for (lib, name), p in sorted(pipelines.items()):
        base = f"alias:{library_label(lib)}#{p['function']}"
        if not p["constants"] and name == p["function"]:
            compute.append({"compute_function": base})
            continue
        label = f"s{len(specialized)}"
        values = []
        for c in p["constants"]:
            if c["type"] not in CONSTANT_TYPES:
                raise ToolError(f"pipeline {name}: constant type {c['type']}")
            values.append(
                {
                    "id_type": "FunctionConstantIndex",
                    "id": {"data": c["index"]},
                    "value_type": CONSTANT_TYPES[c["type"]],
                    "value": {"data": c["value"]},
                }
            )
        specialized.append(
            {
                "label": label,
                "function": base,
                "specialized_name": name,
                "constant_values": values,
            }
        )
        compute.append({"compute_function": f"alias:{label}#{name}"})
    return {
        "version": {"major": 0, "minor": 3, "sub_minor": 0},
        "libraries": {"paths": paths, "specialized_functions": specialized},
        "pipelines": {"compute_pipelines": compute},
    }


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build(args):
    # metal-tt runs in a temporary directory.
    args.out = os.path.abspath(args.out)
    args.metallib = os.path.abspath(args.metallib)
    libraries, pipelines = load_recordings(args.recordings)
    used = {lib for lib, _ in pipelines if lib != DEFAULT_LABEL}
    os.makedirs(args.out, exist_ok=True)
    workdir = os.path.join(args.out, "libraries")
    os.makedirs(workdir, exist_ok=True)

    library_paths = {}
    entries = []
    for key in sorted(libraries):
        path = compile_library(
            key, libraries[key], workdir, args.metal_deployment_target
        )
        library_paths[key] = path
        with open(path, "rb") as f:
            entries.append((key, f.read()))
    pack = os.path.join(args.out, "kernels.mlxpack")
    write_pack(entries, pack)

    functions = {
        p["function"] for (lib, _), p in pipelines.items() if lib == DEFAULT_LABEL
    }
    pruned = None
    if functions:
        pruned = prune_metallib(
            args.metallib, functions, os.path.join(workdir, "mlx.metallib")
        )
    script = pipelines_script(pruned, {k: library_paths[k] for k in used}, pipelines)
    script_path = os.path.join(args.out, "pipelines.mtlp-json")
    with open(script_path, "w") as f:
        json.dump(script, f, indent=1)

    outputs = {"kernels.mlxpack": pack, "pipelines.mtlp-json": script_path}
    for arch in args.arch:
        out = os.path.join(args.out, f"{arch}.mtlarchive")
        cmd = ["xcrun", "-sdk", "macosx", "metal-tt", "-arch", arch]
        if args.macos_version:
            cmd += ["-macos-version-min", args.macos_version]
        cmd += [script_path, "-o", out]
        # metal-tt writes temporary files to its working directory.
        with tempfile.TemporaryDirectory() as tmp:
            run(cmd, cwd=tmp)
        outputs[os.path.basename(out)] = out

    manifest = {
        "schema": "mlx-sealed-pipelines-build/1",
        "macos_version": args.macos_version,
        "metal_deployment_target": args.metal_deployment_target,
        "metallib_sha256": sha256_file(args.metallib),
        "libraries": len(libraries),
        "pipelines": len(pipelines),
        "files": {
            name: {"sha256": sha256_file(path), "size": os.path.getsize(path)}
            for name, path in sorted(outputs.items())
        },
    }
    with open(os.path.join(args.out, "manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2, sort_keys=True)
        f.write("\n")
    print(
        f"{len(libraries)} generated libraries, {len(pipelines)} pipelines, "
        f"{len(args.arch)} archives in {args.out}"
    )


def merge(args):
    libraries, pipelines = load_recordings(args.recordings)
    rec = {
        "schema": SCHEMA,
        "libraries": [libraries[k] for k in sorted(libraries)],
        "pipelines": [pipelines[i] for i in sorted(pipelines)],
    }
    with open(args.out, "w") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
        f.write("\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="build the kernel pack and the archives")
    b.add_argument("--metallib", required=True, help="the precompiled mlx.metallib")
    b.add_argument(
        "--arch",
        action="append",
        default=[],
        help="a GPU architecture for metal-tt, e.g. applegpu_g17s (repeat)",
    )
    b.add_argument(
        "--macos-version",
        help="the macOS version that the archives target (metal-tt "
        "-macos-version-min); archives do not load on another major",
    )
    b.add_argument(
        "--metal-deployment-target",
        default="26.2",
        help="the deployment target of the kernel pack (as mlx.metallib)",
    )
    b.add_argument("--out", required=True)
    b.add_argument("recordings", nargs="+")
    b.set_defaults(func=build)

    m = sub.add_parser("merge", help="merge recordings into one")
    m.add_argument("--out", required=True)
    m.add_argument("recordings", nargs="+")
    m.set_defaults(func=merge)

    args = parser.parse_args(argv)
    try:
        args.func(args)
    except ToolError as e:
        print(f"sealed_pipelines: {e}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
