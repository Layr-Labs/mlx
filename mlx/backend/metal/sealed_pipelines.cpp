// Copyright © 2026 Apple Inc.

#include <CommonCrypto/CommonDigest.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sstream>

#include <fmt/format.h>

#include "mlx/backend/common/sealed_pipelines.h"
#include "mlx/backend/metal/device.h"
#include "mlx/backend/metal/sealed_pipelines.h"
#include "mlx/backend/metal/utils.h"

namespace mlx::core::metal {

namespace {

constexpr char kPackMagic[8] = {'M', 'L', 'X', 'K', 'P', 'A', 'C', 'K'};
constexpr uint32_t kPackVersion = 1;
constexpr size_t kPackEntrySize = 32 + 8 + 8;
constexpr size_t kMaxMisses = 1024;

std::string read_file(const std::string& path) {
  int fd = ::open(path.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) {
    throw std::runtime_error(
        fmt::format(
            "[metal::set_sealed_pipelines] Cannot open {}: {}",
            path,
            std::strerror(errno)));
  }
  std::string bytes;
  struct stat st;
  if (::fstat(fd, &st) == 0 && st.st_size > 0) {
    bytes.reserve(static_cast<size_t>(st.st_size));
  }
  char buffer[1 << 16];
  off_t offset = 0;
  while (true) {
    // pread: a /dev/fd path shares the file offset of the original descriptor.
    auto n = ::pread(fd, buffer, sizeof(buffer), offset);
    if (n < 0 && errno == EINTR) {
      continue;
    }
    if (n < 0) {
      auto err = errno;
      ::close(fd);
      throw std::runtime_error(
          fmt::format(
              "[metal::set_sealed_pipelines] Cannot read {}: {}",
              path,
              std::strerror(err)));
    }
    if (n == 0) {
      break;
    }
    bytes.append(buffer, static_cast<size_t>(n));
    offset += n;
  }
  ::close(fd);
  return bytes;
}

uint64_t read_le(const char* p, size_t n) {
  uint64_t v = 0;
  for (size_t i = 0; i < n; ++i) {
    v |= static_cast<uint64_t>(static_cast<unsigned char>(p[i])) << (8 * i);
  }
  return v;
}

std::string hex(const unsigned char* p, size_t n) {
  static constexpr char digits[] = "0123456789abcdef";
  std::string out(2 * n, '0');
  for (size_t i = 0; i < n; ++i) {
    out[2 * i] = digits[p[i] >> 4];
    out[2 * i + 1] = digits[p[i] & 0xf];
  }
  return out;
}

void append_json_string(std::string& out, std::string_view s) {
  out += '"';
  for (unsigned char c : s) {
    switch (c) {
      case '"':
        out += "\\\"";
        break;
      case '\\':
        out += "\\\\";
        break;
      case '\n':
        out += "\\n";
        break;
      case '\r':
        out += "\\r";
        break;
      case '\t':
        out += "\\t";
        break;
      default:
        if (c < 0x20) {
          out += fmt::format("\\u{:04x}", c);
        } else {
          out += static_cast<char>(c);
        }
    }
  }
  out += '"';
}

std::string constants_json(const MTLFCList& constants) {
  std::string out = "[";
  bool first = true;
  for (auto [value, type, index] : constants) {
    if (!first) {
      out += ", ";
    }
    first = false;
    std::string type_name;
    std::string value_text;
    switch (type) {
      case MTL::DataTypeBool:
        type_name = "bool";
        value_text = *static_cast<const bool*>(value) ? "true" : "false";
        break;
      case MTL::DataTypeInt:
        type_name = "int";
        value_text = std::to_string(*static_cast<const int32_t*>(value));
        break;
      case MTL::DataTypeUInt:
        type_name = "uint";
        value_text = std::to_string(*static_cast<const uint32_t*>(value));
        break;
      case MTL::DataTypeShort:
        type_name = "short";
        value_text = std::to_string(*static_cast<const int16_t*>(value));
        break;
      case MTL::DataTypeUShort:
        type_name = "ushort";
        value_text = std::to_string(*static_cast<const uint16_t*>(value));
        break;
      case MTL::DataTypeFloat:
        type_name = "float";
        value_text = fmt::format("{}", *static_cast<const float*>(value));
        break;
      default:
        throw std::runtime_error(
            fmt::format(
                "[metal::record_pipeline] Unsupported function constant type {}.",
                static_cast<int>(type)));
    }
    out += fmt::format(
        "{{\"index\": {}, \"type\": \"{}\", \"value\": {}}}",
        index,
        type_name,
        value_text);
  }
  out += "]";
  return out;
}

const char* mode_name(SealedPipelines mode) {
  switch (mode) {
    case SealedPipelines::off:
      return "off";
    case SealedPipelines::report:
      return "report";
    case SealedPipelines::enforce:
      return "enforce";
  }
  return "unknown";
}

} // namespace

SealedPipelinesState& sealed_pipelines_state() {
  // Leaked like the device: kernels can resolve during process teardown.
  static auto* state = new SealedPipelinesState;
  return *state;
}

std::string sealed_miss_message(std::string_view what) {
  return fmt::format(
      "[metal::Device] Sealed pipelines: {} is not in the shipped GPU code. "
      "Runtime Metal compilation is refused.",
      what);
}

void SealedPipelinesState::configure(
    MTL::Device* device,
    SealedPipelines mode,
    const std::vector<std::string>& archive_paths,
    const std::string& kernel_pack_path) {
  if (mode != SealedPipelines::off) {
    if (!__builtin_available(macOS 15, iOS 18, tvOS 18, visionOS 2, *)) {
      throw std::runtime_error(
          "[metal::set_sealed_pipelines] Sealed pipelines need macOS 15, "
          "iOS 18, tvOS 18 or visionOS 2.");
    }
  }

  auto pool = new_scoped_memory_pool();
  std::vector<NS::SharedPtr<MTL::BinaryArchive>> refs;
  std::vector<const NS::Object*> objects;
  for (auto& path : archive_paths) {
    auto desc = NS::TransferPtr(MTL::BinaryArchiveDescriptor::alloc()->init());
    desc->setUrl(
        NS::URL::fileURLWithPath(
            NS::String::string(path.c_str(), NS::UTF8StringEncoding)));
    NS::Error* error = nullptr;
    auto archive =
        NS::TransferPtr(device->newBinaryArchive(desc.get(), &error));
    if (!archive) {
      throw std::runtime_error(
          fmt::format(
              "[metal::set_sealed_pipelines] Cannot load binary archive {}: {}",
              path,
              error ? error->localizedDescription()->utf8String()
                    : "unknown error"));
    }
    objects.push_back(archive.get());
    refs.push_back(std::move(archive));
  }

  std::shared_ptr<const std::string> pack_file;
  std::unordered_map<std::string, std::string_view> pack;
  if (!kernel_pack_path.empty()) {
    pack_file =
        std::make_shared<const std::string>(read_file(kernel_pack_path));
    const std::string& pack_bytes = *pack_file;
    auto fail = [&](const char* why) {
      throw std::runtime_error(
          fmt::format(
              "[metal::set_sealed_pipelines] Invalid kernel pack {}: {}.",
              kernel_pack_path,
              why));
    };
    if (pack_bytes.size() < 16 ||
        std::memcmp(pack_bytes.data(), kPackMagic, 8) != 0) {
      fail("bad header");
    }
    if (read_le(pack_bytes.data() + 8, 4) != kPackVersion) {
      fail("unsupported version");
    }
    uint64_t count = read_le(pack_bytes.data() + 12, 4);
    if (count > (pack_bytes.size() - 16) / kPackEntrySize) {
      fail("truncated index");
    }
    for (uint64_t i = 0; i < count; ++i) {
      const char* entry = pack_bytes.data() + 16 + i * kPackEntrySize;
      auto key =
          hex(reinterpret_cast<const unsigned char*>(entry),
              CC_SHA256_DIGEST_LENGTH);
      uint64_t offset = read_le(entry + 32, 8);
      uint64_t size = read_le(entry + 40, 8);
      if (size == 0 || offset > pack_bytes.size() ||
          size > pack_bytes.size() - offset) {
        fail("entry out of bounds");
      }
      if (!pack.emplace(key, std::string_view(pack_bytes.data() + offset, size))
               .second) {
        fail("duplicate entry");
      }
    }
  }

  auto array = NS::RetainPtr(NS::Array::array(objects.data(), objects.size()));
  archives_ = array;
  archive_refs_ = std::move(refs);
  pack_bytes_ = std::move(pack_file);
  pack_ = std::move(pack);
  mode_.store(mode, std::memory_order_release);
}

std::string_view SealedPipelinesState::pack_entry(
    const std::string& key) const {
  if (auto it = pack_.find(key); it != pack_.end()) {
    return it->second;
  }
  return {};
}

std::string SealedPipelinesState::source_key(
    const std::string& source,
    const CompileOptions& options) {
  std::string header =
      fmt::format("mlx-sealed-source-v1\n{}\n", options.serialize());
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  CC_SHA256_Update(&ctx, header.data(), static_cast<CC_LONG>(header.size()));
  size_t done = 0;
  while (done < source.size()) {
    auto n = std::min<size_t>(source.size() - done, 1u << 30);
    CC_SHA256_Update(&ctx, source.data() + done, static_cast<CC_LONG>(n));
    done += n;
  }
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  CC_SHA256_Final(digest, &ctx);
  return hex(digest, sizeof(digest));
}

std::vector<std::string> SealedPipelinesState::host_names(
    const std::string& source) {
  static constexpr std::string_view open = "host_name(\"";
  std::vector<std::string> names;
  size_t pos = 0;
  while ((pos = source.find(open, pos)) != std::string::npos) {
    pos += open.size();
    auto end = source.find('"', pos);
    if (end == std::string::npos) {
      break;
    }
    names.emplace_back(source.substr(pos, end - pos));
    pos = end + 1;
  }
  return names;
}

void SealedPipelinesState::count_library_miss(std::string what) {
  library_misses_++;
  std::lock_guard lock(mtx_);
  if (misses_.size() < kMaxMisses) {
    misses_.push_back(std::move(what));
  }
}

void SealedPipelinesState::count_archive_miss(std::string what) {
  archive_misses_++;
  std::lock_guard lock(mtx_);
  if (misses_.size() < kMaxMisses) {
    misses_.push_back(std::move(what));
  }
}

SealedPipelinesReport SealedPipelinesState::report() const {
  SealedPipelinesReport r;
  r.mode = mode();
  r.archive_hits = archive_hits_.load();
  r.archive_misses = archive_misses_.load();
  r.library_hits = library_hits_.load();
  r.library_misses = library_misses_.load();
  std::lock_guard lock(mtx_);
  r.misses = misses_;
  return r;
}

void SealedPipelinesState::start_recording() {
  std::lock_guard lock(mtx_);
  recorded_libraries_.clear();
  recorded_library_order_.clear();
  recorded_pipelines_.clear();
  recorded_pipeline_order_.clear();
  recording_.store(true, std::memory_order_release);
}

void SealedPipelinesState::record_library(
    const std::string& key,
    const std::string& name,
    const CompileOptions& options,
    const std::string& source) {
  std::lock_guard lock(mtx_);
  if (!recording_.load(std::memory_order_acquire)) {
    return;
  }
  auto [it, inserted] = recorded_libraries_.emplace(
      key, RecordedLibrary{name, options.serialize(), source});
  if (inserted) {
    recorded_library_order_.push_back(key);
  }
}

void SealedPipelinesState::record_pipeline(
    const std::string& library,
    const std::string& function,
    const std::string& specialized_name,
    const MTLFCList& constants,
    size_t linked_function_count) {
  auto constants_text = constants_json(constants);
  std::lock_guard lock(mtx_);
  if (!recording_.load(std::memory_order_acquire)) {
    return;
  }
  auto id = library + "#" + specialized_name;
  auto [it, inserted] = recorded_pipelines_.emplace(
      id,
      RecordedPipeline{
          library,
          function,
          specialized_name,
          std::move(constants_text),
          linked_function_count});
  if (inserted) {
    recorded_pipeline_order_.push_back(id);
  }
}

std::string SealedPipelinesState::stop_recording(
    const std::string& architecture) {
  std::lock_guard lock(mtx_);
  recording_.store(false, std::memory_order_release);
  std::string out = "{\n  \"schema\": \"mlx-metal-pipelines/1\",\n";
  out += "  \"architecture\": ";
  append_json_string(out, architecture);
  out += ",\n  \"sealed_mode\": ";
  append_json_string(out, mode_name(mode()));
  out += ",\n  \"libraries\": [";
  bool first = true;
  for (auto& key : recorded_library_order_) {
    auto& lib = recorded_libraries_.at(key);
    out += first ? "\n    {" : ",\n    {";
    first = false;
    out += "\"key\": ";
    append_json_string(out, key);
    out += ", \"name\": ";
    append_json_string(out, lib.name);
    out += fmt::format(", \"math_mode\": {}, \"source\": ", lib.math_mode);
    append_json_string(out, lib.source);
    out += "}";
  }
  out += first ? "],\n" : "\n  ],\n";
  out += "  \"pipelines\": [";
  first = true;
  for (auto& id : recorded_pipeline_order_) {
    auto& p = recorded_pipelines_.at(id);
    out += first ? "\n    {" : ",\n    {";
    first = false;
    out += "\"library\": ";
    append_json_string(out, p.library);
    out += ", \"function\": ";
    append_json_string(out, p.function);
    out += ", \"name\": ";
    append_json_string(out, p.specialized_name);
    out += ", \"constants\": " + p.constants_json;
    if (p.linked_function_count > 0) {
      out += fmt::format(", \"linked_functions\": {}", p.linked_function_count);
    }
    out += "}";
  }
  out += first ? "]\n}\n" : "\n  ]\n}\n";
  recorded_libraries_.clear();
  recorded_library_order_.clear();
  recorded_pipelines_.clear();
  recorded_pipeline_order_.clear();
  return out;
}

void set_sealed_pipelines(
    SealedPipelines mode,
    const std::vector<std::string>& archive_paths,
    const std::string& kernel_pack_path) {
  Device::set_pending_sealed_pipelines(mode, archive_paths, kernel_pack_path);
  // Builds the device if needed. A new device applies the pending settings
  // before it makes its first pipeline.
  device(mlx::core::Device::gpu).apply_sealed_pipelines();
}

SealedPipelines sealed_pipelines() {
  return sealed_pipelines_state().mode();
}

SealedPipelinesReport sealed_pipelines_report() {
  return sealed_pipelines_state().report();
}

void start_pipeline_recording() {
  sealed_pipelines_state().start_recording();
}

std::string stop_pipeline_recording() {
  std::string arch;
  try {
    arch = device(mlx::core::Device::gpu).get_architecture();
  } catch (...) {
  }
  return sealed_pipelines_state().stop_recording(arch);
}

} // namespace mlx::core::metal

namespace {

char* copy_c_string(const std::string& s) {
  auto* out = static_cast<char*>(std::malloc(s.size() + 1));
  if (out != nullptr) {
    std::memcpy(out, s.data(), s.size());
    out[s.size()] = '\0';
  }
  return out;
}

} // namespace

extern "C" int mlx_metal_set_sealed_pipelines(
    int mode,
    const char* const* archive_paths,
    size_t archive_count,
    const char* kernel_pack_path,
    char* error,
    size_t error_size) {
  auto set_error = [&](const char* text) {
    if (error != nullptr && error_size > 0) {
      std::snprintf(error, error_size, "%s", text);
    }
  };
  set_error("");
  if (mode < MLX_METAL_SEALED_PIPELINES_OFF ||
      mode > MLX_METAL_SEALED_PIPELINES_ENFORCE ||
      (archive_count > 0 && archive_paths == nullptr)) {
    set_error("[metal::set_sealed_pipelines] Invalid arguments.");
    return -1;
  }
  try {
    std::vector<std::string> archives;
    for (size_t i = 0; i < archive_count; ++i) {
      if (archive_paths[i] == nullptr) {
        set_error("[metal::set_sealed_pipelines] Null archive path.");
        return -1;
      }
      archives.emplace_back(archive_paths[i]);
    }
    mlx::core::metal::set_sealed_pipelines(
        static_cast<mlx::core::metal::SealedPipelines>(mode),
        archives,
        kernel_pack_path == nullptr ? "" : kernel_pack_path);
    return 0;
  } catch (const std::exception& e) {
    set_error(e.what());
  } catch (...) {
    set_error("[metal::set_sealed_pipelines] Unknown error.");
  }
  return -1;
}

extern "C" int mlx_metal_sealed_pipelines_mode(void) {
  return static_cast<int>(mlx::core::metal::sealed_pipelines());
}

extern "C" void mlx_metal_get_sealed_pipelines_counts(
    mlx_metal_sealed_pipelines_counts* counts) {
  if (counts == nullptr) {
    return;
  }
  auto r = mlx::core::metal::sealed_pipelines_report();
  counts->archive_hits = r.archive_hits;
  counts->archive_misses = r.archive_misses;
  counts->library_hits = r.library_hits;
  counts->library_misses = r.library_misses;
}

extern "C" char* mlx_metal_sealed_pipelines_misses(void) {
  auto r = mlx::core::metal::sealed_pipelines_report();
  std::string out;
  for (auto& m : r.misses) {
    out += m;
    out += '\n';
  }
  return copy_c_string(out);
}

extern "C" void mlx_metal_start_pipeline_recording(void) {
  mlx::core::metal::start_pipeline_recording();
}

extern "C" char* mlx_metal_stop_pipeline_recording(void) {
  try {
    return copy_c_string(mlx::core::metal::stop_pipeline_recording());
  } catch (...) {
    return nullptr;
  }
}
