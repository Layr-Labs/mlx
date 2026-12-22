// Copyright © 2026 Apple Inc.

#include "mlx/backend/metal/kernel_warmer.h"

#include <pthread.h>
#include <algorithm>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <system_error>
#include <thread>

#include <fmt/format.h>
#include <json.hpp>

#include "mlx/backend/metal/jit/includes.h"

namespace mlx::core::metal {

namespace {

using json = nlohmann::json;

double seconds(std::chrono::steady_clock::duration duration) {
  return std::chrono::duration<double>(duration).count();
}

// 0 for a type the list format does not store.
size_t constant_size(MTL::DataType type) {
  switch (type) {
    case MTL::DataTypeBool:
      return 1;
    case MTL::DataTypeInt:
    case MTL::DataTypeUInt:
    case MTL::DataTypeFloat:
      return 4;
    default:
      return 0;
  }
}

MTLFCList borrow_constants(const std::vector<KernelConstant>& constants) {
  MTLFCList list;
  for (const auto& constant : constants) {
    list.emplace_back(constant.value.data(), constant.type, constant.index);
  }
  return list;
}

size_t source_hash(const std::string& source, const CompileOptions& options) {
  return std::hash<std::string>{}(source) ^
      static_cast<size_t>(options.serialize());
}

std::mutex& recorder_mutex() {
  static auto* mtx = new std::mutex;
  return *mtx;
}

std::shared_ptr<KernelRecorder>& recorder() {
  static auto* recorder = new std::shared_ptr<KernelRecorder>;
  return *recorder;
}

void write_error(const char* message, char* error, size_t error_size) {
  if (error != nullptr && error_size > 0) {
    std::snprintf(error, error_size, "%s", message);
  }
}

} // namespace

std::optional<std::vector<KernelConstant>> own_constants(
    const MTLFCList& constants) {
  std::vector<KernelConstant> owned;
  for (const auto& [value, type, index] : constants) {
    const auto size = constant_size(type);
    if (size == 0) {
      return std::nullopt;
    }
    owned.push_back(
        {index, type, std::string(static_cast<const char*>(value), size)});
  }
  return owned;
}

KernelList KernelList::parse(const char* data, size_t size) {
  KernelList list;
  // The recording's id of a library -> its position in the list.
  std::unordered_map<int, size_t> positions;
  const char* end = data + size;
  int number = 0;
  while (data < end) {
    const char* line_end = std::find(data, end, '\n');
    number++;
    try {
      if (line_end != data) {
        const auto line = json::parse(data, line_end);
        const int id = line.at("library").get<int>();
        if (line.contains("source")) {
          Library library;
          library.source = line.at("source").get<std::string>();
          if (line.at("utils").get<bool>()) {
            library.source->insert(0, metal::utils());
          }
          const int options = line.at("options").get<int>();
          if (id <= 0 || options < static_cast<int>(MathMode::Safe) ||
              options > static_cast<int>(MathMode::Fast) ||
              !positions.emplace(id, list.libraries.size()).second) {
            throw std::invalid_argument("bad library id or options");
          }
          library.options = CompileOptions(options);
          list.libraries.push_back(std::move(library));
        } else if (line.at("listed").get<bool>()) {
          Pipeline pipeline;
          pipeline.function = line.at("function").get<std::string>();
          pipeline.hash_name = line.at("hash_name").get<std::string>();
          for (const auto& item : line.at("constants")) {
            KernelConstant constant;
            constant.index = item.at(0).get<NS::UInteger>();
            constant.type = static_cast<MTL::DataType>(item.at(1).get<int>());
            const auto bytes = item.at(2).get<std::vector<uint8_t>>();
            constant.value.assign(bytes.begin(), bytes.end());
            if (bytes.empty() ||
                bytes.size() != constant_size(constant.type)) {
              throw std::invalid_argument("bad function constant");
            }
            pipeline.constants.push_back(std::move(constant));
          }
          if (id == 0 && !positions.count(0)) {
            positions.emplace(0, list.libraries.size());
            list.libraries.emplace_back();
          }
          auto it = positions.find(id);
          if (it == positions.end()) {
            throw std::invalid_argument("unknown library id");
          }
          list.libraries[it->second].pipelines.push_back(std::move(pipeline));
        }
      }
    } catch (const std::exception& e) {
      throw std::invalid_argument(
          fmt::format(
              "[metal::warm_kernels] Line {} is not a kernel recording: {}.",
              number,
              e.what()));
    }
    data = line_end == end ? end : line_end + 1;
  }
  return list;
}

std::shared_ptr<KernelWarmer>
KernelWarmer::start(KernelList list, Compiler compiler, int threads) {
  std::shared_ptr<KernelWarmer> warmer(new KernelWarmer(std::move(compiler)));
  for (auto& listed : list.libraries) {
    auto library = std::make_unique<Library>();
    for (auto& pipeline : listed.pipelines) {
      library->pipelines.push_back(std::make_unique<Pipeline>());
      library->pipelines.back()->key = std::move(pipeline);
    }
    warmer->stats_.pipelines += static_cast<int>(library->pipelines.size());
    if (listed.source) {
      warmer->stats_.libraries++;
      library->source = std::move(*listed.source);
      library->options = listed.options;
      warmer->by_source_.emplace(
          source_hash(library->source, library->options), library.get());
      warmer->jobs_.push_back({library.get(), nullptr});
    } else {
      library->state = State::Closed;
      warmer->by_library_.emplace(
          warmer->compiler_.default_library, library.get());
      for (auto& pipeline : library->pipelines) {
        warmer->jobs_.push_back({nullptr, pipeline.get()});
      }
    }
    warmer->libraries_.push_back(std::move(library));
  }

  const int count =
      std::min(std::max(threads, 1), static_cast<int>(warmer->jobs_.size()));
  std::lock_guard lock(warmer->mtx_);
  for (int i = 0; i < count; i++) {
    try {
      // A worker keeps the warmer alive while it compiles.
      std::thread([warmer] { warmer->run(); }).detach();
      warmer->workers_++;
    } catch (const std::system_error&) {
      // Callers compile whatever no worker started.
      break;
    }
  }
  return warmer;
}

void KernelWarmer::run() {
  pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
  for (;;) {
    Job job;
    {
      std::lock_guard lock(mtx_);
      if (stopped_ || next_job_ == jobs_.size()) {
        workers_--;
        changed_.notify_all();
        return;
      }
      job = jobs_[next_job_++];
    }
    if (job.library != nullptr) {
      compile(*job.library);
    } else {
      compile(*job.pipeline, compiler_.default_library);
    }
  }
}

void KernelWarmer::compile(Library& library) {
  {
    std::lock_guard lock(mtx_);
    if (stopped_ || library.state != State::Queued) {
      return;
    }
    library.state = State::Running;
  }
  NS::SharedPtr<MTL::Library> result;
  try {
    result = compiler_.library(library.source, library.options);
  } catch (const std::exception&) {
    // The request compiles it again and reports the error.
  }
  {
    std::lock_guard lock(mtx_);
    library.result = result;
    library.state = result ? State::Ready : State::Closed;
    stats_.compile_seconds = seconds(Clock::now() - started_);
    if (result) {
      by_library_.emplace(result.get(), &library);
    }
    changed_.notify_all();
  }
  if (result) {
    for (auto& pipeline : library.pipelines) {
      compile(*pipeline, result.get());
    }
  }
}

void KernelWarmer::compile(Pipeline& pipeline, MTL::Library* library) {
  {
    std::lock_guard lock(mtx_);
    if (stopped_ || pipeline.state != State::Queued) {
      return;
    }
    pipeline.state = State::Running;
  }
  NS::SharedPtr<MTL::ComputePipelineState> result;
  try {
    result = compiler_.pipeline(
        pipeline.key.function,
        pipeline.key.hash_name,
        borrow_constants(pipeline.key.constants),
        library);
  } catch (const std::exception&) {
  }
  std::lock_guard lock(mtx_);
  pipeline.state = result ? State::Ready : State::Closed;
  pipeline.result = std::move(result);
  stats_.compile_seconds = seconds(Clock::now() - started_);
  changed_.notify_all();
}

bool KernelWarmer::claim(State& state, std::unique_lock<std::mutex>& lock) {
  if (state == State::Running) {
    const auto start = Clock::now();
    changed_.wait(lock, [&] { return state != State::Running; });
    stats_.wait_seconds += seconds(Clock::now() - start);
  }
  const bool ready = state == State::Ready;
  state = State::Closed;
  return ready;
}

NS::SharedPtr<MTL::Library> KernelWarmer::take_library(
    const std::string& source,
    const CompileOptions& options) {
  std::unique_lock lock(mtx_);
  auto [begin, end] = by_source_.equal_range(source_hash(source, options));
  for (auto it = begin; it != end; ++it) {
    auto& library = *it->second;
    if (library.state != State::Closed && library.options == options &&
        library.source == source) {
      if (claim(library.state, lock)) {
        stats_.libraries_used++;
        return library.result;
      }
      break;
    }
  }
  stats_.libraries_missed++;
  return {};
}

NS::SharedPtr<MTL::ComputePipelineState> KernelWarmer::take_pipeline(
    MTL::Library* library,
    const std::string& function,
    const std::string& hash_name,
    const MTLFCList& constants) {
  std::unique_lock lock(mtx_);
  if (auto it = by_library_.find(library); it != by_library_.end()) {
    for (auto& pipeline : it->second->pipelines) {
      if (pipeline->state != State::Closed &&
          pipeline->key.hash_name == hash_name &&
          pipeline->key.function == function &&
          own_constants(constants) == pipeline->key.constants) {
        if (claim(pipeline->state, lock)) {
          stats_.pipelines_used++;
          return std::move(pipeline->result);
        }
        break;
      }
    }
  }
  stats_.pipelines_missed++;
  return {};
}

mlx_metal_kernel_warmup_stats KernelWarmer::stop() {
  std::lock_guard lock(mtx_);
  stopped_ = true;
  return stats_;
}

void KernelWarmer::wait_until_idle() {
  std::unique_lock lock(mtx_);
  changed_.wait(lock, [&] { return workers_ == 0; });
}

std::shared_ptr<KernelRecorder> KernelRecorder::active() {
  std::lock_guard lock(recorder_mutex());
  return recorder();
}

void KernelRecorder::set(
    const std::string& path,
    MTL::Library* default_library) {
  std::shared_ptr<KernelRecorder> next;
  if (!path.empty()) {
    next = std::make_shared<KernelRecorder>();
    next->ids_.emplace(default_library, 0);
    next->out_.open(path, std::ios::binary | std::ios::trunc);
    if (!next->out_) {
      throw std::runtime_error(
          fmt::format("[metal::record_kernels] Cannot create {}.", path));
    }
  }
  std::lock_guard lock(recorder_mutex());
  recorder() = std::move(next);
}

void KernelRecorder::library(
    MTL::Library* library,
    const std::string& name,
    const std::string& source,
    const CompileOptions& options,
    Clock::time_point start,
    bool warm) {
  const auto end = Clock::now();
  // Nearly every source starts with the same tens of KB.
  const std::string prefix = metal::utils();
  const bool utils = source.compare(0, prefix.size(), prefix) == 0;
  std::lock_guard lock(mtx_);
  const int id = next_id_++;
  ids_.insert_or_assign(library, id);
  json line = {
      {"library", id},
      {"name", name},
      {"utils", utils},
      {"source", utils ? source.substr(prefix.size()) : source},
      {"options", options.serialize()},
      {"start", seconds(start - started_)},
      {"seconds", seconds(end - start)},
      {"thread", pthread_mach_thread_np(pthread_self())},
      {"warm", warm}};
  out_ << line.dump() << std::endl;
}

void KernelRecorder::pipeline(
    MTL::Library* library,
    const std::string& function,
    const std::string& hash_name,
    const MTLFCList& constants,
    size_t linked_functions,
    Clock::time_point start,
    bool warm) {
  const auto end = Clock::now();
  const auto owned = own_constants(constants);
  auto values = json::array();
  if (owned) {
    for (const auto& constant : *owned) {
      values.push_back(
          {constant.index,
           static_cast<int>(constant.type),
           std::vector<uint8_t>(
               constant.value.begin(), constant.value.end())});
    }
  }
  std::lock_guard lock(mtx_);
  // A library from before the recording, or from a file, has no id.
  const auto it = ids_.find(library);
  const int id = it == ids_.end() ? -1 : it->second;
  json line = {
      {"library", id},
      {"listed", id >= 0 && owned && linked_functions == 0},
      {"function", function},
      {"hash_name", hash_name},
      {"constants", values},
      {"start", seconds(start - started_)},
      {"seconds", seconds(end - start)},
      {"thread", pthread_mach_thread_np(pthread_self())},
      {"warm", warm}};
  out_ << line.dump() << std::endl;
}

void Device::warm_kernels(const void* list, size_t size, int threads) {
  auto parsed = KernelList::parse(static_cast<const char*>(list), size);
  if (threads <= 0) {
    threads = 4;
    if (__builtin_available(macOS 13.3, *)) {
      threads =
          static_cast<int>(device_->maximumConcurrentCompilationTaskCount());
    }
  }
  std::lock_guard lock(warmer_mtx_);
  if (warmer_) {
    throw std::runtime_error(
        "[metal::warm_kernels] A kernel warm-up is already active.");
  }
  warmer_ = KernelWarmer::start(
      std::move(parsed),
      {[this](const std::string& source, const CompileOptions& options) {
         return build_library_(source, options);
       },
       [this](
           const std::string& function,
           const std::string& hash_name,
           const MTLFCList& constants,
           MTL::Library* library) {
         auto pool = new_scoped_memory_pool();
         auto mtl_function =
             get_function_(function, hash_name, constants, library);
         return get_kernel_(hash_name, mtl_function.get());
       },
       default_library_.get()},
      threads);
}

std::shared_ptr<KernelWarmer> Device::kernel_warmer() {
  std::lock_guard lock(warmer_mtx_);
  return warmer_;
}

std::shared_ptr<KernelWarmer> Device::take_kernel_warmer() {
  std::lock_guard lock(warmer_mtx_);
  return std::exchange(warmer_, nullptr);
}

void Device::record_kernels(const std::string& path) {
  KernelRecorder::set(path, default_library_.get());
}

} // namespace mlx::core::metal

extern "C" MLX_API int mlx_metal_warm_kernels(
    const void* list,
    size_t size,
    int threads,
    char* error,
    size_t error_size) {
  try {
    mlx::core::metal::device(mlx::core::Device::gpu)
        .warm_kernels(list, size, threads);
    return 0;
  } catch (const std::exception& e) {
    mlx::core::metal::write_error(e.what(), error, error_size);
    return -1;
  }
}

extern "C" MLX_API int mlx_metal_wait_for_kernel_warmup() {
  try {
    if (auto warmer =
            mlx::core::metal::device(mlx::core::Device::gpu).kernel_warmer()) {
      warmer->wait_until_idle();
    }
    return 0;
  } catch (const std::exception&) {
    return -1;
  }
}

extern "C" MLX_API int mlx_metal_finish_kernel_warmup(
    mlx_metal_kernel_warmup_stats* stats) {
  try {
    auto warmer = mlx::core::metal::device(mlx::core::Device::gpu)
                      .take_kernel_warmer();
    if (!warmer) {
      return -1;
    }
    const auto result = warmer->stop();
    if (stats != nullptr) {
      *stats = result;
    }
    return 0;
  } catch (const std::exception&) {
    return -1;
  }
}

extern "C" MLX_API int
mlx_metal_record_kernels(const char* path, char* error, size_t error_size) {
  try {
    mlx::core::metal::device(mlx::core::Device::gpu)
        .record_kernels(path == nullptr ? "" : path);
    return 0;
  } catch (const std::exception& e) {
    mlx::core::metal::write_error(e.what(), error, error_size);
    return -1;
  }
}
