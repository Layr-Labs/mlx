// Copyright © 2023-2024 Apple Inc.

#pragma once

#include <atomic>
#include <map>
#include <mutex>
#include <vector>

#include "mlx/allocator.h"
#include "mlx/backend/common/buffer_cache.h"
#include "mlx/backend/metal/device.h"
#include "mlx/memory.h"

namespace mlx::core::metal {

using allocator::Buffer;

class MetalAllocator : public allocator::Allocator {
  /** Allocator for Metal GPUs. */
 public:
  virtual Buffer malloc(size_t size) override;
  virtual void free(Buffer buffer) override;
  virtual size_t size(Buffer buffer) const override;
  virtual Buffer make_buffer(void* ptr, size_t size) override;
  virtual void release(Buffer buffer) override;

  void install_process_allocation_cap(size_t bytes);
  ProcessAllocationCapSnapshot get_process_allocation_cap_snapshot();
  MemorySnapshot get_memory_snapshot();
  size_t get_active_memory() {
    std::unique_lock lk(mutex_);
    return active_memory_;
  };
  size_t get_peak_memory() {
    std::unique_lock lk(mutex_);
    return peak_memory_;
  };
  void reset_peak_memory() {
    std::unique_lock lk(mutex_);
    peak_memory_ = 0;
  };
  size_t get_cache_memory() {
    std::unique_lock lk(mutex_);
    return buffer_cache_.cache_size();
  };
  // Live Metal resource (buffer) COUNT and its hard ceiling. The count limit
  // (default iogpu.rsrc_limit, ~499000) is independent of the byte limits and
  // is what malloc() throws on when reached; exposed so callers can observe and
  // bound it (it can be far higher than byte usage implies when many tiny
  // buffers accumulate in the cache).
  size_t get_num_resources() {
    return num_resources_;
  };
  size_t get_resource_limit() {
    return resource_limit_;
  };
  bool over_memory_limit() {
    return over_memory_limit_.load(std::memory_order_relaxed);
  }
  size_t set_cache_limit(size_t limit);
  size_t set_memory_limit(size_t limit);
  size_t get_memory_limit();
  size_t set_wired_limit(size_t limit);
  void clear_cache();

 private:
  // The size of allocations which go on the heap until it is full. This size
  // is chosen because it is the actual minimum size of a buffer allocated from
  // the heap, a heap can have at most heap.size() / 256 buffers.
  static constexpr int small_size_ = 256;
  static constexpr int heap_size_ = 1 << 20;

  MetalAllocator(Device& d);
  ~MetalAllocator();

  void update_over_memory_limit() {
    over_memory_limit_.store(
        active_memory_ > block_limit_, std::memory_order_relaxed);
  }

  friend MetalAllocator& allocator();

  MTL::Device* device_;

  NS::SharedPtr<MTL::Heap> heap_;
  ResidencySets& residency_sets_;

  // Caching allocator
  BufferCache<MTL::Buffer> buffer_cache_;

  // Allocation stats
  size_t block_limit_;
  size_t gc_limit_;
  size_t active_memory_{0};
  size_t peak_memory_{0};
  size_t max_pool_size_;
  size_t wired_limit_{0};
  size_t num_resources_{0};
  size_t resource_limit_{0};
  std::atomic<bool> over_memory_limit_{false};

  // Count-aware cache-reclaim high-water mark (Darkbloom): when num_resources_
  // reaches resource_high_water_num_/den_ of resource_limit_ (90%), malloc()
  // proactively clears the (pure-reuse) buffer cache so the resource COUNT can
  // never reach resource_limit_ and throw, regardless of buffer-byte sizes.
  // Integer fraction to avoid float work in the allocation hot path.
  static constexpr size_t resource_high_water_num_ = 9;
  static constexpr size_t resource_high_water_den_ = 10;

  Buffer malloc_capped(size_t size, std::unique_lock<std::mutex>& lock);
  void relinquish_capped(MTL::Buffer* buffer, bool cached);
  std::shared_ptr<allocator::ProcessAllocationCap> cap_{
      std::make_shared<allocator::ProcessAllocationCap>()};
  bool cap_installed_{false};
  bool buffer_allocation_attempted_{false};
  std::map<MTL::Buffer*, std::shared_ptr<allocator::ProcessBackingLease>>
      capped_buffers_;
  std::mutex mutex_;
};

MetalAllocator& allocator();

} // namespace mlx::core::metal
