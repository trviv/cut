#pragma once

#include "CudaCommandBuffer.h"
#include <ComputeContainers.h>
#include <CudaStructs.h>

#include <list>
#include <map>
#include <optional>
#include <vector>

namespace cut {

/// Base class for CUDA containers that need the owning context handle.
/// The context is made current before destructive driver calls so that
/// container teardown during shutdown targets the right context.
class CudaContainerBase {
public:
  explicit CudaContainerBase(CUcontext context) : context_(context) {}

protected:
  CUcontext getContext() const { return context_; }

private:
  CUcontext context_;
};

/// Container managing device buffer allocations and their lifecycle.
/// Includes a size-keyed pool that recycles freed device allocations to avoid
/// repeated cuMemAlloc / cuMemFree calls (mirrors the Vulkan buffer cache).
///
/// The pool is LRU-evicting rather than insert-refusing, which matters as soon
/// as buffers vary in size: a fixed cap that simply declines anything that does
/// not fit lets a few hundred MB of small stale blocks lock out every large
/// one, so an operator whose output is bigger than the cap re-allocates it on
/// every single call. That is not a small tax at scale — cuMemAlloc runs ~1.8 ms
/// for 1 GB and, once the device is most of the way full, up to ~174 ms for
/// 4 GB, which cost a 32768^2 f32 transpose 10x its own kernel time.
class CudaBufferContainer final : public CudaContainerBase,
                                  public ComputeDataContainer<CudaBufferStruct> {
public:
  explicit CudaBufferContainer(CUcontext context)
      : CudaContainerBase(context) {}

  ~CudaBufferContainer();

  ComputeHandle create(CudaBufferStruct &&structData) {
    if (!structData.isView_) {
      activeMemoryBytes_ += structData.size();
    }
    return ComputeDataContainer::create(std::move(structData));
  }

  const CudaBufferStruct &getBuffer(const ComputeHandle &handle) const {
    return ComputeDataContainer::get(handle);
  }

  size_t activeMemoryBytes() const { return activeMemoryBytes_; }

  /// Try to acquire a cached device allocation of exactly the given size.
  std::optional<CudaBufferStruct> tryAcquireCached(size_t alignedSize);

  /// Free all cached device allocations.
  void drainCache();

  /// Free cached allocations, least recently released first, until at most
  /// keepBytes stay cached.
  void trimCache(size_t keepBytes);

private:
  size_t activeMemoryBytes_ = 0;

  static constexpr size_t kMaxCachedBuffers = 4096;
  /// Floor for the pool's byte cap, used when the device size is unknown.
  static constexpr size_t kMinCachedBytes = 512ULL * 1024 * 1024; // 512 MB
  /// The pool may retain at most this fraction of device memory. Cached bytes
  /// are reclaimable — an allocation that would otherwise fail drains the pool
  /// and retries — so the cap is about not sitting on memory another process
  /// could use, not about staying inside our own budget.
  static constexpr size_t kCachedBytesVramDivisor = 4; // 25% of VRAM

  /// A pooled allocation. Device-only and never a view by construction, so the
  /// pointer and its size are the whole of it — shape and dtype belong to
  /// whatever buffer next claims the block.
  struct CachedBlock {
    size_t sizeBytes = 0;
    CUdeviceptr devPtr = 0;
  };

  /// Least-recently-released first: eviction takes from the front.
  std::list<CachedBlock> cacheLru_;
  /// Aligned byte size -> entries in cacheLru_ of exactly that size.
  std::multimap<size_t, std::list<CachedBlock>::iterator> cacheIndex_;
  size_t cachedBytes_ = 0; ///< Sum of byte sizes currently pooled.
  size_t cacheCapacityBytes_ = 0; ///< 0 until first queried from the device.

  /// Byte cap for the pool, queried from the device on first use.
  size_t cacheCapacityBytes();

  /// Drops least-recently-released entries until one more buffer of `sizeBytes`
  /// fits under both caps. Returns false if it cannot fit even when empty.
  bool evictForInsert(size_t sizeBytes);

  /// Unlinks one pooled block and frees its device memory. Caller holds a
  /// context guard.
  void eraseCacheEntry(std::list<CachedBlock>::iterator it);

  /// Frees a single allocation's device/pinned memory.
  void destroyBufferGPU(CudaBufferStruct &buffer);

  /// Called when a handle's refcount reaches zero. Caches the allocation
  /// instead of freeing it immediately (views are simply dropped).
  void destroyAPIObject(const ComputeHandle &handle) override;
};

/// Container managing translated compute kernels and their lifecycle.
class CudaShaderContainer final : public CudaContainerBase,
                                  public ComputeDataContainer<CudaShaderStruct> {
public:
  explicit CudaShaderContainer(CUcontext context)
      : CudaContainerBase(context) {}

  /// Creates a kernel record from source SPIR-V.
  /// Reflection (bindings, local size, push-constant size) is extracted from
  /// the SPIR-V immediately; module/function compilation is performed by the
  /// shader-translation phase.
  ComputeHandle createShader(const std::vector<uint32_t> &spirvCode);

  /// Returns the kernel function for the given handle (may be null).
  CUfunction getFunction(const ComputeHandle &handle) const {
    return ComputeDataContainer::get(handle).function;
  }

  /// Returns the shader reflection for the given handle by const reference.
  const ShaderReflection &getReflection(const ComputeHandle &handle) const {
    if (!handle) {
      static const ShaderReflection empty{};
      return empty;
    }
    return ComputeDataContainer::get(handle).reflection;
  }

  /// Returns the whole kernel record for the given handle.
  const CudaShaderStruct &getShader(const ComputeHandle &handle) const {
    return ComputeDataContainer::get(handle);
  }

  /// Loads a caller-compiled CUDA image as a module record (no entry point).
  ComputeHandle createNativeModule(const void *image);

  /// Creates a native kernel record borrowing @p module's CUmodule.
  ComputeHandle createNativeKernel(const ComputeHandle &module,
                                   const std::string &entryName,
                                   const ThreadSize &blockSize,
                                   uint32_t dynamicSharedBytes);

private:
  /// Unloads the CUDA module backing a shader handle.
  void destroyAPIObject(const ComputeHandle &handle) override;
};

/// Holds all CUDA resource containers needed by command buffers.
struct CudaContainers {
  explicit CudaContainers(CUcontext context)
      : bufferContainer(context), shaderContainer(context) {}

  CudaBufferContainer bufferContainer;
  CudaShaderContainer shaderContainer;
};

/// CUDA implementation of CommandBufferContainer.
/// Pre-creates a pool of CUDA streams and hands out command-buffer wrappers in
/// round-robin fashion.
class CudaCommandBufferContainer final : public CudaContainerBase,
                                         public CommandBufferContainer {
public:
  CudaCommandBufferContainer(CUcontext context,
                             uint32_t maxCommandBuffers,
                             CudaContainers &containers);

  ~CudaCommandBufferContainer();

  ComputeHandle createCommandBuffer() override;

private:
  CudaContainers &containers_;
  std::vector<CUstream> streams_;
  uint32_t nextStreamIndex_ = 0;
  /// Shared by every command buffer this container hands out. It has to live
  /// here rather than in the buffers: ComputeInterface::encode() builds a new
  /// CudaCommandBuffer per submission, so a per-buffer pool would never hit.
  CudaEventPool eventPool_;
};

} // namespace cut
