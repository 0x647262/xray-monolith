// vkTexelBuffer.h : a device-local buffer of 16-byte rows with the texel views shaders bind it through.
// Owns the allocation, the deferred free and the barriers around the transfers that touch it; the
// barriers around compute writes and indirect reads are the dispatch path's (vkDispatch.cpp).
// Render thread only.

#pragma once

#include "vkHW.h"

// Copying the struct copies the handles, not the buffer: exactly one of the copies releases it.
struct VK_TexelBuffer
{
    static constexpr u32 k_row_bytes = 16;

    VkBuffer buffer = VK_NULL_HANDLE;
    VmaAllocation alloc = VK_NULL_HANDLE;
    // four wide, float or uint
    VkBufferView view = VK_NULL_HANDLE;
    // R32_UINT, four elements a row: only on a uint buffer with storage
    VkBufferView view_scalar = VK_NULL_HANDLE;

    // Only on an empty struct. `storage` adds storage texel usage for compute writes, `indirect` indirect
    // args usage, `name` is the debug object name. Null on success; otherwise why, for the log, and the
    // struct stays empty. The caller keeps `rows` within maxTexelBufferElements.
    const char* Create(u32 rows, bool uint_rows, bool storage, bool indirect, const char* name);
    // For a buffer the frame being recorded may name: freed with its views once the frame timeline passes
    // that frame's submit, by vk_texel_buffer_collect_retired.
    void Retire();

    // Records transfer writes: `zero` fills the whole buffer with zero bits, then `bytes` of `data` go to
    // its start. `fresh` says no command buffer has named the buffer yet; without it the writes first wait
    // for every earlier reader and writer. Every consumer sees the result. No rendering scope may be open.
    void Write(VkCommandBuffer cmd, bool fresh, bool zero, const void* data, u64 bytes) const;
    // Records the copy of `bytes` at `offset` into the start of `dst` (TRANSFER_DST usage), ordered after
    // every earlier compute and transfer write of the buffer and before any later use of it. No rendering
    // scope may be open.
    void CopyTo(VkCommandBuffer cmd, VkDeviceSize offset, VkDeviceSize bytes, VkBuffer dst) const;
};

// Frees the retired buffers the timeline has passed. force frees all, only legal with the device idle.
void vk_texel_buffer_collect_retired(bool force);
