// vkTextureStats.cpp : VK_TextureRegistry's byte accounting: census, memory snapshot and the residency
// controller's per-image size queries. See vkTexture.h.

#include "stdafx.h"
#include "vkTexture.h"
#include "vkTexture_internal.h"

#include <new>
#include <atomic>
#include <algorithm>
#include <cstring>

u64 VK_TextureRegistry::RecordBytes(const Record& rec)
{
    u64 bytes = 0;
    u32 w = rec.width, h = rec.height;
    //	A volume's depth halves per mip like width/height (UploadPayload's layout walk does the same); 2D
    //	records carry depth 1.
    u32 d = rec.depth ? rec.depth : 1;
    for (u32 m = 0; m < rec.mips; ++m)
    {
        bytes += u64(r5_mip_bytes(rec.format, w, h)) * rec.layers * d;
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
        d = d > 1 ? d >> 1 : 1;
    }
    return bytes;
}

void VK_TextureRegistry::Stats(u32& live, u32& retired, u64& bytes)
{
    xrCriticalSectionGuard guard(m_guard);
    live = u32(m_records.size());
    retired = u32(m_retired.size());
    bytes = 0;
    for (const auto& kv : m_records)
        bytes += RecordBytes(kv.second);
}

u64 VK_TextureRegistry::MarkCandidate(VkImage image)
{
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    if (it == m_records.end())
        return 0;
    it->second.is_residency_candidate = TRUE;
    return RecordBytes(it->second);
}

void VK_TextureRegistry::ClearCandidate(VkImage image)
{
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    if (it != m_records.end())
        it->second.is_residency_candidate = FALSE;
}

// Attribution snapshot for the reset-memory record (candidate-is-a-subset-of-live contract in
// vkTexture.h).
VK_TextureRegistry::MemorySnapshot VK_TextureRegistry::SnapshotMemory()
{
    MemorySnapshot snap;
    xrCriticalSectionGuard guard(m_guard);
    snap.live_count = u32(m_records.size());
    for (const auto& kv : m_records)
    {
        const Record& rec = kv.second;
        const u64 bytes = RecordBytes(rec);
        snap.live_bytes += bytes;
        if (rec.is_residency_candidate)
        {
            ++snap.candidate_count;
            snap.candidate_bytes += bytes;
        }
    }

    snap.retired_count = u32(m_retired.size());
    for (const Retired& r : m_retired)
        snap.retired_bytes += RecordBytes(r.rec);
    return snap;
}

// Residency controller support (contract in vkTexture.h).
u64 VK_TextureRegistry::ImageBytes(VkImage image)
{
    xrCriticalSectionGuard guard(m_guard);
    auto it = m_records.find(image);
    if (it == m_records.end())
        return 0;
    return RecordBytes(it->second);
}

// Residency controller support (contract in vkTexture.h). The per-mip formula of RecordBytes, summed
// only over the surviving range [additional_skip, mips): the shape DemoteMips(image, additional_skip,
// ...) would carve out, not the full [0, mips) range of ImageBytes/RecordBytes.
u64 VK_TextureRegistry::EstimateDemotedBytesOf(const SScanSnapshot& rec, u32 additional_skip)
{
    if (!rec.found)
        return 0;
    if (0 == additional_skip || additional_skip >= rec.mips)
        return 0; // 0 skip is not a demotion; >= mips would drop the whole chain

    u32 w = rec.width, h = rec.height;
    for (u32 m = 0; m < additional_skip; ++m)
    {
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
    }
    u64 bytes = 0;
    for (u32 m = additional_skip; m < rec.mips; ++m)
    {
        bytes += u64(r5_mip_bytes(rec.format, w, h)) * rec.layers;
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
    }
    return bytes;
}

// One m_guard acquisition for a whole batch (see SScanSnapshot in vkTexture.h). Per entry it copies
// what Shape() (width/height/mips/layers/depth/format) and ImageBytes() (RecordBytes) read, so a scan
// working off the snapshot sees the values a per-call lookup would.
void VK_TextureRegistry::SnapshotForScan(SScanSnapshot* entries, u32 count)
{
    xrCriticalSectionGuard guard(m_guard);
    for (u32 i = 0; i < count; ++i)
    {
        SScanSnapshot& e = entries[i];
        auto it = m_records.find(e.image);
        if (it == m_records.end())
        {
            e.found = FALSE;
            e.bytes = 0;
            continue;
        }
        const Record& rec = it->second;
        e.found = TRUE;
        e.format = rec.format;
        e.width = rec.width;
        e.height = rec.height;
        e.mips = rec.mips;
        e.layers = rec.layers;
        e.depth = rec.depth;
        e.bytes = RecordBytes(rec);
    }
}

// Residency census support (contract in vkTexture.h). The per-mip formula of EstimateDemotedBytesOf, but
// first reconstructs level-0 dimensions from the record's current top mip (`current_skip`) before
// walking to `from_skip`, so it can estimate growth (from_skip < current_skip) as well as further
// demotion, for the census's "what would the corpus cost at its wanted skip" question
// (r5_vk_residency_auto_scan, vkResidencyAuto.cpp).
u64 VK_TextureRegistry::EstimateBytesAtSkipOf(const SScanSnapshot& rec, u32 current_skip, u32 from_skip, u32 original_mips)
{
    if (!rec.found)
        return 0;
    if (0 == original_mips || from_skip >= original_mips)
        return 0;

    u32 w0 = rec.width, h0 = rec.height;
    for (u32 m = 0; m < current_skip; ++m)
    {
        w0 = w0 > (u32(-1) >> 1) ? u32(-1) : w0 << 1;
        h0 = h0 > (u32(-1) >> 1) ? u32(-1) : h0 << 1;
    }
    u32 w = w0, h = h0;
    for (u32 m = 0; m < from_skip; ++m)
    {
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
    }
    u64 bytes = 0;
    for (u32 m = from_skip; m < original_mips; ++m)
    {
        bytes += u64(r5_mip_bytes(rec.format, w, h)) * rec.layers;
        w = w > 1 ? w >> 1 : 1;
        h = h > 1 ? h >> 1 : 1;
    }
    return bytes;
}
