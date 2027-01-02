// vkGpuProfiler.cpp : Tracy GPU timeline and per-frame counters. See vkGpuProfiler.h.
//
// Tracy context, by what the device offers (vkHW.h: calibrated timestamps are requested only in a
// Tracy build, and only when the device advertises them):
//   1. host-calibrated   hostQueryReset + the QPC time domain. No command buffer and no queue work at
//                        creation; the CPU/GPU clocks stay calibrated.
//   2. calibrated        the QPC time domain only. Tracy runs a one-shot command buffer through the
//                        graphics queue to reset its query pool.
//   3. uncalibrated      neither: the same one-shot submit, and one CPU/GPU clock offset taken at creation.
// Tier 1 collects and resets the consumed queries on the host (TracyVkCollectHost) on every steady
// frame, after the frame's submit; it falls back to vkCmdResetQueryPool on the frame command buffer
// only for the one-shot reset after a profiler disconnect. Tiers 2 and 3 reset with vkCmdResetQueryPool on the frame
// command buffer every frame, which executes in submission order after the GPU wrote the queries.
// Tier 1 reads those timestamps from a copy the GPU made, not from the query pool (QueryMirror).

#include "stdafx.h"
#include "vkGpuProfiler.h"

#if XR_PROFILER_ENABLED

#include "vkBarrier.h"
#include "vkHW.h"
#include "vkLog.h"
#include "vkReadback.h"
#include "vkRetire.h"

//	Tracy takes its Vulkan functions from the two lookups below instead of linking them
#define TRACY_VK_USE_SYMBOL_TABLE
#include <tracy/TracyVulkan.hpp>

#include <atomic>
#include <deque>
#include <new>
#include <string>
#include <string_view>
#include <unordered_map>
#include <utility>

namespace vkGpuProfiler
{
    namespace
    {
        constexpr u32 k_max_depth = 32;
        constexpr u32 k_max_name = 128;
        // Tracy reads at most this many calibrateable time domains (TracyVulkan.hpp, FindAvailableTimeDomains)
        constexpr u32 k_tracy_domain_cap = 4;

        using Scope = tracy::VkCtxScope;

        enum class Kind : u8
        {
            Phase,
            Named
        };

        // One open zone. `active` is false for a phase entered while no profiler was connected (or with an
        // unusable index): it holds its place in the stack so LeavePhase stays paired, but owns no Scope.
        struct Entry
        {
            VkCommandBuffer cmd;
            u32 token; // Named only: the handle BeginScope returned
            Kind kind;
            bool active;
        };

        TracyVkCtx s_ctx = nullptr;
        bool s_host_reset = false; // tier 1: Collect reads and resets queries on the host (not after a disconnect)
        std::atomic<DWORD> s_thread{0};

        alignas(Scope) unsigned char s_storage[k_max_depth][sizeof(Scope)];
        Entry s_stack[k_max_depth];
        u32 s_depth = 0;
        u32 s_phase_overflow = 0; // EnterPhase calls past k_max_depth; their LeavePhase calls are swallowed
        u32 s_next_token = 1;
        // A zone was created on s_ctx since the last Collect: only then does AbandonFrame have query slots to discard
        bool s_recorded_this_frame = false;
        // A zone was created while connected and no Collect has seen the disconnect yet. Tracy's disconnected Collect
        // resets the query pool with vkCmdResetQueryPool, which must not race the timestamps still in flight.
        bool s_was_connected = false;

        // Tracy keeps a source location's address until the profiler shuts down; a phase's lives here.
        tracy::SourceLocationData s_phase_loc[kMaxPhases] = {};

        // Tracy keeps the source location pointer and its name until the profiler shuts down, so each
        // distinct scope name is interned once and lives for the rest of the process.
        struct Zone
        {
            std::wstring wide;
            char name[k_max_name];
            tracy::SourceLocationData loc;
        };

        struct Zones
        {
            std::deque<Zone> storage; // stable addresses
            std::unordered_map<std::wstring_view, Zone*> by_name;
        };

        Zone* intern(LPCWSTR name)
        {
            // Never destroyed: the profiler thread can still read a source location during static destruction
            static Zones* const zones = new Zones;

            const std::wstring_view key(name);
            const auto it = zones->by_name.find(key);
            if (it != zones->by_name.end())
                return it->second;

            zones->storage.emplace_back();
            Zone& z = zones->storage.back();
            z.wide.assign(key);

            // Scope names are identifiers, so narrowing each character is enough
            u32 n = 0;
            for (; n < k_max_name - 1 && n < z.wide.size(); ++n)
                z.name[n] = char(z.wide[n]);
            z.name[n] = '\0';

            z.loc = {z.name, z.name, __FILE__, uint32_t(__LINE__), 0};
            zones->by_name.emplace(std::wstring_view(z.wide), &z);
            return &z;
        }

        bool recording_thread()
        {
            return GetCurrentThreadId() == s_thread.load(std::memory_order_relaxed);
        }

        // Closes entries down to `depth`. An entry still on `recording` gets its closing timestamp; one left
        // by a frame that never reached Collect (its command buffer reset, or gone) is dropped unclosed,
        // which writes nothing into a buffer that is no longer recording. Dropping needs no destructor:
        // a Scope owns no resource.
        void pop_to(u32 depth, VkCommandBuffer recording)
        {
            while (s_depth > depth)
            {
                const u32 i = --s_depth;
                if (s_stack[i].active && VK_NULL_HANDLE != recording && s_stack[i].cmd == recording)
                    reinterpret_cast<Scope*>(s_storage[i])->~Scope();
            }
        }

        // A frame that was abandoned between its first zone and Collect leaves entries on another command buffer.
        void drop_stale(VkCommandBuffer cmd)
        {
            if (s_depth && s_stack[0].cmd != cmd)
            {
                pop_to(0, VK_NULL_HANDLE);
                s_phase_overflow = 0;
            }
        }

        //	vkGetQueryPoolResults on the pool costs a few hundred microseconds a frame on the AMD driver. Each frame
        //	therefore copies the queries of the frame submitted before it into cached host memory, and Tracy's read-back
        //	is answered from that copy. A copy never waits: a query the host resets while a waiting copy is pending
        //	never becomes available, and the GPU hangs.
        struct QueryMirror
        {
            enum class State : u8
            {
                Recording, // `cmd` is writing the queries
                Waiting,   // submitted, its copy not yet on the queue
                Copied,    // readable once `stamp` has passed
            };

            //	The queries one frame wrote
            struct Range
            {
                struct Piece
                {
                    u32 begin = 0, end = 0; // [begin, end)
                } piece[2];                 // the second starts at query 0, where the pool wraps
                VkCommandBuffer cmd = VK_NULL_HANDLE;
                VK_RetireStamp stamp; // of the frame that holds the copy
                State state = State::Recording;
                bool copy_recorded = false; // in a command buffer not yet submitted
                bool gap = false;           // not one stretch of the pool: never copied
            };

            //	The driver's functions behind the hooks
            PFN_vkCmdWriteTimestamp write = nullptr;
            PFN_vkGetQueryPoolResults get = nullptr;
            PFN_vkResetQueryPool reset = nullptr;

            VkQueryPool pool = VK_NULL_HANDLE; // null while off
            u32 size = 0;                      // queries in the pool
            VK_ReadbackBuffer memory;          // per query: value, availability
            xr_vector<Range> ranges;           // oldest first; a query is in one at most
            u32 driver_reads = 0;              // queries the driver was asked for since the last plot
            u64 checked_connection = ~u64(0);

            static constexpr VkDeviceSize k_stride = 2 * sizeof(u64);
            static constexpr VkQueryResultFlags k_flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT;

            //	Stays off without host-visible, coherent, cached memory
            bool Open(VkQueryPool query_pool)
            {
                constexpr VkMemoryPropertyFlags wanted = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                         VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
                if (!size || !memory.Create(size * k_stride, "gpu profiler timestamps"))
                    return false;
                VkMemoryPropertyFlags got = 0;
                vmaGetAllocationMemoryProperties(HWVK.vma_allocator, memory.alloc, &got);
                if (wanted != (got & wanted))
                {
                    memory.Destroy();
                    return false;
                }
                pool = query_pool;
                return true;
            }

            //	The device must be idle
            void Close()
            {
                Drop();
                pool = VK_NULL_HANDLE;
                memory.Destroy();
            }

            //	Every query is the driver's from here on
            void Drop()
            {
                ranges.clear();
            }

            void Wrote(VkCommandBuffer cmd, u32 query)
            {
                Range* r = !ranges.empty() && State::Recording == ranges.back().state ? &ranges.back() : nullptr;
                if (!r || r->cmd != cmd)
                {
                    if (r)
                        ranges.pop_back(); // never submitted
                    Range next;
                    next.cmd = cmd;
                    next.piece[0] = {query, query + 1};
                    ranges.push_back(next);
                    return;
                }
                Range::Piece& last = r->piece[r->piece[1].end ? 1 : 0];
                if (query == last.end)
                    ++last.end;
                else if (0 == query && !r->piece[1].end && last.end == size)
                    r->piece[1] = {0, 1};
                else
                    r->gap = true;
            }

            //	Records the copy of every frame that was submitted without one
            void RecordCopy(VkCommandBuffer cmd)
            {
                bool recorded = false;
                for (Range& r : ranges)
                {
                    if (State::Waiting != r.state)
                        continue;
                    for (const Range::Piece& p : r.piece)
                        if (p.begin < p.end)
                            vkCmdCopyQueryPoolResults(cmd, pool, p.begin, p.end - p.begin, memory.buffer, p.begin * k_stride,
                                                      k_stride, k_flags);
                    r.stamp = VK_RetireStamp::Frame();
                    r.copy_recorded = recorded = true;
                }
                if (recorded)
                    memory.HostBarrier(cmd);
            }

            //	The command buffer of this frame is on the queue
            void Submitted()
            {
                for (size_t i = 0; i < ranges.size();)
                {
                    Range& r = ranges[i];
                    if (r.copy_recorded)
                    {
                        r.state = State::Copied;
                        r.copy_recorded = false;
                    }
                    else if (State::Recording == r.state)
                    {
                        if (r.gap)
                        {
                            ranges.erase(ranges.begin() + i);
                            continue;
                        }
                        r.state = State::Waiting;
                    }
                    ++i;
                }
            }

            static bool Readable(const Range& r, const VK_RetireGate& gate)
            {
                return State::Copied == r.state && gate.Passed(r.stamp);
            }

            const Range* Find(u32 query) const
            {
                for (const Range& r : ranges)
                    for (const Range::Piece& p : r.piece)
                        if (query >= p.begin && query < p.end)
                            return &r;
                return nullptr;
            }

            void Ask(VkDevice device, u32 first, u32 count, u64* out)
            {
                if (!count)
                    return;
                get(device, pool, first, count, count * k_stride, out, k_stride, k_flags);
                driver_reads += count;
            }

            //	Once per connection: a finished copy against the driver's values
            void Check(VkDevice device, const Range& r)
            {
                const u64 connection = xrProfiler::ConnectionId();
                if (connection == checked_connection)
                    return;
                checked_connection = connection;
                const u64* const copy = reinterpret_cast<const u64*>(memory.mapped);
                u32 total = 0, differ = 0, missing = 0;
                for (const Range::Piece& p : r.piece)
                    for (u32 q = p.begin; q < p.end; ++q, ++total)
                    {
                        u64 driver[2] = {};
                        get(device, pool, q, 1, k_stride, driver, k_stride, k_flags);
                        if (!copy[2 * q + 1])
                            ++missing;
                        else if (!driver[1] || driver[0] != copy[2 * q])
                            ++differ;
                    }
                char msg[128];
                xr_sprintf(msg, "VK: GPU timestamp copy check: %u queries, %u differ, %u missing", total, differ, missing);
                PROF_MSG(msg);
            }

            //	vkGetQueryPoolResults as Tracy calls it: value and availability per query
            void Read(VkDevice device, u32 first, u32 count, u64* out)
            {
                const VK_RetireGate gate(false);
                const u64* const copy = reinterpret_cast<const u64*>(memory.mapped);
                u32 done = 0; // queries before this one are answered
                for (u32 i = 0; i < count; ++i)
                {
                    const u32 q = first + i;
                    const Range* const r = Find(q);
                    //	A frame whose copy is not finished is not available yet, and the driver is not asked
                    const bool pending = r && !Readable(*r, gate);
                    if (r && !pending)
                        Check(device, *r);
                    //	Without a range, or where the copy ran ahead of the timestamp, the driver answers
                    if (!pending && (!r || !copy[2 * q + 1]))
                        continue;
                    Ask(device, first + done, i - done, out + 2 * done);
                    done = i + 1;
                    out[2 * i] = pending ? 0 : copy[2 * q];
                    out[2 * i + 1] = pending ? 0 : copy[2 * q + 1];
                }
                Ask(device, first + done, count - done, out + 2 * done);
            }

            //	vkResetQueryPool: the queries leave their ranges
            void Reset(VkDevice device, u32 first, u32 count)
            {
                if (!count)
                    return; // nothing was available
                const VK_RetireGate gate(false);
                bool busy = false;
                for (Range& r : ranges)
                    for (Range::Piece& p : r.piece)
                    {
                        if (first >= p.end || p.begin >= first + count)
                            continue;
                        if (!Readable(r, gate))
                            busy = true;
                        else if (first <= p.begin)
                            p.begin = _min(first + count, p.end);
                        else
                            p.end = first;
                    }
                //	Tracy resets only what it has read. A reset of a frame that is not readable means the viewer left
                //	after Collect still saw it, and Tracy is resetting the whole pool under queries the GPU still writes.
                if (busy)
                {
                    HWVK.WaitIdle("profiler disconnect");
                    Drop();
                }
                for (size_t i = 0; i < ranges.size();)
                {
                    const Range& r = ranges[i];
                    if (r.piece[0].begin >= r.piece[0].end && r.piece[1].begin >= r.piece[1].end)
                        ranges.erase(ranges.begin() + i);
                    else
                        ++i;
                }
                reset(device, pool, first, count);
            }
        } s_mirror;

        //	What Tracy calls in place of the driver. All forward while the mirror is off.
        VKAPI_ATTR void VKAPI_CALL hook_write_timestamp(VkCommandBuffer cmd, VkPipelineStageFlagBits stage, VkQueryPool pool,
                                                        uint32_t query)
        {
            s_mirror.write(cmd, stage, pool, query);
            if (s_mirror.pool)
                s_mirror.Wrote(cmd, query);
        }

        VKAPI_ATTR VkResult VKAPI_CALL hook_get_results(VkDevice device, VkQueryPool pool, uint32_t first, uint32_t count,
                                                        size_t size, void* data, VkDeviceSize stride, VkQueryResultFlags flags)
        {
            //	Any other shape is Tracy's one waiting read at creation
            if (!s_mirror.pool || QueryMirror::k_flags != flags || QueryMirror::k_stride != stride)
                return s_mirror.get(device, pool, first, count, size, data, stride, flags);
            s_mirror.Read(device, first, count, static_cast<u64*>(data));
            return VK_SUCCESS;
        }

        VKAPI_ATTR void VKAPI_CALL hook_reset(VkDevice device, VkQueryPool pool, uint32_t first, uint32_t count)
        {
            if (s_mirror.pool)
            {
                s_mirror.Reset(device, first, count);
                return;
            }
            if (!count)
                return;
            s_mirror.size = count; // Tracy's constructor resets the whole pool before the mirror opens
            s_mirror.reset(device, pool, first, count);
        }

        bool s_tracy_domains = false; // Tracy gets the calibrateable time domains: tiers 1 and 2

        //	The two lookups Tracy builds its symbol table with
        VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL tracy_instance_proc(VkInstance instance, const char* name)
        {
            //	HWVK holds the EXT or the KHR entry point. For an uncalibrated context the null keeps Tracy from
            //	reading its calibration pointer, which it leaves unset there.
            if (0 == strcmp(name, "vkGetPhysicalDeviceCalibrateableTimeDomainsEXT"))
                return s_tracy_domains
                           ? reinterpret_cast<PFN_vkVoidFunction>(HWVK.pfnGetPhysicalDeviceCalibrateableTimeDomains)
                           : nullptr;
            return vkGetInstanceProcAddr(instance, name);
        }

        VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL tracy_device_proc(VkDevice device, const char* name)
        {
            if (0 == strcmp(name, "vkGetCalibratedTimestampsEXT"))
                return reinterpret_cast<PFN_vkVoidFunction>(HWVK.pfnGetCalibratedTimestamps);
            const PFN_vkVoidFunction driver = vkGetDeviceProcAddr(device, name);
            if (0 == strcmp(name, "vkCmdWriteTimestamp"))
            {
                s_mirror.write = reinterpret_cast<PFN_vkCmdWriteTimestamp>(driver);
                return reinterpret_cast<PFN_vkVoidFunction>(hook_write_timestamp);
            }
            if (0 == strcmp(name, "vkGetQueryPoolResults"))
            {
                s_mirror.get = reinterpret_cast<PFN_vkGetQueryPoolResults>(driver);
                return reinterpret_cast<PFN_vkVoidFunction>(hook_get_results);
            }
            if (0 == strcmp(name, "vkResetQueryPool"))
            {
                s_mirror.reset = reinterpret_cast<PFN_vkResetQueryPool>(driver);
                return reinterpret_cast<PFN_vkVoidFunction>(hook_reset);
            }
            return driver;
        }

        // Tracy looks at the first 4 calibrateable domains only: a QPC domain reported beyond them would be
        // invisible to it, so it is not counted here either.
        bool probe_qpc_domain()
        {
            if (!HWVK.pfnGetPhysicalDeviceCalibrateableTimeDomains || !HWVK.pfnGetCalibratedTimestamps)
                return false;
            u32 count = 0;
            if (VK_SUCCESS != HWVK.pfnGetPhysicalDeviceCalibrateableTimeDomains(HWVK.physical_device, &count, nullptr) ||
                0 == count)
                return false;
            if (count > k_tracy_domain_cap)
                count = k_tracy_domain_cap;
            VkTimeDomainEXT domains[k_tracy_domain_cap];
            const VkResult res = HWVK.pfnGetPhysicalDeviceCalibrateableTimeDomains(HWVK.physical_device, &count, domains);
            if (VK_SUCCESS != res && VK_INCOMPLETE != res)
                return false;
            for (u32 i = 0; i < count; ++i)
                if (VK_TIME_DOMAIN_QUERY_PERFORMANCE_COUNTER_EXT == domains[i])
                    return true;
            return false;
        }

        // Tracy writes timestamps with vkCmdWriteTimestamp on the graphics queue, and converts them with the period.
        bool graphics_queue_has_timestamps()
        {
            if (!(HWVK.physical_device_props.limits.timestampPeriod > 0.f))
                return false;
            u32 n = 0;
            vkGetPhysicalDeviceQueueFamilyProperties(HWVK.physical_device, &n, nullptr);
            if (HWVK.queue_family_graphics >= n)
                return false;
            xr_vector<VkQueueFamilyProperties> props(n);
            vkGetPhysicalDeviceQueueFamilyProperties(HWVK.physical_device, &n, props.data());
            return props[HWVK.queue_family_graphics].timestampValidBits > 0;
        }

        // Tiers 2 and 3: Tracy begins, ends, submits and waits for `cmd` on the graphics queue itself, up to
        // three times (reset, timestamp, reset), so it takes a command buffer that is not recording. It
        // re-begins one it already ran, hence RESET_COMMAND_BUFFER on a pool of its own.
        TracyVkCtx create_with_queue(bool calibrated)
        {
            VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
            pci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT | VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
            pci.queueFamilyIndex = HWVK.queue_family_graphics;
            VkCommandPool pool = VK_NULL_HANDLE;
            if (VK_SUCCESS != vkCreateCommandPool(HWVK.device, &pci, nullptr, &pool))
                return nullptr;

            TracyVkCtx ctx = nullptr;
            VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
            ai.commandPool = pool;
            ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
            ai.commandBufferCount = 1;
            VkCommandBuffer cmd = VK_NULL_HANDLE;
            if (VK_SUCCESS == vkAllocateCommandBuffers(HWVK.device, &ai, &cmd))
            {
                // The queue is shared with upload threads
                xrCriticalSectionGuard guard(HWVK.queue_guard);
                ctx = calibrated
                          ? TracyVkContextCalibrated(HWVK.instance, HWVK.physical_device, HWVK.device, HWVK.queue_graphics, cmd,
                                                     tracy_instance_proc, tracy_device_proc)
                          : TracyVkContext(HWVK.instance, HWVK.physical_device, HWVK.device, HWVK.queue_graphics, cmd,
                                           tracy_instance_proc, tracy_device_proc);
            }
            // Tracy waited for the queue to go idle, so nothing still uses the pool
            vkDestroyCommandPool(HWVK.device, pool, nullptr);
            return ctx;
        }

        // One cache line per counter: they are bumped from the render thread and from loader and pipeline-build
        // threads, and adjacent atomics would bounce one line between those cores on every bump.
        struct alignas(64) Counter
        {
            std::atomic<u64> v{0};
        };

        struct Counters
        {
            Counter pso_misses;
            Counter set0_fallback_allocs;
            Counter barriers;
            Counter emergency_evictions;
            Counter render_scopes;
            Counter undefined_transitions;
            // Bumped by every draw, so not atomic: one thread at a time records a frame and drains it
            u64 push_descriptors = 0;
            u64 desc_push[3] = {};
        } s_counters;

        void bump(Counter& c, u64 n = 1)
        {
            c.v.fetch_add(n, std::memory_order_relaxed);
        }
    } // namespace

    void Init()
    {
        if (s_ctx)
            Destroy();

        // Tiers 2 and 3 submit to the graphics queue and wait for it, which never returns on a lost device
        if (0 != HWVK.device_lost.load(std::memory_order_relaxed))
            return;

        if (!graphics_queue_has_timestamps())
        {
            RendererLog(ELogCategory::Device, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                        "VK: Tracy GPU timeline off - the graphics queue family has no timestamp support");
            return;
        }

        const bool qpc = probe_qpc_domain();
        s_tracy_domains = qpc;
        int tier = 0;
        if (HWVK.has_host_query_reset && qpc)
        {
            // Core since 1.2 and required of a 1.3 device, so the core name always resolves
            if (vkGetDeviceProcAddr(HWVK.device, "vkResetQueryPool"))
            {
                s_ctx = TracyVkContextHostCalibrated(HWVK.instance, HWVK.physical_device, HWVK.device, tracy_instance_proc,
                                                     tracy_device_proc);
                s_host_reset = true;
                tier = 1;
            }
        }
        if (!s_ctx)
        {
            s_ctx = create_with_queue(qpc);
            s_host_reset = false;
            tier = qpc ? 2 : 3;
        }
        if (!s_ctx)
        {
            RendererLog(ELogCategory::Device, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "VK: Tracy GPU timeline off - could not create the Vulkan context");
            return;
        }

        TracyVkContextName(s_ctx, "Vulkan Graphics", 15);
        if (1 == tier && !s_mirror.Open(s_ctx->GetQueryPool()))
            RendererLog(ELogCategory::Device, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                        "VK: Tracy reads GPU timestamps from the query pool - no cached host memory for a copy");
        s_thread.store(GetCurrentThreadId(), std::memory_order_relaxed);
        s_depth = 0;
        s_phase_overflow = 0;
        const char* const tier_name = 1 == tier ? "host-calibrated" : (2 == tier ? "calibrated" : "uncalibrated");
        RendererLog(ELogCategory::Device, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK: Tracy GPU timeline on, tier %d (%s)", tier, tier_name);
        // Once per process: Init also runs after an abandoned frame, and each line sent stays for the rest of the run
        static bool s_tier_sent = false;
        if (!s_tier_sent)
        {
            s_tier_sent = true;
            char info[96];
            xr_sprintf(info, sizeof(info), "VK: Tracy GPU timeline on, tier %d (%s)", tier, tier_name);
            PROF_APP_INFO(info);
        }
    }

    void Destroy()
    {
        if (!s_ctx)
            return;
        // Open zones are abandoned, not closed: teardown comes after the frame command buffers stopped recording
        s_depth = 0;
        s_phase_overflow = 0;
        s_recorded_this_frame = false;
        s_was_connected = false;
        s_mirror.Close();
        TracyVkDestroy(s_ctx);
        s_ctx = nullptr;
        s_host_reset = false;
        s_thread.store(0, std::memory_order_relaxed);
    }

    void AbandonFrame()
    {
        if (!s_ctx)
            return;
        // The caller idled the device, so the driver can answer for every query
        s_mirror.Drop();
        // Each context takes a new 8-bit Tracy id and a new "Vulkan Graphics" track, so one is rebuilt only when
        // this frame wrote timestamps that were never collected.
        if (!s_recorded_this_frame)
        {
            pop_to(0, VK_NULL_HANDLE);
            s_phase_overflow = 0;
            return;
        }
        Destroy();
        Init();
    }

    void Collect(VkCommandBuffer cmd)
    {
        if (!s_ctx)
            return;
        s_thread.store(GetCurrentThreadId(), std::memory_order_relaxed);
        pop_to(0, cmd);
        s_phase_overflow = 0;
        const bool disconnect_reset = s_was_connected && !TracyIsConnected;
        // A disconnected Collect resets the whole pool, which is only valid on the GPU timeline while the
        // previous frame may still be in flight. Otherwise the host path reads and resets finished queries
        // only, and leaves the timestamps still in flight alone.
        const bool host = s_host_reset && !disconnect_reset;
        if (VK_NULL_HANDLE == cmd)
        {
            // Without a command buffer the disconnect reset waits for the next Collect that has one
            if (host)
            {
                TracyVkCollectHost(s_ctx);
                if (s_mirror.pool)
                {
                    PROF_PLOT("VK/Timestamp Driver Reads", s_mirror.driver_reads);
                    s_mirror.driver_reads = 0;
                }
            }
            return;
        }
        if (disconnect_reset)
        {
            // The disconnected Collect below resets the pool on the GPU timeline
            VkMemoryBarrier2 barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
            barrier.srcStageMask = VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT;
            barrier.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
            vk_barrier::Record(cmd, barrier);
            s_was_connected = false;
            // The reset covers every query, so this frame copies none
            s_mirror.Drop();
        }
        // Tier 1 reads back and resets without a command buffer: EndFrame calls again after the submit
        if (host)
        {
            s_mirror.RecordCopy(cmd);
            return;
        }
        // Collect records vkCmdResetQueryPool into cmd; keep the dirty bit until vkQueueSubmit2
        // succeeds so a failed vkEndCommandBuffer still triggers AbandonFrame().
        if (TracyIsConnected || disconnect_reset)
            s_recorded_this_frame = true;
        TracyVkCollect(s_ctx, cmd);
    }

    void NoteSubmitted()
    {
        s_recorded_this_frame = false;
        s_mirror.Submitted();
    }

    void EnterPhase(VkCommandBuffer cmd, u32 phase, LPCSTR name, u32 color)
    {
        if (!s_ctx || VK_NULL_HANDLE == cmd || !recording_thread())
            return;
        drop_stale(cmd);
        if (s_depth >= k_max_depth)
        {
            ++s_phase_overflow;
            return;
        }

        Entry& e = s_stack[s_depth];
        e = {cmd, 0, Kind::Phase, false};
        // An unconnected profiler makes Tracy's scope inert, so no timestamp is written either
        if (phase < kMaxPhases && name && TracyIsConnected)
        {
            tracy::SourceLocationData& loc = s_phase_loc[phase];
            if (!loc.name)
                loc = {name, name, __FILE__, uint32_t(__LINE__), color & 0x00ffffffu};
            new (s_storage[s_depth]) Scope(s_ctx, &loc, cmd, true);
            e.active = true;
            s_recorded_this_frame = true;
            s_was_connected = true;
        }
        ++s_depth;
    }

    void LeavePhase(VkCommandBuffer cmd)
    {
        if (!s_ctx || VK_NULL_HANDLE == cmd || !recording_thread())
            return;
        if (s_phase_overflow)
        {
            --s_phase_overflow;
            return;
        }
        for (u32 i = s_depth; i-- > 0;)
            if (Kind::Phase == s_stack[i].kind)
            {
                pop_to(i, cmd);
                return;
            }
    }

    u32 BeginScope(VkCommandBuffer cmd, LPCWSTR name)
    {
        if (!s_ctx || !name || VK_NULL_HANDLE == cmd || !TracyIsConnected || !recording_thread())
            return no_scope;
        drop_stale(cmd);
        if (s_depth >= k_max_depth)
            return no_scope;

        if (++s_next_token == no_scope)
            s_next_token = 1;
        s_stack[s_depth] = {cmd, s_next_token, Kind::Named, true};
        new (s_storage[s_depth]) Scope(s_ctx, &intern(name)->loc, cmd, true);
        s_recorded_this_frame = true;
        s_was_connected = true;
        ++s_depth;
        return s_next_token;
    }

    void EndScope(VkCommandBuffer cmd, u32 scope)
    {
        if (no_scope == scope || !s_ctx || !recording_thread())
            return;
        // A handle whose zone a phase exit or Collect already closed is not on the stack
        for (u32 i = s_depth; i-- > 0;)
            if (Kind::Named == s_stack[i].kind && scope == s_stack[i].token)
            {
                pop_to(i, cmd);
                return;
            }
    }

    void NotePsoMiss()
    {
        bump(s_counters.pso_misses);
    }
    void NotePushDescriptor()
    {
        ++s_counters.push_descriptors;
    }
    void NoteSet0FallbackAlloc()
    {
        bump(s_counters.set0_fallback_allocs);
    }
    void NoteBarrier()
    {
        bump(s_counters.barriers);
    }
    void NoteEmergencyEviction()
    {
        bump(s_counters.emergency_evictions);
    }
    void NoteRenderScope()
    {
        bump(s_counters.render_scopes);
    }

    void NoteUndefinedTransitions(const VkImageMemoryBarrier2* images, u32 count)
    {
        u32 undefined = 0;
        for (u32 i = 0; i < count; ++i)
            undefined += (VK_IMAGE_LAYOUT_UNDEFINED == images[i].oldLayout) ? 1u : 0u;
        if (undefined)
            bump(s_counters.undefined_transitions, undefined);
    }

    void NoteDescriptorPush(u32 kind)
    {
        if (kind < 3)
            ++s_counters.desc_push[kind];
    }

    FrameCounters TakeFrameCounters()
    {
        FrameCounters out;
        out.pso_misses = s_counters.pso_misses.v.exchange(0, std::memory_order_relaxed);
        out.push_descriptors = std::exchange(s_counters.push_descriptors, 0);
        out.set0_fallback_allocs = s_counters.set0_fallback_allocs.v.exchange(0, std::memory_order_relaxed);
        out.barriers = s_counters.barriers.v.exchange(0, std::memory_order_relaxed);
        out.emergency_evictions = s_counters.emergency_evictions.v.exchange(0, std::memory_order_relaxed);
        out.render_scopes = s_counters.render_scopes.v.exchange(0, std::memory_order_relaxed);
        out.undefined_transitions = s_counters.undefined_transitions.v.exchange(0, std::memory_order_relaxed);
        out.desc_push_none = std::exchange(s_counters.desc_push[0], 0);
        out.desc_push_buffers = std::exchange(s_counters.desc_push[1], 0);
        out.desc_push_all = std::exchange(s_counters.desc_push[2], 0);
        return out;
    }
} // namespace vkGpuProfiler

#endif // XR_PROFILER_ENABLED
