// vkResidency_internal.h : the transition state and admission core that vkResidency.cpp and
// vkResidencyAuto.cpp share. Not part of the interface in vkResidency.h; include it only from those two
// files, after their other includes.

#pragma once

#include "vkResidency.h"

// $user$ and bNoEvict textures are owner-managed: residency never admits,
// demotes or cold-evicts them (r5_vk_residency_admit), so every snapshot and
// scan filter must bucket the two together.
inline bool r5_residency_owner_managed(const CTexture* t)
{
    return t->flags.bUser || t->bNoEvict;
}

//	Shared state, all under r5_vk_residency_guard unless noted. Defined in vkResidency.cpp; the admissions
//	window is defined in vkResidencyAuto.cpp.
extern xrCriticalSection r5_vk_residency_guard;
extern BOOL r5_vk_residency_tasks_admitted;
extern xr_task_group r5_vk_residency_tasks;
extern xr_unordered_map<CTexture*, u32> r5_vk_residency_pending;
extern u32 r5_vk_residency_worker_count;
extern u64 r5_vk_residency_worker_bytes;
extern u32 r5_vk_promotion_requests, r5_vk_demotion_requests;
extern u32 r5_vk_promotion_publishes, r5_vk_demotion_publishes;
extern u32 r5_vk_residency_stale_discards;
extern u32 r5_vk_residency_admissions_window;

struct R5ResidencyCompletion
{
    ref_texture t;
    u32 generation = 0;
    u32 from_skip = 0;
    u32 to_skip = 0;
    VkImage candidate = VK_NULL_HANDLE;
    u32 mem_usage = 0;
    u64 candidate_bytes = 0;
    // Demotion bytes that become spendable credit only after this candidate publishes and retires its
    // old image. Banking at admission would be wrong: the old image and the candidate coexist until
    // publish, so a recovery admitted in that window could spend memory not yet freed.
    u64 published_demote_credit_bytes = 0;
    // Credit this promotion's admission debited from s_auto_demote_credit_bytes. Handed back if the
    // build fails or is discarded: nothing was recovered, so the credit is still owed.
    u64 spent_credit_bytes = 0;
    BOOL ok = FALSE;
    LPCSTR fail_reason = nullptr; // string literal only - safe across the async boundary
};

//	The completion queue, under its own lock.
extern xrCriticalSection r5_vk_residency_completion_guard;
extern xr_vector<R5ResidencyCompletion> r5_vk_residency_completions;

enum class R5ResidencyAdmitResult : u8
{
    Admitted,
    NoOpAlready,
    Rejected
};

//	The admission core (contract at its definition in vkResidency.cpp).
R5ResidencyAdmitResult r5_vk_residency_admit(CTexture* t, LPCSTR name, u32 skip, u32 wanted_to_record,
                                             BOOL is_manual, u64 published_demote_credit_bytes,
                                             u64 spent_credit_bytes, u32* out_generation);
