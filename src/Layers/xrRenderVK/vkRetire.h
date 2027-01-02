#pragma once

// When a retired GPU object may be freed: the rule for the deferred-release lists of buffers, images, samplers and
// the shader bus resources. Shader modules and pipelines are not on such a list and follow other rules.
//
// An object released mid-frame may already be named by the frame still being recorded, so the free waits for that
// frame's own submit, which signals FrameLoopVK.timeline_next + 1; timeline_next itself still holds the previous
// frame's value. A full swapchain recreate restarts the timeline at zero after idling the device, so a value from
// an older epoch is not comparable with the new timeline: such an object is free.

// Taken when the object is released.
struct VK_RetireStamp
{
    u64 frame = 0;
    u64 epoch = 0;
    u64 upload = 0; // upload timeline value to wait for as well; 0 = none

    // For an object only frame command buffers name.
    static VK_RetireStamp Frame();
    // For an object an asynchronous upload may also name.
    static VK_RetireStamp FrameAndUpload();
};

// One look at both timelines, for one pass over a list.
class VK_RetireGate
{
public:
    // force: every stamp passes. Only legal with the device idle and no upload batch open.
    explicit VK_RetireGate(bool force);
    bool Passed(const VK_RetireStamp& stamp) const;

private:
    bool m_force;
    bool m_have_timeline = false;
    u64 m_epoch = 0;
    u64 m_frame_completed = 0;
    u64 m_upload_completed = 0;
};

// Frees and removes every entry of `list` whose `stamp` the gate passes. Order is not kept.
template <class List, class Free>
void vk_reap_retired(List& list, const VK_RetireGate& gate, Free&& free_entry)
{
    for (size_t i = 0; i < list.size();)
    {
        if (!gate.Passed(list[i].stamp))
        {
            ++i;
            continue;
        }
        free_entry(list[i]);
        list[i] = list.back();
        list.pop_back();
    }
}
