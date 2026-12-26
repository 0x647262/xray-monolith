//	Adapted from DXVK (https://github.com/doitsujin/dxvk):
//	  src/util/util_sleep.cpp: sleep for most of the wait, spin for the rest
//	  src/dxvk/dxvk_presenter.cpp: frame deadlines counted from a reference that a missed deadline moves
//	Altered version: written for this engine's main loop, on a high-resolution waitable timer with Sleep as the
//	fallback instead of NtDelayExecution.
//
//	Copyright (c) 2017 Philip Rebohle
//	Copyright (c) 2019 Joshua Ashton
//	Copyright (c) 2019 Robin Kertels
//	Copyright (c) 2023 Jeffrey Ellison
//
//	zlib/libpng license
//
//	This software is provided 'as-is', without any express or implied
//	warranty. In no event will the authors be held liable for any damages
//	arising from the use of this software.
//
//	Permission is granted to anyone to use this software for any purpose,
//	including commercial applications, and to alter it and redistribute it
//	freely, subject to the following restrictions:
//
//	- The origin of this software must not be misrepresented; you must not
//	  claim that you wrote the original software. If you use this software
//	  in a product, an acknowledgment in the product documentation would be
//	  appreciated but is not required.
//
//	- Altered source versions must be plainly marked as such, and must not
//	  be misrepresented as being the original software.
//
//	- This notice may not be removed or altered from any source distribution.

#include "stdafx.h"
#include "FramePacer.h"
#include <intrin.h>

namespace
{
    constexpr u64 kTimerUnitsPerSecond = 10'000'000; //	waitable timers count in 100 ns
    //	What is left to the spin. The timer woke up to about 0.6 ms late in measurements, Sleep up to a tick more.
    constexpr u64 kTimerMarginUs = 1000;
    constexpr u64 kSleepMarginUs = 2000;

    u64 us_to_ticks(u64 us)
    {
        return us * CPU::qpc_freq / 1'000'000;
    }
} // namespace

void CFramePacer::Wait(u64 interval_ticks)
{
    const u64 now = CPU::QPC();
    const u64 deadline = m_anchor + (m_step + 1) * interval_ticks;
    if (interval_ticks != m_interval || now >= deadline)
    {
        m_anchor = now;
        m_step = 0;
        m_interval = interval_ticks;
        return;
    }
    ++m_step;
    SleepUntil(deadline);
}

void CFramePacer::SleepUntil(u64 deadline)
{
    if (!m_timer_tried)
    {
        m_timer_tried = true;
        //	Null before Windows 10 1803, where Sleep takes over.
        m_timer = CreateWaitableTimerExW(nullptr, nullptr, CREATE_WAITABLE_TIMER_HIGH_RESOLUTION, TIMER_ALL_ACCESS);
    }

    const u64 margin = us_to_ticks(m_timer ? kTimerMarginUs : kSleepMarginUs);
    for (u64 now = CPU::QPC(); now + margin < deadline; now = CPU::QPC())
    {
        const u64 ticks = deadline - margin - now;
        if (m_timer && TimerSleep(ticks))
            continue;
        //	The engine sets a 1 ms timer period at start-up, so Sleep is good to about a millisecond.
        const DWORD ms = DWORD(ticks * 1000 / CPU::qpc_freq);
        if (!ms)
            break;
        Sleep(ms);
    }
    while (CPU::QPC() < deadline)
        _mm_pause();
}

bool CFramePacer::TimerSleep(u64 ticks)
{
    LARGE_INTEGER due;
    due.QuadPart = -LONGLONG(ticks * kTimerUnitsPerSecond / CPU::qpc_freq);
    if (!due.QuadPart)
        return false;
    return SetWaitableTimer(m_timer, &due, 0, nullptr, nullptr, FALSE) &&
           WaitForSingleObject(m_timer, INFINITE) == WAIT_OBJECT_0;
}
