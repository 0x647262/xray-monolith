#pragma once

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

//	Holds the main loop to one frame per interval. Deadlines are counted from an anchor, so the error of one wait
//	does not add to the next. Main thread only.
class CFramePacer
{
public:
    //	Waits for the next deadline. The first call, a new interval and a missed deadline restart the count from
    //	now and return at once, so a hitch, a load or an uncapped stretch is never followed by a burst of short
    //	frames.
    void Wait(u64 interval_ticks);

private:
    void SleepUntil(u64 deadline);
    bool TimerSleep(u64 ticks);

    u64 m_anchor = 0;
    u64 m_step = 0;
    u64 m_interval = 0;
    void* m_timer = nullptr; //	lives as long as the process
    bool m_timer_tried = false;
};
