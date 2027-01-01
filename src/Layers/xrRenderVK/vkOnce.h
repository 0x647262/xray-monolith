// vkOnce.h : once-per-site gate for log lines that must not repeat. Also reaches the offline shader validator
// through vkShaderShim.h, so it uses nothing but the Windows headers.
#pragma once

//	TRUE for the first evaluation of one expansion site in the process, from any thread; FALSE afterwards. Each
//	expansion has its own latch, because each lambda is a distinct type.
#define R5_FIRST_TIME()                                                   \
	([]() noexcept                                                        \
	{                                                                     \
		static volatile LONG s_done = 0;                                  \
		return 0 == ::InterlockedExchange(&s_done, 1);                    \
	}())
