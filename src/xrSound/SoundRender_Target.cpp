#include "stdafx.h"
#pragma hdrstop

#include "SoundRender_Target.h"
#include "SoundRender_Core.h"
#include "SoundRender_Emitter.h"
#include "SoundRender_Source.h"

CSoundRender_Target::CSoundRender_Target()
{
    m_pEmitter = 0;
    rendering = FALSE;
    wave = 0;
}

CSoundRender_Target::~CSoundRender_Target()
{
    VERIFY(wave == 0);
}

BOOL CSoundRender_Target::_initialize()
{
    return TRUE;
}

void CSoundRender_Target::_destroy()
{
    m_pEmitter = nullptr;
    rendering = FALSE;
    wave = 0;
}

void CSoundRender_Target::start(CSoundRender_Emitter* E)
{
    R_ASSERT(E);

    // *** Initial buffer startup ***
    // 1. Fill parameters
    // 4. Load 2 blocks of data (as much as possible)
    // 5. Deferred-play-signal (emitter-exist, rendering-false)
    m_pEmitter = E;
    rendering = FALSE;
    attach();
}

void CSoundRender_Target::render()
{
    rendering = TRUE;
}

void CSoundRender_Target::stop()
{
    dettach();
    m_pEmitter = NULL;
    rendering = FALSE;
}

void CSoundRender_Target::rewind()
{
    R_ASSERT(rendering);
}

void CSoundRender_Target::update()
{
    R_ASSERT(m_pEmitter);
}

void CSoundRender_Target::fill_parameters()
{
    VERIFY(m_pEmitter);
}

extern int ov_seek_func(void* datasource, s64 offset, int whence);
extern size_t ov_read_func(void* ptr, size_t size, size_t nmemb, void* datasource);
extern int ov_close_func(void* datasource);
extern long ov_tell_func(void* datasource);

// Touches every page of the file through a reader of its own and discards the data, so that the system
// file cache holds the file before the decoder gets there and a refill does not wait for the drive.
static void read_into_file_cache(LPCSTR path)
{
    PROF_EVENT("Sound: read ahead", PROF_CAT(Streaming));
    IReader* reader = FS.r_open(path);
    if (!reader)
        return;

    const int page_size = 4096;
    const volatile u8* data = static_cast<const volatile u8*>(reader->pointer());
    const int length = reader->length();
    for (int pos = 0; pos < length; pos += page_size)
        (void)data[pos];
    if (length > 0)
        (void)data[length - 1];

    FS.r_close(reader);
}

void CSoundRender_Target::attach()
{
    VERIFY(0 == wave);
    VERIFY(m_pEmitter);
    ov_callbacks ovc = {ov_read_func, ov_seek_func, ov_close_func, ov_tell_func};
    wave = FS.r_open(m_pEmitter->source()->pname.c_str());
    R_ASSERT3(wave && wave->length(), "Can't open wave file:", m_pEmitter->source()->pname.c_str());
    ov_open_callbacks(wave, &ovf, NULL, 0, ovc);
    VERIFY(0 != wave);

    // A sound that fits in the blocks filled at start (at least sdef_target_block ms each) is read completely there.
    const CSoundRender_Source* source = m_pEmitter->source();
    if (u64(source->dwBytesTotal) * 1000 > u64(sdef_target_size) * source->m_wformat.nAvgBytesPerSec)
        SoundRender->read_ahead_tasks.run([path = xr_string(source->pname.c_str())]
                                          {
                                              read_into_file_cache(path.c_str());
                                          });
}

void CSoundRender_Target::dettach()
{
    if (wave)
    {
        ov_clear(&ovf);
        FS.r_close(wave);
    }
}
