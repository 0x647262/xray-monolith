// vkCubeMips.cpp : see vkCubeMips.h.

#include "stdafx.h"
#include "vkCubeMips.h"
#include "vkTexture_internal.h"

#include <emmintrin.h>

namespace
{
    // One texel in 8.8 fixed point, in the file's channel order. The fraction keeps ten steps of averaging from
    // drifting, which would show in a night sky.
    struct Texel
    {
        u16 c[4];
    };
    static_assert(8 == sizeof(Texel), "two texels fill one SSE register");

    enum class ELayout
    {
        Bytes,
        BC1,
        BC3
    };

    bool layout_of(VkFormat format, ELayout& layout)
    {
        switch (format)
        {
        case VK_FORMAT_R8G8B8A8_UNORM:
        case VK_FORMAT_R8G8B8A8_SRGB:
        case VK_FORMAT_B8G8R8A8_UNORM:
        case VK_FORMAT_B8G8R8A8_SRGB:
            layout = ELayout::Bytes;
            return true;
        case VK_FORMAT_BC1_RGBA_UNORM_BLOCK:
        case VK_FORMAT_BC1_RGBA_SRGB_BLOCK:
            layout = ELayout::BC1;
            return true;
        case VK_FORMAT_BC3_UNORM_BLOCK:
        case VK_FORMAT_BC3_SRGB_BLOCK:
            layout = ELayout::BC3;
            return true;
        default:
            return false;
        }
    }

    constexpr u32 k_one = 255 << 8;

    u32 half(u32 extent)
    {
        return extent > 1 ? extent >> 1 : 1;
    }

    u16 read16(const u8* p)
    {
        return u16(p[0] | (p[1] << 8));
    }
    void write16(u8* p, u32 v)
    {
        p[0] = u8(v);
        p[1] = u8(v >> 8);
    }

    // ---- decode ----

    void decode_colour(const u8* block, bool punch_through, Texel (&out)[16])
    {
        const u32 c0 = read16(block), c1 = read16(block + 2);
        u32 palette[4][4];
        const u32 ends[2] = {c0, c1};
        for (u32 e = 0; e < 2; ++e)
        {
            palette[e][0] = ((ends[e] >> 11) & 31) * k_one / 31;
            palette[e][1] = ((ends[e] >> 5) & 63) * k_one / 63;
            palette[e][2] = (ends[e] & 31) * k_one / 31;
            palette[e][3] = k_one;
        }
        const bool three_colour = punch_through && c0 <= c1;
        for (u32 c = 0; c < 4; ++c)
        {
            const u32 a = palette[0][c], b = palette[1][c];
            palette[2][c] = three_colour ? (a + b) / 2 : (2 * a + b) / 3;
            palette[3][c] = three_colour ? 0 : (a + 2 * b) / 3;
        }
        u32 bits = read16(block + 4) | (u32(read16(block + 6)) << 16);
        for (Texel& t : out)
        {
            for (u32 c = 0; c < 4; ++c)
                t.c[c] = u16(palette[bits & 3][c]);
            bits >>= 2;
        }
    }

    void decode_alpha(const u8* block, Texel (&out)[16])
    {
        const u32 a0 = block[0] << 8, a1 = block[1] << 8;
        u32 palette[8] = {a0, a1};
        if (a0 > a1)
            for (u32 i = 1; i < 7; ++i)
                palette[i + 1] = ((7 - i) * a0 + i * a1) / 7;
        else
        {
            for (u32 i = 1; i < 5; ++i)
                palette[i + 1] = ((5 - i) * a0 + i * a1) / 5;
            palette[6] = 0;
            palette[7] = k_one;
        }
        u64 bits = 0;
        for (u32 i = 0; i < 6; ++i)
            bits |= u64(block[2 + i]) << (8 * i);
        for (Texel& t : out)
        {
            t.c[3] = u16(palette[bits & 7]);
            bits >>= 3;
        }
    }

    // The four texel rows from `row`, a multiple of 4, into `strip`. Rows and columns past the level's edge are
    // left alone or hold block padding; no caller reads them.
    void load_strip(ELayout layout, const u8* level, u32 width, u32 height, u32 row, Texel* strip, u32 pitch)
    {
        if (ELayout::Bytes == layout)
        {
            for (u32 y = row; y < _min(row + 4, height); ++y)
            {
                const u8* src = level + size_t(y) * width * 4;
                Texel* dst = strip + size_t(y - row) * pitch;
                for (u32 x = 0; x < width; ++x, src += 4)
                    for (u32 c = 0; c < 4; ++c)
                        dst[x].c[c] = u16(src[c] << 8);
            }
            return;
        }
        const u32 block_bytes = ELayout::BC1 == layout ? 8 : 16;
        const u32 blocks = (width + 3) / 4;
        const u8* src = level + size_t(row / 4) * blocks * block_bytes;
        Texel block[16];
        for (u32 bx = 0; bx < blocks; ++bx, src += block_bytes)
        {
            decode_colour(src + block_bytes - 8, ELayout::BC1 == layout, block);
            if (ELayout::BC3 == layout)
                decode_alpha(src, block);
            for (u32 y = 0; y < 4; ++y)
                CopyMemory(strip + size_t(y) * pitch + bx * 4, block + y * 4, 4 * sizeof(Texel));
        }
    }

    // ---- 2x2 average ----

    // Averages the stored values. D3DX averages _SRGB formats in linear light, so the levels built for such a cube
    // come out darker than its own.
    // `dst` may be the start of `row0` or lie before it: every texel is read before its place is written.
    void average_rows(const Texel* row0, const Texel* row1, u32 width, Texel* dst)
    {
        const u32 out = half(width);
        u32 x = 0;
        for (; x + 2 <= out; x += 2)
        {
            const auto pair = [&](const Texel* row, u32 at)
            {
                return _mm_loadu_si128((const __m128i*)(row + at));
            };
            const __m128i left = _mm_avg_epu16(pair(row0, x * 2), pair(row1, x * 2));
            const __m128i right = _mm_avg_epu16(pair(row0, x * 2 + 2), pair(row1, x * 2 + 2));
            _mm_storeu_si128((__m128i*)(dst + x),
                             _mm_avg_epu16(_mm_unpacklo_epi64(left, right), _mm_unpackhi_epi64(left, right)));
        }
        for (; x < out; ++x)
        {
            const u32 x0 = x * 2, x1 = _min(x0 + 1, width - 1);
            Texel t;
            for (u32 c = 0; c < 4; ++c)
                t.c[c] = u16((u32(row0[x0].c[c]) + row0[x1].c[c] + row1[x0].c[c] + row1[x1].c[c] + 2) / 4);
            dst[x] = t;
        }
    }

    // ---- encode ----

    struct ColourFit
    {
        u32 ends[2];   // R5G6B5
        u32 steps[16]; // position from ends[0] to ends[1], 0 to `span`
        float error;
    };

    u32 quantise565(const float (&v)[3])
    {
        const auto q = [](float value, float top)
        {
            return u32(clampr(value / 255.f, 0.f, 1.f) * top + .5f);
        };
        return (q(v[0], 31.f) << 11) | (q(v[1], 63.f) << 5) | q(v[2], 31.f);
    }

    // Rounds the endpoints to R5G6B5 and gives each texel the nearest of the span + 1 colours between them.
    void fit_steps(const float (*texels)[3], u32 count, u32 span, const float (&from)[3], const float (&to)[3],
                   ColourFit& fit)
    {
        fit.ends[0] = quantise565(from);
        fit.ends[1] = quantise565(to);
        float a[3], d[3], length_sq = 0.f;
        for (u32 c = 0; c < 3; ++c)
        {
            const u32 shift = 0 == c ? 11 : 1 == c ? 5
                                                   : 0,
                      top = 1 == c ? 63 : 31;
            a[c] = float((fit.ends[0] >> shift) & top) * 255.f / float(top);
            d[c] = float((fit.ends[1] >> shift) & top) * 255.f / float(top) - a[c];
            length_sq += d[c] * d[c];
        }
        const float scale = length_sq > 0.f ? float(span) / length_sq : 0.f;
        fit.error = 0.f;
        for (u32 i = 0; i < count; ++i)
        {
            const float* t = texels[i];
            const float along = ((t[0] - a[0]) * d[0] + (t[1] - a[1]) * d[1] + (t[2] - a[2]) * d[2]) * scale;
            const u32 step = u32(clampr(along, 0.f, float(span)) + .5f);
            fit.steps[i] = step;
            const float w = float(step) / float(span);
            for (u32 c = 0; c < 3; ++c)
            {
                const float e = a[c] + d[c] * w - t[c];
                fit.error += e * e;
            }
        }
    }

    // The endpoints that fit the texels best with their steps kept. False when all texels share one step.
    bool refit_ends(const float (*texels)[3], u32 count, u32 span, const ColourFit& fit, float (&from)[3], float (&to)[3])
    {
        float aa = 0.f, ab = 0.f, bb = 0.f, at[3] = {}, bt[3] = {};
        for (u32 i = 0; i < count; ++i)
        {
            const float b = float(fit.steps[i]) / float(span), a = 1.f - b;
            aa += a * a;
            ab += a * b;
            bb += b * b;
            for (u32 c = 0; c < 3; ++c)
            {
                at[c] += a * texels[i][c];
                bt[c] += b * texels[i][c];
            }
        }
        const float det = aa * bb - ab * ab;
        if (det < 1e-4f)
            return false;
        for (u32 c = 0; c < 3; ++c)
        {
            from[c] = (at[c] * bb - bt[c] * ab) / det;
            to[c] = (bt[c] * aa - at[c] * ab) / det;
        }
        return true;
    }

    // The two ends of the texels' spread along its longest direction.
    void spread_ends(const float (*texels)[3], u32 count, float (&from)[3], float (&to)[3])
    {
        float mean[3] = {}, cov[6] = {};
        for (u32 i = 0; i < count; ++i)
            for (u32 c = 0; c < 3; ++c)
                mean[c] += texels[i][c] / float(count);
        for (u32 i = 0; i < count; ++i)
        {
            const float r = texels[i][0] - mean[0], g = texels[i][1] - mean[1], b = texels[i][2] - mean[2];
            cov[0] += r * r;
            cov[1] += r * g;
            cov[2] += r * b;
            cov[3] += g * g;
            cov[4] += g * b;
            cov[5] += b * b;
        }
        //	Power iteration from the covariance row with the largest diagonal. When that row is perpendicular to the
        //	longest direction it settles on a shorter one, which costs that block some precision.
        float axis[3] = {cov[0], cov[1], cov[2]};
        if (cov[3] > cov[0] && cov[3] >= cov[5])
            axis[0] = cov[1], axis[1] = cov[3], axis[2] = cov[4];
        else if (cov[5] > cov[0])
            axis[0] = cov[2], axis[1] = cov[4], axis[2] = cov[5];
        for (u32 pass = 0; pass < 4; ++pass)
        {
            const float x = axis[0] * cov[0] + axis[1] * cov[1] + axis[2] * cov[2];
            const float y = axis[0] * cov[1] + axis[1] * cov[3] + axis[2] * cov[4];
            const float z = axis[0] * cov[2] + axis[1] * cov[4] + axis[2] * cov[5];
            const float top = _max(_abs(x), _max(_abs(y), _abs(z)));
            if (top < 1e-6f)
                break;
            axis[0] = x / top;
            axis[1] = y / top;
            axis[2] = z / top;
        }
        const float length_sq = axis[0] * axis[0] + axis[1] * axis[1] + axis[2] * axis[2];
        float low = 0.f, high = 0.f;
        if (length_sq > 0.f)
            for (u32 i = 0; i < count; ++i)
            {
                const float along = ((texels[i][0] - mean[0]) * axis[0] + (texels[i][1] - mean[1]) * axis[1] +
                                     (texels[i][2] - mean[2]) * axis[2]) /
                                    length_sq;
                low = _min(low, along);
                high = _max(high, along);
            }
        for (u32 c = 0; c < 3; ++c)
        {
            from[c] = mean[c] + axis[c] * low;
            to[c] = mean[c] + axis[c] * high;
        }
    }

    void encode_colour(const Texel (&texels)[16], bool punch_through, u8* block)
    {
        float solid[16][3];
        u32 at[16], count = 0;
        for (u32 i = 0; i < 16; ++i)
        {
            if (punch_through && texels[i].c[3] < k_one / 2)
                continue;
            for (u32 c = 0; c < 3; ++c)
                solid[count][c] = float(texels[i].c[c]) / 256.f;
            at[count++] = i;
        }
        if (!count)
        {
            //	Equal endpoints select the three-colour mode, whose index 3 is transparent.
            FillMemory(block, 4, 0);
            FillMemory(block + 4, 4, 0xFF);
            return;
        }
        //	Transparent texels need the three-colour mode: the ends and one colour between them.
        const bool three_colour = count < 16;
        const u32 span = three_colour ? 2 : 3;

        float from[3], to[3];
        ColourFit best, next;
        spread_ends(solid, count, from, to);
        fit_steps(solid, count, span, from, to, best);
        for (u32 pass = 0; pass < 2 && best.error > 0.f && refit_ends(solid, count, span, best, from, to); ++pass)
        {
            fit_steps(solid, count, span, from, to, next);
            if (next.error >= best.error)
                break;
            best = next;
        }

        //	The order of the endpoints is what tells the modes apart.
        const bool swap = three_colour ? best.ends[0] > best.ends[1] : best.ends[0] < best.ends[1];
        const bool one_colour = best.ends[0] == best.ends[1];
        u32 bits = three_colour ? 0xFFFFFFFFu : 0u;
        for (u32 i = 0; i < count; ++i)
        {
            const u32 step = one_colour ? 0 : swap ? span - best.steps[i]
                                                   : best.steps[i];
            const u32 index = 0 == step ? 0 : span == step ? 1
                                                           : step + 1;
            bits = (bits & ~(3u << (2 * at[i]))) | (index << (2 * at[i]));
        }
        write16(block, best.ends[swap ? 1 : 0]);
        write16(block + 2, best.ends[swap ? 0 : 1]);
        write16(block + 4, bits & 0xFFFF);
        write16(block + 6, bits >> 16);
    }

    void encode_alpha(const Texel (&texels)[16], u8* block)
    {
        u32 low = 255, high = 0, value[16];
        for (u32 i = 0; i < 16; ++i)
        {
            value[i] = (texels[i].c[3] + 128u) >> 8;
            low = _min(low, value[i]);
            high = _max(high, value[i]);
        }
        block[0] = u8(high);
        block[1] = u8(low);
        u64 bits = 0;
        if (high > low)
            for (u32 i = 0; i < 16; ++i)
            {
                const u32 step = ((high - value[i]) * 14 + (high - low)) / (2 * (high - low));
                bits |= u64(0 == step ? 0 : 7 == step ? 1
                                                      : step + 1)
                        << (3 * i);
            }
        for (u32 i = 0; i < 6; ++i)
            block[2 + i] = u8(bits >> (8 * i));
    }

    void store_level(ELayout layout, const Texel* image, u32 width, u32 height, u8* dst)
    {
        if (ELayout::Bytes == layout)
        {
            for (size_t i = 0; i < size_t(width) * height; ++i, dst += 4)
                for (u32 c = 0; c < 4; ++c)
                    dst[c] = u8((image[i].c[c] + 128u) >> 8);
            return;
        }
        Texel block[16];
        for (u32 y = 0; y < height; y += 4)
            for (u32 x = 0; x < width; x += 4)
            {
                //	A level smaller than a block repeats its last row and column.
                for (u32 i = 0; i < 16; ++i)
                    block[i] = image[size_t(_min(y + i / 4, height - 1)) * width + _min(x + i % 4, width - 1)];
                if (ELayout::BC3 == layout)
                {
                    encode_alpha(block, dst);
                    dst += 8;
                }
                encode_colour(block, ELayout::BC1 == layout, dst);
                dst += 8;
            }
    }
}

bool r5_cube_mips_supported(VkFormat format)
{
    ELayout layout;
    return layout_of(format, layout);
}

bool r5_cube_mip_tail(VkFormat format, const u8* level, u32 width, u32 height, u8* dst)
{
    ELayout layout;
    if (!layout_of(format, layout))
        return false;
    if (1 == width && 1 == height)
        return true;

    //	The first level goes straight from the file's rows to its average, so the working image is never larger
    //	than that. Each later level is averaged in place.
    const u32 pitch = (width + 3) & ~3u;
    u32 w = half(width), h = half(height);
    const size_t strip_texels = size_t(pitch) * 4;
    xr_vector<Texel> memory;
    memory.reserve(strip_texels + size_t(w) * h);
    if (!memory.data())
        return false;
    memory.resize(strip_texels + size_t(w) * h);
    Texel* const strip = memory.data();
    Texel* const image = strip + strip_texels;

    for (u32 row = 0; row < height; row += 4)
    {
        load_strip(layout, level, width, height, row, strip, pitch);
        for (u32 y = row / 2; y < _min(row / 2 + 2, h); ++y)
            average_rows(strip + size_t(y * 2 - row) * pitch, strip + size_t(_min(y * 2 + 1, height - 1) - row) * pitch,
                         width, image + size_t(y) * w);
    }
    for (;;)
    {
        store_level(layout, image, w, h, dst);
        if (1 == w && 1 == h)
            return true;
        dst += r5_mip_bytes(format, w, h);
        const u32 next_w = half(w), next_h = half(h);
        for (u32 y = 0; y < next_h; ++y)
            average_rows(image + size_t(y) * 2 * w, image + size_t(_min(y * 2 + 1, h - 1)) * w, w, image + size_t(y) * next_w);
        w = next_w;
        h = next_h;
    }
}
