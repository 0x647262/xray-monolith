// vkTextureDDS.cpp : VK_TextureRegistry's DDS parsing, PNG decode and payload preparation, and the load-time
// admission against the streaming target in front of Create. See vkTexture.h.

#include "stdafx.h"
#include "../xrRenderVK/vkDebugGate.h"
#include "vkTexture.h"
#include "vkFormatTraits.h"
#include "vkRenderTarget.h"
#include "vkLog.h"
#include "vkTexture_internal.h"
#include "vkCubeMips.h"

// Content-sniffed PNG payloads decode through Windows Imaging Component directly from the MO2-owned
// memory buffer; no extracted or converted files are written.
#include <wincodec.h>
#include <new>
#include <atomic>
#include <mutex>
#include <algorithm>
#include <cstring>
#pragma comment(lib, "windowscodecs.lib")

// ---------------------------------------------------------------------------
// DDS. Structures per the file-format spec; only the fields the loader reads.
// ---------------------------------------------------------------------------
#pragma pack(push, 1)
struct DDS_PIXELFORMAT
{
    u32 size, flags, fourCC, rgbBitCount;
    u32 rMask, gMask, bMask, aMask;
};

struct DDS_HEADER
{
    u32 size, flags, height, width, pitchOrLinearSize, depth, mipMapCount;
    u32 reserved1[11];
    DDS_PIXELFORMAT ddspf;
    u32 caps, caps2, caps3, caps4, reserved2;
};

struct DDS_HEADER_DXT10
{
    u32 dxgiFormat, resourceDimension, miscFlag, arraySize, miscFlags2;
};
#pragma pack(pop)

enum
{
    DDS_MAGIC = 0x20534444, // 'DDS '
    DDPF_FOURCC = 0x4,
    DDPF_RGB = 0x40,
    DDPF_ALPHAPIXELS = 0x1,
    DDPF_ALPHA = 0x2,
    DDPF_LUMINANCE = 0x20000,
    DDSCAPS2_CUBEMAP = 0x200,
    DDSCAPS2_CUBEMAP_ALLFACES = 0xFC00,
};

#define R5_FOURCC(a, b, c, d) (u32(a) | (u32(b) << 8) | (u32(c) << 16) | (u32(d) << 24))

// The DXGI codes the r3 texture set and its mods ship, plus the typeless and X8/A8/16-bit-packed
// families. Values are DXGI_FORMAT's (no D3D header needed). Typeless codes map to their UNORM
// sibling; the 32-bit and BC6H typeless families have none and stay unsupported. 85, 86 and 115 store
// as R8G8B8A8_UNORM and are expanded on the CPU (see CreateFromDDS).
static VkFormat r5_dxgi_to_vk(u32 dxgi)
{
    switch (dxgi)
    {
    case 28:
        return VK_FORMAT_R8G8B8A8_UNORM;
    case 29:
        return VK_FORMAT_R8G8B8A8_SRGB;
    case 87:
        return VK_FORMAT_B8G8R8A8_UNORM;
    case 91:
        return VK_FORMAT_B8G8R8A8_SRGB;
    case 10:
        return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 2:
        return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 61:
        return VK_FORMAT_R8_UNORM;
    case 49:
        return VK_FORMAT_R8G8_UNORM;
    case 56:
        return VK_FORMAT_R16_UNORM;
    case 71:
        return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
    case 72:
        return VK_FORMAT_BC1_RGBA_SRGB_BLOCK;
    case 74:
        return VK_FORMAT_BC2_UNORM_BLOCK;
    case 75:
        return VK_FORMAT_BC2_SRGB_BLOCK;
    case 77:
        return VK_FORMAT_BC3_UNORM_BLOCK;
    case 78:
        return VK_FORMAT_BC3_SRGB_BLOCK;
    case 80:
        return VK_FORMAT_BC4_UNORM_BLOCK;
    case 81:
        return VK_FORMAT_BC4_SNORM_BLOCK;
    case 83:
        return VK_FORMAT_BC5_UNORM_BLOCK;
    case 84:
        return VK_FORMAT_BC5_SNORM_BLOCK;
    case 95:
        return VK_FORMAT_BC6H_UFLOAT_BLOCK;
    case 96:
        return VK_FORMAT_BC6H_SFLOAT_BLOCK;
    case 98:
        return VK_FORMAT_BC7_UNORM_BLOCK;
    case 99:
        return VK_FORMAT_BC7_SRGB_BLOCK;
    case 9:
        return VK_FORMAT_R16G16B16A16_UNORM; // typeless
    case 11:
        return VK_FORMAT_R16G16B16A16_UNORM;
    case 13:
        return VK_FORMAT_R16G16B16A16_SNORM;
    case 23:
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32; // typeless
    case 24:
        return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 26:
        return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case 27:
        return VK_FORMAT_R8G8B8A8_UNORM; // typeless
    case 31:
        return VK_FORMAT_R8G8B8A8_SNORM;
    case 33:
        return VK_FORMAT_R16G16_UNORM; // typeless
    case 34:
        return VK_FORMAT_R16G16_SFLOAT;
    case 35:
        return VK_FORMAT_R16G16_UNORM;
    case 41:
        return VK_FORMAT_R32_SFLOAT;
    case 48:
        return VK_FORMAT_R8G8_UNORM; // typeless
    case 51:
        return VK_FORMAT_R8G8_SNORM;
    case 53:
        return VK_FORMAT_R16_UNORM; // typeless
    case 54:
        return VK_FORMAT_R16_SFLOAT;
    case 60:
        return VK_FORMAT_R8_UNORM; // typeless
    case 65:
        return VK_FORMAT_R8_UNORM; // A8: alpha via r5_dxgi_swizzle
    case 70:
        return VK_FORMAT_BC1_RGBA_UNORM_BLOCK; // typeless
    case 73:
        return VK_FORMAT_BC2_UNORM_BLOCK; // typeless
    case 76:
        return VK_FORMAT_BC3_UNORM_BLOCK; // typeless
    case 79:
        return VK_FORMAT_BC4_UNORM_BLOCK; // typeless
    case 82:
        return VK_FORMAT_BC5_UNORM_BLOCK; // typeless
    case 85:
        return VK_FORMAT_R8G8B8A8_UNORM; // B5G6R5: CPU-expanded
    case 86:
        return VK_FORMAT_R8G8B8A8_UNORM; // B5G5R5A1: CPU-expanded
    case 88:
        return VK_FORMAT_B8G8R8A8_UNORM; // B8G8R8X8: X via r5_dxgi_swizzle
    case 90:
        return VK_FORMAT_B8G8R8A8_UNORM; // typeless
    case 92:
        return VK_FORMAT_B8G8R8A8_UNORM; // typeless X8
    case 93:
        return VK_FORMAT_B8G8R8A8_SRGB; // B8G8R8X8_SRGB
    case 97:
        return VK_FORMAT_BC7_UNORM_BLOCK; // typeless
    case 115:
        return VK_FORMAT_R8G8B8A8_UNORM; // B4G4R4A4: CPU-expanded
    default:
        return VK_FORMAT_UNDEFINED;
    }
}

// View swizzle a DXGI code needs on top of its storage format. A8 is alpha
// only and samples as (0,0,0,a); the X8 family samples its unused channel as 1,
// as the legacy pf path does through r5_ddspf_swizzle.
static VkComponentMapping r5_dxgi_swizzle(u32 dxgi)
{
    VkComponentMapping m{VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
    switch (dxgi)
    {
    case 65:
        m.r = m.g = m.b = VK_COMPONENT_SWIZZLE_ZERO;
        m.a = VK_COMPONENT_SWIZZLE_R;
        break;
    case 88:
    case 92:
    case 93:
        m.a = VK_COMPONENT_SWIZZLE_ONE;
        break;
    }
    return m;
}

// Component remap for the alpha-carrying formats Vulkan has no direct match for; identity for
// everything else. The compatibility signatures are exact: broadening either would make an arbitrary
// malformed 16-bit DDS look loadable.
static bool r5_ddspf_is_r5g6b5(const DDS_PIXELFORMAT& pf)
{
    return (pf.flags & DDPF_RGB) && 16 == pf.rgbBitCount &&
           0xF800 == pf.rMask && 0x07E0 == pf.gMask && 0x001F == pf.bMask && 0 == pf.aMask;
}

static bool r5_ddspf_is_repeated_la8(const DDS_PIXELFORMAT& pf)
{
    return (pf.flags & DDPF_RGB) && (pf.flags & DDPF_ALPHAPIXELS) && 16 == pf.rgbBitCount &&
           0x00FF == pf.rMask && 0x00FF == pf.gMask && 0x00FF == pf.bMask && 0xFF00 == pf.aMask;
}

// R4 loads A1R5G5B5, X1R5G5B5, A4R4G4B4 and X4R4G4B4 as it loads R5G6B5; r5_ddspf_to_vk has no Vulkan
// format for any of the four, so they are expanded on the CPU to R8G8B8A8_UNORM (see
// r5_expand_legacy16). Its own classifier like r5_ddspf_is_r5g6b5, with exact masks so an arbitrary
// malformed 16-bit DDS is still rejected.
enum class R5Legacy16 : u8
{
    A1R5G5B5,
    X1R5G5B5,
    A4R4G4B4,
    X4R4G4B4
};

static bool r5_ddspf_legacy16_kind(const DDS_PIXELFORMAT& pf, R5Legacy16& kind)
{
    if (!(pf.flags & DDPF_RGB) || 16 != pf.rgbBitCount)
        return false;
    if (0x7C00 == pf.rMask && 0x03E0 == pf.gMask && 0x001F == pf.bMask)
    {
        if (0x8000 == pf.aMask)
        {
            kind = R5Legacy16::A1R5G5B5;
            return true;
        }
        if (0 == pf.aMask)
        {
            kind = R5Legacy16::X1R5G5B5;
            return true;
        }
        return false;
    }
    if (0x0F00 == pf.rMask && 0x00F0 == pf.gMask && 0x000F == pf.bMask)
    {
        if (0xF000 == pf.aMask)
        {
            kind = R5Legacy16::A4R4G4B4;
            return true;
        }
        if (0 == pf.aMask)
        {
            kind = R5Legacy16::X4R4G4B4;
            return true;
        }
    }
    return false;
}

static bool r5_png_signature(const void* data, size_t bytes)
{
    static const u8 signature[] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
    return data && bytes >= sizeof(signature) && 0 == memcmp(data, signature, sizeof(signature));
}

static bool r5_checked_mul_size(size_t a, size_t b, size_t& out)
{
    if (a && b > SIZE_MAX / a)
        return false;
    out = a * b;
    return true;
}

//	Set by a refused reservation, so PrepareFromDDS can tell a memory shortage from a file it cannot decode.
static thread_local bool s_reserve_refused = false;

// The engine builds with C++ exceptions off and its xr_vector allocator returns nullptr on exhaustion
// instead of throwing, so a try/catch around resize() can never fire and a failed allocation would be
// written through. reserve() allocates and, on an empty vector, copies nothing, so a null data()
// afterwards is the failure signal with nothing written. FALSE = the caller reports and fails; v is
// left empty.
static bool r5_try_reserve(xr_vector<u8>& v, size_t n)
{
    v.reserve(n);
    if (n && !v.data())
    {
        xr_vector<u8>().swap(v);
        s_reserve_refused = true;
        return false;
    }
    return true;
}

static bool r5_try_resize(xr_vector<u8>& v, size_t n)
{
    if (!r5_try_reserve(v, n))
        return false;
    v.resize(n);
    return true;
}

static bool r5_tight_rgba_bytes(u32 width, u32 height, size_t& stride, size_t& bytes)
{
    return width && height && r5_checked_mul_size(size_t(width), 4, stride) &&
           r5_checked_mul_size(stride, height, bytes);
}

// DirectXTex's B5G6R5 -> RGBA8 expansion is a packed little-endian RGBA value. Store its bytes
// explicitly below so the payload is identical on all host endiannesses.
static constexpr u32 r5_expand_r5g6b5(u16 value)
{
    return ((u32(value & 0xF800) >> 8) | (u32(value & 0xE000) >> 13)) |
           ((u32(value & 0x07E0) << 5) | (u32(value & 0x0600) >> 1)) |
           ((u32(value & 0x001F) << 19) | (u32(value & 0x001C) << 14)) | 0xFF000000;
}
static_assert(0xFF0000FF == r5_expand_r5g6b5(0xF800), "R5G6B5 red endpoint");
static_assert(0xFF00FF00 == r5_expand_r5g6b5(0x07E0), "R5G6B5 green endpoint");
static_assert(0xFFFF0000 == r5_expand_r5g6b5(0x001F), "R5G6B5 blue endpoint");
static_assert(0xFF7B7D7B == r5_expand_r5g6b5(0x7BEF), "R5G6B5 non-endpoint");

// Legacy 16-bit RGB(A) -> packed little-endian RGBA8 (R in the low byte, like
// r5_expand_r5g6b5). Channel widening replicates the top bits so full-scale
// stays full-scale: 5 -> 8 is (c << 3) | (c >> 2), 4 -> 8 is (c << 4) | c.
// 1-bit alpha is 0x00/0xFF; the X variants force alpha to 0xFF.
static constexpr u32 r5_widen5(u32 c5)
{
    return (c5 << 3) | (c5 >> 2);
}
static constexpr u32 r5_widen4(u32 c4)
{
    return (c4 << 4) | c4;
}
static constexpr u32 r5_pack_rgba8(u32 r, u32 g, u32 b, u32 a)
{
    return r | (g << 8) | (b << 16) | (a << 24);
}
static constexpr u32 r5_expand_legacy16(R5Legacy16 kind, u16 v)
{
    return (R5Legacy16::A1R5G5B5 == kind || R5Legacy16::X1R5G5B5 == kind) ? r5_pack_rgba8(r5_widen5((v >> 10) & 0x1F), r5_widen5((v >> 5) & 0x1F), r5_widen5(v & 0x1F),
                                                                                          (R5Legacy16::X1R5G5B5 == kind || (v & 0x8000)) ? 0xFFu : 0x00u)
                                                                          : r5_pack_rgba8(r5_widen4((v >> 8) & 0xF), r5_widen4((v >> 4) & 0xF), r5_widen4(v & 0xF),
                                                                                          R5Legacy16::X4R4G4B4 == kind ? 0xFFu : r5_widen4((v >> 12) & 0xF));
}
// Known pixel patterns for all four masks, checked at compile time.
static_assert(0xFF0000FF == r5_expand_legacy16(R5Legacy16::A1R5G5B5, 0xFC00), "A1R5G5B5 opaque red");
static_assert(0x0000FF00 == r5_expand_legacy16(R5Legacy16::A1R5G5B5, 0x03E0), "A1R5G5B5 transparent green");
static_assert(0xFFFF0000 == r5_expand_legacy16(R5Legacy16::X1R5G5B5, 0x001F), "X1R5G5B5 blue, alpha forced");
static_assert(0x007BFFF7 == r5_expand_legacy16(R5Legacy16::A1R5G5B5, 0x7BEF), "A1R5G5B5 non-endpoint, alpha 0");
static_assert(0xFF080808 == r5_expand_legacy16(R5Legacy16::X1R5G5B5, 0x0421), "X1R5G5B5 non-endpoint (c5=1)");
static_assert(0x00FFFFFF == r5_expand_legacy16(R5Legacy16::A4R4G4B4, 0x0FFF), "A4R4G4B4 transparent white");
static_assert(0x88112233 == r5_expand_legacy16(R5Legacy16::A4R4G4B4, 0x8321), "A4R4G4B4 non-endpoint");
static_assert(0xFF0000FF == r5_expand_legacy16(R5Legacy16::X4R4G4B4, 0x0F00), "X4R4G4B4 red, alpha forced");
static_assert(0xFF112233 == r5_expand_legacy16(R5Legacy16::X4R4G4B4, 0x0321), "X4R4G4B4 mid values, alpha forced");

struct R5DecodedTexture
{
    VK_TextureRegistry::Desc desc;
    const u8* payload = nullptr;
    size_t payload_size = 0;
    xr_vector<u8> owned_bytes;
    u32 original_mips = 0;
    u32 skipped_mips = 0;
};

static BOOL r5_decode_png(LPCSTR debug_name, const void* png, size_t png_size, R5DecodedTexture& out)
{
    out = R5DecodedTexture{};
    if (png_size > UINT_MAX)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: PNG unsupported conversion for '%s': input exceeds WIC memory-stream limit", debug_name);
        return false;
    }

    const HRESULT com_hr = CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    const bool uninitialize_com = com_hr == S_OK || com_hr == S_FALSE;
    if (FAILED(com_hr) && RPC_E_CHANGED_MODE != com_hr)
    {
        if (E_OUTOFMEMORY == com_hr)
            s_reserve_refused = true;
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: PNG %s for '%s': CoInitializeEx %08X",
                    E_OUTOFMEMORY == com_hr ? "memory/allocation failure" : "parser/decode failure", debug_name, u32(com_hr));
        return false;
    }

    IWICImagingFactory* factory = nullptr;
    IWICStream* stream = nullptr;
    IWICBitmapDecoder* decoder = nullptr;
    IWICBitmapFrameDecode* frame = nullptr;
    IWICFormatConverter* converter = nullptr;
    auto release = [&]()
    {
        if (converter)
            converter->Release();
        if (frame)
            frame->Release();
        if (decoder)
            decoder->Release();
        if (stream)
            stream->Release();
        if (factory)
            factory->Release();
        if (uninitialize_com)
            CoUninitialize();
    };
    auto fail = [&](LPCSTR reason, HRESULT hr) -> bool
    {
        if (E_OUTOFMEMORY == hr)
            s_reserve_refused = true;
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: PNG %s for '%s': %s (%08X)",
                    E_OUTOFMEMORY == hr ? "memory/allocation failure" : "parser/decode failure", debug_name, reason, u32(hr));
        release();
        return false;
    };

    HRESULT hr = CoCreateInstance(CLSID_WICImagingFactory, nullptr, CLSCTX_INPROC_SERVER,
                                  __uuidof(IWICImagingFactory), reinterpret_cast<void**>(&factory));
    if (FAILED(hr))
        return fail("WIC factory", hr);
    hr = factory->CreateStream(&stream);
    if (FAILED(hr))
        return fail("WIC stream", hr);
    hr = stream->InitializeFromMemory(const_cast<BYTE*>(static_cast<const BYTE*>(png)), UINT(png_size));
    if (FAILED(hr))
        return fail("WIC stream memory initialization", hr);
    hr = factory->CreateDecoderFromStream(stream, nullptr, WICDecodeMetadataCacheOnDemand, &decoder);
    if (FAILED(hr))
        return fail("WIC decoder", hr);
    hr = decoder->GetFrame(0, &frame);
    if (FAILED(hr))
        return fail("WIC frame", hr);
    hr = factory->CreateFormatConverter(&converter);
    if (FAILED(hr))
        return fail("WIC format converter", hr);

    GUID source_format{};
    hr = frame->GetPixelFormat(&source_format);
    if (FAILED(hr))
        return fail("WIC source format", hr);
    BOOL can_convert = FALSE;
    hr = converter->CanConvert(source_format, GUID_WICPixelFormat32bppRGBA, &can_convert);
    if (FAILED(hr))
        return fail("WIC format capability", hr);
    if (!can_convert)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: PNG unsupported conversion for '%s': source cannot become RGBA8", debug_name);
        release();
        return false;
    }
    hr = converter->Initialize(frame, GUID_WICPixelFormat32bppRGBA, WICBitmapDitherTypeNone, nullptr, 0.0, WICBitmapPaletteTypeCustom);
    if (FAILED(hr))
        return fail("WIC RGBA8 conversion", hr);

    UINT width = 0, height = 0;
    hr = converter->GetSize(&width, &height);
    if (FAILED(hr))
        return fail("WIC dimensions", hr);
    size_t stride = 0, pixel_bytes = 0;
    if (!r5_tight_rgba_bytes(width, height, stride, pixel_bytes) || stride > UINT_MAX || pixel_bytes > UINT_MAX)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: PNG unsupported conversion for '%s': %ux%u RGBA8 exceeds tight staging bounds", debug_name, width, height);
        release();
        return false;
    }

    xr_vector<u8> pixels;
    if (!r5_try_resize(pixels, pixel_bytes))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: PNG memory/allocation failure for '%s': %u B decode buffer", debug_name, u32(pixel_bytes));
        release();
        return false;
    }
    hr = converter->CopyPixels(nullptr, UINT(stride), UINT(pixel_bytes), pixels.data());
    if (FAILED(hr))
        return fail("WIC pixel decode", hr);

    VK_TextureRegistry::Desc desc;
    desc.width = width;
    desc.height = height;
    desc.mips = 1; // R4 copies D3DX's PNG IMG.MipLevels; PNG supplies one level.
    // R4 parity: D3DX11CreateTextureFromMemory is called without D3DX11_FILTER_SRGB_IN, so R4 loads PNGs
    // as R8G8B8A8_UNORM. Keep UNORM: no inferred sRGB/gamma transform.
    desc.format = VK_FORMAT_R8G8B8A8_UNORM;
    out.desc = desc;
    out.owned_bytes.swap(pixels);
    out.payload = out.owned_bytes.data();
    out.payload_size = out.owned_bytes.size();
    out.original_mips = 1;
    release();
    return TRUE;
}

static VkComponentMapping r5_ddspf_swizzle(const DDS_PIXELFORMAT& pf)
{
    VkComponentMapping m{VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                         VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};

    //	A8: alpha only. Vulkan core has no A8 (VK_FORMAT_A8_UNORM_KHR needs maintenance5), so the bytes go
    //	in as R8 and the view presents them as (0,0,0,R). R4's D3DX11 loader maps a legacy 8-bit
    //	DDPF_ALPHA file to DXGI_FORMAT_A8_UNORM, which samples exactly that, as does the DX10-header A8
    //	path (r5_dxgi_swizzle).
    if ((pf.flags & DDPF_ALPHA) && !(pf.flags & DDPF_RGB) && 8 == pf.rgbBitCount)
    {
        m.r = m.g = m.b = VK_COMPONENT_SWIZZLE_ZERO;
        m.a = VK_COMPONENT_SWIZZLE_R;
        return m;
    }

    //	A8L8: luminance in R, alpha in G once stored as R8G8.
    if ((pf.flags & DDPF_LUMINANCE) && (pf.flags & DDPF_ALPHAPIXELS) && 16 == pf.rgbBitCount)
    {
        m.r = m.g = m.b = VK_COMPONENT_SWIZZLE_R;
        m.a = VK_COMPONENT_SWIZZLE_G;
        return m;
    }

    //	Some legacy sun masks spell A8L8 as repeated RGB masks rather than DDPF_LUMINANCE. Their bytes
    //	are still (L,A) in R8G8; only this narrow signature gets the D3D luminance-alpha view swizzle.
    if (r5_ddspf_is_repeated_la8(pf))
    {
        m.r = m.g = m.b = VK_COMPONENT_SWIZZLE_R;
        m.a = VK_COMPONENT_SWIZZLE_G;
        return m;
    }

    //	L8 alone: replicate luminance across rgb, opaque alpha. D3D9 sampled
    //	L8 as (L,L,L,1); a bare R8 would read (L,0,0,1).
    if ((pf.flags & DDPF_LUMINANCE) && !(pf.flags & DDPF_ALPHAPIXELS) && 8 == pf.rgbBitCount)
    {
        m.r = m.g = m.b = VK_COMPONENT_SWIZZLE_R;
        m.a = VK_COMPONENT_SWIZZLE_ONE;
        return m;
    }

    //	D3D samples the unused X channel of X8R8G8B8/X8B8G8R8 as 1; the payload byte must not leak
    //	through the BGRA/RGBA Vulkan storage view.
    if ((pf.flags & DDPF_RGB) && !(pf.flags & DDPF_ALPHAPIXELS) && 32 == pf.rgbBitCount)
    {
        m.a = VK_COMPONENT_SWIZZLE_ONE;
        return m;
    }
    return m;
}

static VkFormat r5_ddspf_to_vk(const DDS_PIXELFORMAT& pf)
{
    if (pf.flags & DDPF_FOURCC)
    {
        switch (pf.fourCC)
        {
        case R5_FOURCC('D', 'X', 'T', '1'):
            return VK_FORMAT_BC1_RGBA_UNORM_BLOCK;
        case R5_FOURCC('D', 'X', 'T', '2'):
        case R5_FOURCC('D', 'X', 'T', '3'):
            return VK_FORMAT_BC2_UNORM_BLOCK;
        case R5_FOURCC('D', 'X', 'T', '4'):
        case R5_FOURCC('D', 'X', 'T', '5'):
            return VK_FORMAT_BC3_UNORM_BLOCK;
        case R5_FOURCC('A', 'T', 'I', '1'):
        case R5_FOURCC('B', 'C', '4', 'U'):
            return VK_FORMAT_BC4_UNORM_BLOCK;
        case R5_FOURCC('A', 'T', 'I', '2'):
        case R5_FOURCC('B', 'C', '5', 'U'):
            return VK_FORMAT_BC5_UNORM_BLOCK;
        case R5_FOURCC('B', 'C', '4', 'S'):
            return VK_FORMAT_BC4_SNORM_BLOCK;
        case R5_FOURCC('B', 'C', '5', 'S'):
            return VK_FORMAT_BC5_SNORM_BLOCK;
        case 36:
            return VK_FORMAT_R16G16B16A16_UNORM; // D3DFMT_A16B16G16R16
        case 110:
            return VK_FORMAT_R16G16B16A16_SNORM; // D3DFMT_Q16W16V16U16
        case 111:
            return VK_FORMAT_R16_SFLOAT; // D3DFMT_R16F
        case 112:
            return VK_FORMAT_R16G16_SFLOAT; // D3DFMT_G16R16F
        case 113:
            return VK_FORMAT_R16G16B16A16_SFLOAT; // D3DFMT_A16B16G16R16F
        case 114:
            return VK_FORMAT_R32_SFLOAT; // D3DFMT_R32F
        case 115:
            return VK_FORMAT_R32G32_SFLOAT; // D3DFMT_G32R32F
        case 116:
            return VK_FORMAT_R32G32B32A32_SFLOAT; // D3DFMT_A32B32G32R32F
        default:
            return VK_FORMAT_UNDEFINED;
        }
    }
    if (pf.flags & DDPF_RGB)
    {
        if (32 == pf.rgbBitCount)
        {
            // A8R8G8B8 / X8R8G8B8 both store BGRA bytes; the view swizzle above forces X8's unused
            // channel to D3D's sampled value of 1.
            if (0x00FF0000 == pf.rMask && 0x0000FF00 == pf.gMask && 0x000000FF == pf.bMask)
                return VK_FORMAT_B8G8R8A8_UNORM;
            if (0x000000FF == pf.rMask && 0x0000FF00 == pf.gMask && 0x00FF0000 == pf.bMask)
                return VK_FORMAT_R8G8B8A8_UNORM;
        }
    }
    //	Alpha-only and luminance-alpha go in as R8 / R8G8; the view swizzle (r5_ddspf_swizzle) makes
    //	them read the way D3D presented them.
    if ((pf.flags & DDPF_ALPHA) && !(pf.flags & DDPF_RGB) && 8 == pf.rgbBitCount)
        return VK_FORMAT_R8_UNORM;
    if ((pf.flags & DDPF_LUMINANCE) && (pf.flags & DDPF_ALPHAPIXELS) && 16 == pf.rgbBitCount)
        return VK_FORMAT_R8G8_UNORM;
    // Malformed legacy sun masks encode the same two bytes as A8L8 but declare three identical RGB
    // masks; keep the narrow layout byte-for-byte.
    if (r5_ddspf_is_repeated_la8(pf))
        return VK_FORMAT_R8G8_UNORM;
    if ((pf.flags & DDPF_LUMINANCE) && 8 == pf.rgbBitCount)
        return VK_FORMAT_R8_UNORM;
    //	16-bit RGB(A) not handled above: the loader logs the masks so an unknown one names itself instead
    //	of becoming an invisible texture.
    return VK_FORMAT_UNDEFINED;
}

// ---------------------------------------------------------------------------
// Bounded pre-create admission for R5's soft device-local streaming target
// (VK_HW::DeviceLocalStreamingBudget). The contract is on CreateFromDDS in vkTexture.h; this is its
// supporting state, file-local like the registry's allocation-tracking statics in vkTexture.cpp.
// ---------------------------------------------------------------------------
static xrCriticalSection s_target_admission_guard;
// Bytes reserved by in-flight normal loads that passed admission but have not finished (or failed)
// their Create() attempt. Folded into every later snapshot's remaining-headroom computation so two
// workers admitted back-to-back never spend the same headroom twice. Touched only under
// s_target_admission_guard; released by VK_TargetReservation's destructor on every CreateFromDDS
// return path.
static u64 s_target_reserved_bytes = 0;
static u64 s_target_peak_reserved_bytes = 0; // session high-water mark, same guard

// Load-time admission telemetry: bounded, DedicatedOnly (printed only under -dxdebug/-vkdebug, so a
// shipping run writes no heartbeat to the main log). One aggregate line at most every 5s; every
// admission decision already holds the guard, so no second counter synchronization path is needed.
static u32 s_admit_device_total = 0;
static u32 s_admit_forced_total = 0;  // admitted although the shrunk candidate still exceeded target headroom
static u32 s_admit_skip_hist[3] = {}; // extra mips admission itself added beyond the caller's own skip_mips request: [0]=+0 [1]=+1 [2]=+2
static u32 s_admit_overrun_total = 0; // snapshots where usage+reservations already met/exceeded the target before this candidate
static u32 s_admit_last_report_ms = 0;
// Admission may shed at most this many mips beyond the caller's request; a candidate that still does
// not fit is admitted anyway and the residency controller's over-target demotion brings usage back, so
// a load is never refused for target pressure; only VMA's raw-budget guard refuses.
static const u32 k_admit_max_extra_skip = 2;

// RAII: a granted reservation is released exactly once, under s_target_admission_guard, on every
// CreateFromDDS return path, so an image's charge against the shared target never outlives its one
// Create() attempt (device-local, internal host demotion or failure).
class VK_TargetReservation
{
public:
    VK_TargetReservation() = default;
    explicit VK_TargetReservation(u64 bytes) : m_bytes(bytes)
    {
    }
    VK_TargetReservation(const VK_TargetReservation&) = delete;
    VK_TargetReservation& operator=(const VK_TargetReservation&) = delete;
    // The user-declared destructor suppresses the implicit move members, so both are explicit: the
    // admission block default-constructs an empty holder and reassigns it once the candidate is chosen
    // without ever double-releasing the bytes a copy would.
    VK_TargetReservation(VK_TargetReservation&& other) noexcept : m_bytes(other.m_bytes)
    {
        other.m_bytes = 0;
    }
    VK_TargetReservation& operator=(VK_TargetReservation&& other) noexcept
    {
        if (this != &other)
        {
            Release();
            m_bytes = other.m_bytes;
            other.m_bytes = 0;
        }
        return *this;
    }
    ~VK_TargetReservation()
    {
        Release();
    }
    void Release()
    {
        if (0 == m_bytes)
            return;
        xrCriticalSectionGuard guard(s_target_admission_guard);
        s_target_reserved_bytes -= m_bytes;
        m_bytes = 0;
    }

private:
    u64 m_bytes = 0;
};

// Flushes the counters above to one throttled line. Admission decisions update their counters while
// holding s_target_admission_guard; this only snapshots and resets them after that short section.
static void r5_flush_admission_telemetry()
{
    xrCriticalSectionGuard admission_guard(s_target_admission_guard);
    if (!RenderDebug::Throttled(s_admit_last_report_ms, 5000))
        return;
    const u32 device_n = s_admit_device_total, forced_n = s_admit_forced_total;
    const u32 overrun = s_admit_overrun_total;
    const u32 skip0 = s_admit_skip_hist[0], skip1 = s_admit_skip_hist[1], skip2 = s_admit_skip_hist[2];
    const u64 peak = s_target_peak_reserved_bytes;
    s_admit_device_total = 0;
    s_admit_forced_total = 0;
    s_admit_overrun_total = 0;
    s_admit_skip_hist[0] = 0;
    s_admit_skip_hist[1] = 0;
    s_admit_skip_hist[2] = 0;
    if (!device_n)
        return;
    RendererLog(ELogCategory::Memory, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                "VK textures: admission device=%u forced=%u overrun=%u skip=[%u,%u,%u] peak=%llu MB",
                device_n, forced_n, overrun, skip0, skip1, skip2, (unsigned long long)(peak >> 20));
}

// The mip count the loader creates: the header's, capped at the full chain its extents allow. Levels past
// that are left unread.
static u32 r5_dds_mip_count(const DDS_HEADER& h)
{
    const u32 declared = h.mipMapCount ? h.mipMapCount : 1;
    u32 extent = _max(h.width, h.height);
    if ((h.flags & 0x00800000u /*DDSD_DEPTH*/) && h.depth > 1)
        extent = _max(extent, h.depth);
    u32 full = 1;
    for (; extent > 1; extent >>= 1)
        ++full;
    return _min(declared, full);
}

// How the file's texels become the stored ones: copied as they are, or expanded on the CPU to R8G8B8A8.
enum class EExpand
{
    None,
    RGB24,
    R5G6B5,
    Legacy16
};

// Format, swizzle, layers and cube flag from the DX10 header at the start of `payload`, which it consumes.
static BOOL r5_dds_dx10_format(LPCSTR debug_name, VK_TextureRegistry::Desc& desc, EExpand& expansion,
                               R5Legacy16& legacy16, const u8*& payload, size_t& payload_size)
{
    if (payload_size < sizeof(DDS_HEADER_DXT10))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: DDS parser failure for '%s': truncated DX10 header", debug_name);
        return FALSE;
    }
    const DDS_HEADER_DXT10* h10 = (const DDS_HEADER_DXT10*)payload;
    payload += sizeof(DDS_HEADER_DXT10);
    payload_size -= sizeof(DDS_HEADER_DXT10);
    desc.format = r5_dxgi_to_vk(h10->dxgiFormat);
    desc.swizzle = r5_dxgi_swizzle(h10->dxgiFormat);
    //	The 16-bit packed layouts are expanded on the CPU unconditionally: no optional VkFormat is
    //	relied on. Their bit order matches the legacy pf masks (B5G5R5A1 is A1R5G5B5, B4G4R4A4 is
    //	A4R4G4B4), so the existing expanders read them directly.
    switch (h10->dxgiFormat)
    {
    case 85:
        expansion = EExpand::R5G6B5;
        break;
    case 86:
        expansion = EExpand::Legacy16;
        legacy16 = R5Legacy16::A1R5G5B5;
        break;
    case 115:
        expansion = EExpand::Legacy16;
        legacy16 = R5Legacy16::A4R4G4B4;
        break;
    default:
        break;
    }
    desc.layers = h10->arraySize ? h10->arraySize : 1;
    if ((h10->miscFlag & 0x4 /*RESOURCE_MISC_TEXTURECUBE*/) && desc.layers > 0xFFFFFFFFu / 6u)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: DDS cube array '%s' declares %u cubes, more than fit in a 32-bit layer count", debug_name, desc.layers);
        return FALSE;
    }
    if (h10->miscFlag & 0x4 /*RESOURCE_MISC_TEXTURECUBE*/)
    {
        desc.cube = TRUE;
        desc.layers *= 6;
    }
    if (VK_FORMAT_UNDEFINED == desc.format)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: DDS unsupported conversion for '%s': DXGI format %u", debug_name, h10->dxgiFormat);
        return FALSE;
    }
    return TRUE;
}

// Format, swizzle, layers and cube flag from the legacy pixel format and caps.
static BOOL r5_dds_legacy_format(LPCSTR debug_name, const DDS_HEADER* h, VK_TextureRegistry::Desc& desc,
                                 EExpand& expansion, R5Legacy16& legacy16)
{
    const bool r5g6b5 = r5_ddspf_is_r5g6b5(h->ddspf);
    desc.format = r5_ddspf_to_vk(h->ddspf);
    desc.swizzle = r5_ddspf_swizzle(h->ddspf);
    // R8G8B8 has no sampled desktop Vulkan format, so it is losslessly byte-expanded. R5G6B5 stays
    // native if the device accepts sampled+transfer images; only an unsupported native format expands.
    if (r5g6b5)
    {
        if (HWVK.has_r5g6b5_sampled)
            desc.format = VK_FORMAT_R5G6B5_UNORM_PACK16;
        else
        {
            desc.format = VK_FORMAT_R8G8B8A8_UNORM;
            expansion = EExpand::R5G6B5;
        }
    }
    else if (VK_FORMAT_UNDEFINED == desc.format &&
             (h->ddspf.flags & DDPF_RGB) && 24 == h->ddspf.rgbBitCount &&
             0x00FF0000 == h->ddspf.rMask && 0x0000FF00 == h->ddspf.gMask && 0x000000FF == h->ddspf.bMask)
    {
        desc.format = VK_FORMAT_B8G8R8A8_UNORM;
        expansion = EExpand::RGB24;
    }
    else if (VK_FORMAT_UNDEFINED == desc.format && r5_ddspf_legacy16_kind(h->ddspf, legacy16))
    {
        desc.format = VK_FORMAT_R8G8B8A8_UNORM;
        expansion = EExpand::Legacy16;
    }
    if (h->caps2 & DDSCAPS2_CUBEMAP)
    {
        if ((h->caps2 & DDSCAPS2_CUBEMAP_ALLFACES) != DDSCAPS2_CUBEMAP_ALLFACES)
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: DDS parser failure for '%s': partial cubemap", debug_name);
            return FALSE;
        }
        desc.cube = TRUE;
        desc.layers = 6;
    }
    if (VK_FORMAT_UNDEFINED == desc.format)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: DDS unsupported conversion for '%s': fourCC %08X / masks %08X %08X %08X %08X", debug_name,
                    h->ddspf.fourCC, h->ddspf.rMask, h->ddspf.gMask, h->ddspf.bMask, h->ddspf.aMask);
        return FALSE;
    }
    return TRUE;
}

// texture_lod / explicit residency skip: consume source bytes before any
// conversion, retain at least one mip, and refuse a truncated skipped level.
static BOOL r5_dds_skip_mips(LPCSTR debug_name, VK_TextureRegistry::Desc& desc, EExpand expansion, u32 skip_mips,
                             const u8*& payload, size_t& payload_size)
{
    auto source_mip_bytes = [&](u32 width, u32 height, u32 depth, size_t& bytes) -> bool
    {
        const size_t source_texel_bytes = expansion == EExpand::None ? vk_format_texel_bytes(desc.format) : expansion == EExpand::RGB24 ? 3
                                                                                                                                        : 2;
        if (source_texel_bytes)
        {
            size_t area = 0, volume = 0;
            return r5_checked_mul_size(width, height, area) &&
                   r5_checked_mul_size(area, depth, volume) && r5_checked_mul_size(volume, source_texel_bytes, bytes);
        }
        const size_t per_slice = r5_mip_bytes(desc.format, width, height);
        return r5_checked_mul_size(per_slice, depth, bytes);
    };

    if (skip_mips && desc.mips > 1 && 1 == desc.layers && !desc.cube && 1 == desc.depth)
    {
        u32 skip = skip_mips < desc.mips ? skip_mips : desc.mips - 1;
        while (skip--)
        {
            size_t top = 0;
            if (!source_mip_bytes(desc.width, desc.height, 1, top) || top > payload_size)
            {
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                            "VK textures: DDS parser failure for '%s': truncated/overflowed mip skip", debug_name);
                return FALSE;
            }
            payload += top;
            payload_size -= top;
            desc.width = desc.width > 1 ? desc.width >> 1 : 1;
            desc.height = desc.height > 1 ? desc.height >> 1 : 1;
            --desc.mips;
        }
    }
    return TRUE;
}

// Expands every level of every layer of an RGB24 or 16-bit payload into R8G8B8A8 texels in `expanded`.
static BOOL r5_dds_expand(LPCSTR debug_name, const VK_TextureRegistry::Desc& desc, EExpand expansion,
                          R5Legacy16 legacy16, const u8* payload, size_t payload_size, xr_vector<u8>& expanded)
{
    size_t converted_target_bytes = 0;
    const size_t source_texel_bytes = expansion == EExpand::RGB24 ? 3 : 2;
    size_t converted_source_bytes = 0;
    for (u32 layer = 0; layer < desc.layers; ++layer)
    {
        u32 width = desc.width, height = desc.height, depth = desc.depth;
        for (u32 mip = 0; mip < desc.mips; ++mip)
        {
            size_t area = 0, volume = 0, source_level = 0, target_level = 0;
            if (!r5_checked_mul_size(width, height, area) || !r5_checked_mul_size(area, depth, volume) ||
                !r5_checked_mul_size(volume, source_texel_bytes, source_level) ||
                !r5_checked_mul_size(volume, 4, target_level) ||
                converted_source_bytes > SIZE_MAX - source_level || converted_target_bytes > SIZE_MAX - target_level)
            {
                RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                            "VK textures: DDS unsupported conversion for '%s': mip byte arithmetic overflow", debug_name);
                return FALSE;
            }
            converted_source_bytes += source_level;
            converted_target_bytes += target_level;
            width = width > 1 ? width >> 1 : 1;
            height = height > 1 ? height >> 1 : 1;
            depth = depth > 1 ? depth >> 1 : 1;
        }
    }
    if (converted_source_bytes > payload_size)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: DDS parser failure for '%s': %u B payload, %u B required", debug_name,
                    u32(payload_size), u32(converted_source_bytes));
        return FALSE;
    }
    if (converted_target_bytes > UINT_MAX)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: DDS unsupported conversion for '%s': target exceeds 32-bit texture accounting", debug_name);
        return FALSE;
    }
    if (!r5_try_resize(expanded, converted_target_bytes))
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: DDS memory/allocation failure for '%s': %u B conversion buffer", debug_name, u32(converted_target_bytes));
        return FALSE;
    }

    const u8* source = payload;
    u8* target = expanded.data();
    if (expansion == EExpand::RGB24)
    {
        for (size_t texel = 0; texel < converted_source_bytes / 3; ++texel, source += 3, target += 4)
        {
            target[0] = source[0];
            target[1] = source[1];
            target[2] = source[2];
            target[3] = 0xFF;
        }
    }
    else
    {
        for (size_t texel = 0; texel < converted_source_bytes / 2; ++texel, source += 2, target += 4)
        {
            const u16 value = u16(source[0]) | (u16(source[1]) << 8);
            const u32 rgba = expansion == EExpand::Legacy16 ? r5_expand_legacy16(legacy16, value) : r5_expand_r5g6b5(value);
            target[0] = u8(rgba);
            target[1] = u8(rgba >> 8);
            target[2] = u8(rgba >> 16);
            target[3] = u8(rgba >> 24);
        }
    }
    return TRUE;
}

// True the first time a texture is named. An evicted texture is decoded again, on any loader thread.
static bool r5_first_report_of(LPCSTR texture)
{
    static std::mutex guard;
    static xr_set<shared_str> reported;
    std::lock_guard<std::mutex> lock(guard);
    return reported.insert(shared_str(texture)).second;
}

// Gives a cube map the levels its file leaves out, as D3DX does on R4 (vkCubeMips.h). Only cubes: R4 asks D3DX for
// exactly the file's levels of a 2D texture. `payload` and `desc` move on to the completed chain in `owned`; the
// file's own levels stay when the format has no encoder here or memory runs out.
static void r5_dds_complete_cube(LPCSTR debug_name, VK_TextureRegistry::Desc& desc, const u8*& payload,
                                 size_t& payload_size, xr_vector<u8>& owned)
{
    u32 full = 1;
    for (u32 extent = _max(desc.width, desc.height); extent > 1; extent >>= 1)
        ++full;
    if (desc.mips >= full)
        return;
    const u64 stored_bytes = r5_estimated_image_bytes(desc.format, desc.width, desc.height, 1, 1, 1, desc.mips);
    const u64 full_bytes = r5_estimated_image_bytes(desc.format, desc.width, desc.height, 1, 1, 1, full);
    // A short payload is the caller's error to report.
    if (full_bytes > UINT_MAX / desc.layers || stored_bytes * desc.layers > payload_size)
        return;

    xr_vector<u8> chain;
    std::atomic<bool> built{r5_cube_mips_supported(desc.format) && r5_try_resize(chain, size_t(full_bytes) * desc.layers)};
    if (built)
    {
        const u32 last_width = _max(desc.width >> (desc.mips - 1), 1u), last_height = _max(desc.height >> (desc.mips - 1), 1u);
        const size_t last_level = size_t(stored_bytes) - r5_mip_bytes(desc.format, last_width, last_height);
        xr_parallel_for(0u, desc.layers, [&](u32 layer)
                        {
                            const u8* source = payload + size_t(stored_bytes) * layer;
                            u8* target = chain.data() + size_t(full_bytes) * layer;
                            CopyMemory(target, source, size_t(stored_bytes));
                            if (!r5_cube_mip_tail(desc.format, source + last_level, last_width, last_height, target + size_t(stored_bytes)))
                                built = false;
                        });
    }
    if (!built)
    {
        if (r5_first_report_of(debug_name))
            RendererLog(ELogCategory::Resource, ELogSeverity::Warning, ERendererLogVisibility::MainAndDedicated,
                        "VK textures: cube '%s' keeps the %u of %u levels in its file (fmt %u)", debug_name, desc.mips, full,
                        u32(desc.format));
        return;
    }
    owned.swap(chain);
    payload = owned.data();
    payload_size = owned.size();
    desc.mips = full;
}

static BOOL r5_decode_dds(LPCSTR debug_name, const void* dds, size_t dds_size, u32 skip_mips, R5DecodedTexture& out)
{
    out = R5DecodedTexture{};
    if (!dds || dds_size < 4 + sizeof(DDS_HEADER) || *(const u32*)dds != DDS_MAGIC)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: DDS parser failure for '%s': bad magic or truncated header", debug_name);
        return FALSE;
    }

    const DDS_HEADER* h = (const DDS_HEADER*)((const u8*)dds + 4);
    const u8* payload = (const u8*)dds + 4 + sizeof(DDS_HEADER);
    size_t payload_size = dds_size - 4 - sizeof(DDS_HEADER);

    VK_TextureRegistry::Desc desc;
    desc.width = h->width;
    desc.height = h->height;
    const u32 declared_mips = h->mipMapCount ? h->mipMapCount : 1;
    // A u32 dimension cannot express more than 32 halving levels.
    if (!desc.width || !desc.height || declared_mips > 32)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: DDS parser failure for '%s': invalid %ux%u, %u mips", debug_name,
                    desc.width, desc.height, declared_mips);
        return FALSE;
    }
    desc.mips = r5_dds_mip_count(*h);
    // Captured before either skip mechanism below mutates desc.mips: the file's top level that
    // out_effective_skip (vkTexture.h) measures every skip from.
    const u32 top_level_mips = desc.mips;

    EExpand expansion = EExpand::None;
    R5Legacy16 legacy16 = R5Legacy16::A1R5G5B5; // meaningful only when expansion == Legacy16

    if ((h->ddspf.flags & DDPF_FOURCC) && R5_FOURCC('D', 'X', '1', '0') == h->ddspf.fourCC)
    {
        if (!r5_dds_dx10_format(debug_name, desc, expansion, legacy16, payload, payload_size))
            return FALSE;
    }
    else if (!r5_dds_legacy_format(debug_name, h, desc, expansion, legacy16))
        return FALSE;

    if ((h->flags & 0x00800000u /*DDSD_DEPTH*/) && h->depth > 1)
    {
        if (desc.cube || desc.layers > 1)
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated, "VK textures: DDS unsupported conversion for '%s': volume plus layers", debug_name);
            return FALSE;
        }
        desc.depth = h->depth;
        RendererLog(ELogCategory::Resource, ELogSeverity::Info, ERendererLogVisibility::DedicatedOnly,
                    "VK textures: volume '%s' %ux%ux%u, %u mips, fmt %u", debug_name,
                    desc.width, desc.height, desc.depth, desc.mips, u32(desc.format));
    }

    //	Layers are stored one after another, so a chain longer than the extents allow would shift every
    //	following layer.
    if (desc.layers > 1 && desc.mips != declared_mips)
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: DDS parser failure for '%s': %u layers of %ux%u declare %u mips, the full chain has %u",
                    debug_name, desc.layers, desc.width, desc.height, declared_mips, desc.mips);
        return FALSE;
    }

    if (!r5_dds_skip_mips(debug_name, desc, expansion, skip_mips, payload, payload_size))
        return FALSE;

    xr_vector<u8> expanded;
    if (expansion != EExpand::None)
    {
        if (!r5_dds_expand(debug_name, desc, expansion, legacy16, payload, payload_size, expanded))
            return FALSE;
        payload = expanded.data();
        payload_size = expanded.size();
    }

    const u32 stored_mips = desc.mips;
    if (desc.cube)
        r5_dds_complete_cube(debug_name, desc, payload, payload_size, expanded);

    const u64 image_bytes = r5_estimated_image_bytes(desc.format, desc.width, desc.height,
                                                     desc.depth, desc.layers, 1, desc.mips);
    if (image_bytes > SIZE_MAX)
        return FALSE;
    out.desc = desc;
    out.original_mips = top_level_mips;
    out.skipped_mips = top_level_mips - stored_mips;
    if (!expanded.empty())
    {
        out.owned_bytes.swap(expanded);
        out.payload = out.owned_bytes.data();
        out.payload_size = out.owned_bytes.size();
    }
    else
    {
        if (image_bytes > payload_size)
        {
            RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                        "VK textures: DDS parser failure for '%s': %u B payload, %u B required", debug_name,
                        u32(payload_size), u32(image_bytes));
            return FALSE;
        }
        out.payload = payload;
        out.payload_size = size_t(image_bytes);
    }
    return TRUE;
}
BOOL VK_TextureRegistry::PrepareFromDDS(LPCSTR debug_name, const void* dds, size_t dds_size,
                                        u32 skip_mips, VK_TexturePayload& out, bool* out_short_of_memory)
{
    out = VK_TexturePayload{};
    s_reserve_refused = false;
    R5DecodedTexture decoded;
    const BOOL ok = r5_png_signature(dds, dds_size)
                        ? r5_decode_png(debug_name, dds, dds_size, decoded)
                        : r5_decode_dds(debug_name, dds, dds_size, skip_mips, decoded);
    if (!ok || !decoded.payload || !decoded.payload_size)
    {
        if (out_short_of_memory)
            *out_short_of_memory = s_reserve_refused;
        return FALSE;
    }

    out.desc = decoded.desc;
    out.original_mips = decoded.original_mips;
    out.skipped_mips = decoded.skipped_mips;
    if (!decoded.owned_bytes.empty())
        out.bytes.swap(decoded.owned_bytes);
    else if (r5_try_reserve(out.bytes, decoded.payload_size))
        out.bytes.assign(decoded.payload, decoded.payload + decoded.payload_size);
    else
    {
        RendererLog(ELogCategory::Resource, ELogSeverity::Error, ERendererLogVisibility::MainAndDedicated,
                    "VK textures: CPU payload allocation failed for '%s' (%u B)", debug_name, u32(decoded.payload_size));
        out = VK_TexturePayload{};
        if (out_short_of_memory)
            *out_short_of_memory = true;
        return FALSE;
    }
    return TRUE;
}

static VkImage r5_create_prepared(VK_TextureRegistry& registry, LPCSTR debug_name,
                                  const VK_TextureRegistry::Desc& source_desc, const u8* source_bytes, size_t source_size,
                                  u32 skipped_mips, u32& out_mem_usage, u32 extra_skip, VK_TextureRegistry::EAdmission admission,
                                  u32* out_effective_skip)
{
    out_mem_usage = 0;
    if (out_effective_skip)
        *out_effective_skip = 0;
    if (!source_desc.width || !source_desc.height || !source_desc.mips || 0 == source_size)
        return VK_NULL_HANDLE;

    VK_TextureRegistry::Desc desc = source_desc;
    const u8* upload = source_bytes;
    size_t upload_size = source_size;
    u32 pressure_skip = 0;
    u32 admission_extra = 0;
    const bool shrinkable = desc.mips > 1 && 1 == desc.layers && !desc.cube && 1 == desc.depth;
    const u32 requested_skip = shrinkable ? (extra_skip < desc.mips - 1 ? extra_skip : desc.mips - 1) : 0;
    auto drop_level = [&](u32* counter) -> bool
    {
        const size_t level = r5_mip_bytes(desc.format, desc.width, desc.height);
        size_t level_bytes = 0;
        if (level == SIZE_MAX || !r5_checked_mul_size(level, desc.depth, level_bytes) || level_bytes > upload_size)
            return false;
        upload += level_bytes;
        upload_size -= level_bytes;
        desc.width = desc.width > 1 ? desc.width >> 1 : 1;
        desc.height = desc.height > 1 ? desc.height >> 1 : 1;
        desc.depth = desc.depth > 1 ? desc.depth >> 1 : 1;
        --desc.mips;
        ++*counter;
        return true;
    };
    while (pressure_skip < requested_skip && drop_level(&pressure_skip))
    {
    }

    //	NoShed still charges its bytes (the image is real VRAM) but may not give
    //	up mips: a HUD reticle's shader reads a fixed mip-0 window.
    const u32 max_admission_skip = VK_TextureRegistry::EAdmission::Normal == admission ? k_admit_max_extra_skip : 0;
    VK_TargetReservation reservation;
    if (VK_TextureRegistry::EAdmission::Bypass != admission)
    {
        xrCriticalSectionGuard admission_guard(s_target_admission_guard);
        u64 budget_target = 0, budget_usage = 0;
        if (HWVK.DeviceLocalStreamingBudget(budget_target, budget_usage))
        {
            const bool committed_overflow = budget_usage > u64(-1) - s_target_reserved_bytes;
            const u64 committed = committed_overflow ? u64(-1) : budget_usage + s_target_reserved_bytes;
            if (committed >= budget_target)
                ++s_admit_overrun_total;
            const u64 headroom = committed < budget_target ? budget_target - committed : 0;
            u64 candidate_bytes = r5_estimated_image_bytes(desc.format, desc.width, desc.height,
                                                           desc.depth, desc.layers, 1, desc.mips);
            while (candidate_bytes > headroom && shrinkable && desc.mips > 1 && admission_extra < max_admission_skip)
            {
                if (!drop_level(&admission_extra))
                    break;
                candidate_bytes = r5_estimated_image_bytes(desc.format, desc.width, desc.height,
                                                           desc.depth, desc.layers, 1, desc.mips);
            }
            if (candidate_bytes > headroom)
                ++s_admit_forced_total;
            if (candidate_bytes <= u64(-1) - s_target_reserved_bytes)
            {
                s_target_reserved_bytes += candidate_bytes;
                if (s_target_reserved_bytes > s_target_peak_reserved_bytes)
                    s_target_peak_reserved_bytes = s_target_reserved_bytes;
                reservation = VK_TargetReservation(candidate_bytes);
            }
            ++s_admit_device_total;
            ++s_admit_skip_hist[admission_extra < 2 ? admission_extra : 2];
        }
    }

    const u64 image_bytes = r5_estimated_image_bytes(desc.format, desc.width, desc.height,
                                                     desc.depth, desc.layers, 1, desc.mips);
    if (out_effective_skip)
        *out_effective_skip = skipped_mips + pressure_skip + admission_extra;
    if (image_bytes > u32(-1) || image_bytes > upload_size)
        return VK_NULL_HANDLE;
    const VkImage image = registry.Create(debug_name, desc, upload, upload_size);
    if (image)
        out_mem_usage = u32(image_bytes);
    if (VK_TextureRegistry::EAdmission::Bypass != admission)
        r5_flush_admission_telemetry();
    return image;
}

VkImage VK_TextureRegistry::CreatePrepared(LPCSTR debug_name, const VK_TexturePayload& payload,
                                           u32& out_mem_usage, u32 extra_skip, EAdmission admission, u32* out_effective_skip)
{
    return r5_create_prepared(*this, debug_name, payload.desc, payload.bytes.data(), payload.bytes.size(),
                              payload.skipped_mips, out_mem_usage, extra_skip, admission, out_effective_skip);
}

VkImage VK_TextureRegistry::CreateFromDDS(LPCSTR debug_name, const void* dds, size_t dds_size,
                                          u32& out_mem_usage, u32 skip_mips, EAdmission admission, u32* out_effective_skip)
{
    out_mem_usage = 0;
    if (out_effective_skip)
        *out_effective_skip = 0;
    R5DecodedTexture decoded;
    const BOOL ok = r5_png_signature(dds, dds_size)
                        ? r5_decode_png(debug_name, dds, dds_size, decoded)
                        : r5_decode_dds(debug_name, dds, dds_size, skip_mips, decoded);
    if (!ok || !decoded.payload || !decoded.payload_size)
        return VK_NULL_HANDLE;
    return r5_create_prepared(*this, debug_name, decoded.desc, decoded.payload, decoded.payload_size,
                              decoded.skipped_mips, out_mem_usage, 0, admission, out_effective_skip);
}

// Header-only peek, no image creation (contract in vkTexture.h). It shares CreateFromDDS's PNG signature
// decision, then repeats only the DDS magic/header-length check against the same DDS_HEADER type;
// format/layer/cube/volume decoding is never repeated.
u32 VK_TextureRegistry::PeekDDSMips(const void* dds, size_t dds_size)
{
    // D3DX reports the active PNG payloads as one level. Answering that at the same parser boundary
    // keeps normal loads and explicit reopen/promote in agreement without a second decoder path.
    if (r5_png_signature(dds, dds_size))
        return 1;
    if (!dds || dds_size < 4 + sizeof(DDS_HEADER) || *(const u32*)dds != DDS_MAGIC)
        return 0;
    const DDS_HEADER* h = (const DDS_HEADER*)((const u8*)dds + 4);
    return r5_dds_mip_count(*h);
}
