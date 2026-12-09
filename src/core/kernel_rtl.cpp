// Kernel HLE: time, IRQL, interlocked, Rtl memory / strings / time, crypto (Xc), EEPROM settings, symbolic links, sections, small ones
#include "core/kernel_internal.h"

namespace olive {
namespace kern {

K(KeQueryPerformanceCounter) { uint64_t v = k.m.instructions; k.ret64(v); return (uint32_t)v; }
K(KeQueryPerformanceFrequency) { k.ret64(733333333ull); return 733333333u; }
K(KeQuerySystemTime) { k.m.wr64(k.arg(0), k.m.time_100ns()); return 0; }
K(KeQueryInterruptTime) { uint64_t v = k.m.time_100ns() - k.m.boot_time; k.ret64(v); return (uint32_t)v; }
K(KeRaiseIrqlToDpcLevel) { uint32_t o = k.m.rd8(KPCR_ADDR + off::KPCR_Irql); k.m.wr8(KPCR_ADDR + off::KPCR_Irql, 2); return o; }
K(KeRaiseIrqlToSynchLevel) { uint32_t o = k.m.rd8(KPCR_ADDR + off::KPCR_Irql); k.m.wr8(KPCR_ADDR + off::KPCR_Irql, 28); return o; }
K(KfRaiseIrql) { uint32_t o = k.m.rd8(KPCR_ADDR + off::KPCR_Irql); k.m.wr8(KPCR_ADDR + off::KPCR_Irql, (uint8_t)k.arg(0)); return o; }
K(KfLowerIrql) { k.m.wr8(KPCR_ADDR + off::KPCR_Irql, (uint8_t)k.arg(0)); return 0; }
K(KeGetCurrentIrql) { return k.m.rd8(KPCR_ADDR + off::KPCR_Irql); }

// interlocked (fastcall)
K(InterlockedIncrement) { uint32_t v = k.m.rd32(k.arg(0)) + 1; k.m.wr32(k.arg(0), v); return v; }
K(InterlockedDecrement) { uint32_t v = k.m.rd32(k.arg(0)) - 1; k.m.wr32(k.arg(0), v); return v; }
K(InterlockedExchange) { uint32_t o = k.m.rd32(k.arg(0)); k.m.wr32(k.arg(0), k.arg(1)); return o; }
K(InterlockedExchangeAdd) { uint32_t o = k.m.rd32(k.arg(0)); k.m.wr32(k.arg(0), o + k.arg(1)); return o; }
K(InterlockedCompareExchange)
{
    // (Destination, Exchange, Comparand)
    uint32_t o = k.m.rd32(k.arg(0));
    if (o == k.arg(2)) k.m.wr32(k.arg(0), k.arg(1));
    return o;
}

// runtime library
K(RtlZeroMemory) { k.m.zero(k.arg(0), k.arg(1)); return 0; }
K(RtlFillMemory) { for (uint32_t i = 0; i < k.arg(1); i++) k.m.wr8(k.arg(0) + i, (uint8_t)k.arg(2)); return 0; }
K(RtlFillMemoryUlong) { for (uint32_t i = 0; i + 4 <= k.arg(1); i += 4) k.m.wr32(k.arg(0) + i, k.arg(2)); return 0; }
K(RtlMoveMemory)
{
    std::vector<uint8_t> tmp(k.arg(2));
    for (uint32_t i = 0; i < k.arg(2); i++) tmp[i] = k.m.rd8(k.arg(1) + i);
    for (uint32_t i = 0; i < k.arg(2); i++) k.m.wr8(k.arg(0) + i, tmp[i]);
    return 0;
}
K(RtlCompareMemory)
{
    uint32_t i = 0;
    while (i < k.arg(2) && k.m.rd8(k.arg(0) + i) == k.m.rd8(k.arg(1) + i)) i++;
    return i;
}
K(RtlCompareMemoryUlong)
{
    uint32_t i = 0;
    while (i + 4 <= k.arg(1) && k.m.rd32(k.arg(0) + i) == k.arg(2)) i += 4;
    return i;
}
K(RtlInitAnsiString)
{
    uint32_t s = k.arg(1);
    uint32_t n = s ? (uint32_t)k.m.rdstr(s, 0xFFFE).size() : 0;
    k.m.wr16(k.arg(0), (uint16_t)n);
    k.m.wr16(k.arg(0) + 2, (uint16_t)(s ? n + 1 : 0));
    k.m.wr32(k.arg(0) + 4, s);
    return 0;
}
K(RtlInitUnicodeString)
{
    uint32_t s = k.arg(1), n = 0;
    if (s) while (k.m.rd16(s + 2 * n) && n < 0x7FFE) n++;
    k.m.wr16(k.arg(0), (uint16_t)(2 * n));
    k.m.wr16(k.arg(0) + 2, (uint16_t)(s ? 2 * n + 2 : 0));
    k.m.wr32(k.arg(0) + 4, s);
    return 0;
}
K(NtUserIoApcDispatcher)
{
    // (ApcContext, IoStatusBlock*, Reserved): the I/O APC XAPI ReadFileEx / WriteFileEx pass; ApcContext is the caller's
    // completion routine (ErrorCode, NumberOfBytesTransfered, Overlapped*). The OVERLAPPED starts with the IO_STATUS_BLOCK.
    const uint32_t iosb_ptr = k.arg(1), st = k.m.rd32(iosb_ptr), info = k.m.rd32(iosb_ptr + 4);
    const uint32_t err = st == 0 ? 0 : st == 0xC0000011u ? 38 : 31;  // success, HANDLE_EOF, GEN_FAILURE
    k.m.call_guest(k.arg(0), {err, info, iosb_ptr});
    return 0;
}
K(RtlNtStatusToDosError)
{
    uint32_t s = k.arg(0);
    switch (s) {
    case 0: return 0;
    case STATUS_INVALID_HANDLE: return 6;
    case STATUS_NO_MEMORY: return 8;
    case STATUS_INVALID_PARAMETER: return 87;
    case STATUS_TIMEOUT: return 1460;
    case 0xC0000034: return 2;  // OBJECT_NAME_NOT_FOUND -> FILE_NOT_FOUND
    case 0xC000003A: return 3;  // OBJECT_PATH_NOT_FOUND
    case 0xC0000022: return 5;  // ACCESS_DENIED
    case 0xC0000035: return 183;  // OBJECT_NAME_COLLISION -> ALREADY_EXISTS
    case 0xC00000BA: return 5;    // FILE_IS_A_DIRECTORY
    case 0xC0000103: return 267;  // NOT_A_DIRECTORY -> ERROR_DIRECTORY
    case 0xC0000011: return 38;   // END_OF_FILE -> HANDLE_EOF
    case 0x103: return 997;       // PENDING -> IO_PENDING (marker asyncread: an asynchronous read in flight)
    case 0x80000006: return 18;   // NO_MORE_FILES
    case 0xC000000F: return 2;    // NO_SUCH_FILE
    case 0xC00000A2: return 19;   // MEDIA_WRITE_PROTECTED -> WRITE_PROTECT
    case 0xC0000101: return 145;  // DIRECTORY_NOT_EMPTY -> DIR_NOT_EMPTY
    case 0xC0000121: return 5;    // CANNOT_DELETE
    case 0xC0000023: return 122;  // BUFFER_TOO_SMALL -> INSUFFICIENT_BUFFER
    case 0x80000005: return 234;  // BUFFER_OVERFLOW -> MORE_DATA
    case 0x8000001A: return 259;  // NO_MORE_ENTRIES -> NO_MORE_ITEMS
    case 0xC0000010: return 1;    // INVALID_DEVICE_REQUEST -> INVALID_FUNCTION
    case 0xC0000002: return 1;    // NOT_IMPLEMENTED
    case 0xC0000003: return 87;   // INVALID_INFO_CLASS
    case 0xC0000004: return 24;   // INFO_LENGTH_MISMATCH -> BAD_LENGTH
    case 0xC0000033: return 123;  // OBJECT_NAME_INVALID -> INVALID_NAME
    case 0xC0000043: return 32;   // SHARING_VIOLATION
    case 0xC000007F: return 112;  // DISK_FULL
    case 0xC0000001: return 31;   // UNSUCCESSFUL -> GEN_FAILURE
    default: return 317;        // ERROR_MR_MID_NOT_FOUND
    }
}
K(RtlRaiseException)
{
    k.m.logf("[kernel] RtlRaiseException(code %08x) - SEH dispatch is not implemented", k.m.rd32(k.arg(0)));
    k.m.stopped = true;
    k.m.exit_code = 5;
    return 0;
}
// SHA-1 (XcSHA*): state kept in the guest context: h[5] (20), bit count (8), buffer (64), buffered bytes (4)
void sha1_block(uint32_t h[5], const uint8_t *p)
{
    uint32_t w[80];
    for (int i = 0; i < 16; i++) w[i] = (uint32_t)p[4 * i] << 24 | p[4 * i + 1] << 16 | p[4 * i + 2] << 8 | p[4 * i + 3];
    for (int i = 16; i < 80; i++) { uint32_t x = w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16]; w[i] = x << 1 | x >> 31; }
    uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4];
    for (int i = 0; i < 80; i++) {
        uint32_t f, kk;
        if (i < 20) { f = (b & c) | (~b & d); kk = 0x5A827999; }
        else if (i < 40) { f = b ^ c ^ d; kk = 0x6ED9EBA1; }
        else if (i < 60) { f = (b & c) | (b & d) | (c & d); kk = 0x8F1BBCDC; }
        else { f = b ^ c ^ d; kk = 0xCA62C1D6; }
        uint32_t t = (a << 5 | a >> 27) + f + e + kk + w[i];
        e = d; d = c; c = b << 30 | b >> 2; b = a; a = t;
    }
    h[0] += a; h[1] += b; h[2] += c; h[3] += d; h[4] += e;
}
struct Sha {
    uint32_t h[5];
    uint64_t bits;
    uint8_t buf[64];
    uint32_t n;
    void load(Machine &m, uint32_t ctx)
    {
        for (int i = 0; i < 5; i++) h[i] = m.rd32(ctx + 4 * i);
        bits = m.rd64(ctx + 20);
        for (int i = 0; i < 64; i++) buf[i] = m.rd8(ctx + 28 + i);
        n = m.rd32(ctx + 92) & 63;
    }
    void store(Machine &m, uint32_t ctx)
    {
        for (int i = 0; i < 5; i++) m.wr32(ctx + 4 * i, h[i]);
        m.wr64(ctx + 20, bits);
        for (int i = 0; i < 64; i++) m.wr8(ctx + 28 + i, buf[i]);
        m.wr32(ctx + 92, n);
    }
    void update(const uint8_t *p, uint32_t len)
    {
        bits += (uint64_t)len * 8;
        while (len--) {
            buf[n++] = *p++;
            if (n == 64) { sha1_block(h, buf); n = 0; }
        }
    }
};
K(XcSHAInit)
{
    Sha s{{0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0}, 0, {}, 0};
    s.store(k.m, k.arg(0));
    return 0;
}
K(XcSHAUpdate)
{
    Sha s;
    s.load(k.m, k.arg(0));
    std::vector<uint8_t> d(k.arg(2));
    for (uint32_t i = 0; i < k.arg(2); i++) d[i] = k.m.rd8(k.arg(1) + i);
    s.update(d.data(), (uint32_t)d.size());
    s.store(k.m, k.arg(0));
    return 0;
}
K(XcSHAFinal)
{
    Sha s;
    s.load(k.m, k.arg(0));
    uint64_t bits = s.bits;
    uint8_t pad = 0x80, z = 0, len[8];
    s.update(&pad, 1);
    while (s.n != 56) s.update(&z, 1);
    for (int i = 0; i < 8; i++) len[i] = (uint8_t)(bits >> (56 - 8 * i));
    s.update(len, 8);
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 4; j++) k.m.wr8(k.arg(1) + 4 * i + j, (uint8_t)(s.h[i] >> (24 - 8 * j)));
    return 0;
}
// SHA-1 of host bytes (XcHMAC)
void sha1(const uint8_t *p, size_t len, uint8_t out[20])
{
    Sha s{{0x67452301, 0xEFCDAB89, 0x98BADCFE, 0x10325476, 0xC3D2E1F0}, 0, {}, 0};
    s.update(p, (uint32_t)len);
    const uint64_t bits = s.bits;
    uint8_t pad = 0x80, z = 0, lb[8];
    s.update(&pad, 1);
    while (s.n != 56) s.update(&z, 1);
    for (int i = 0; i < 8; i++) lb[i] = (uint8_t)(bits >> (56 - 8 * i));
    s.update(lb, 8);
    for (int i = 0; i < 5; i++)
        for (int j = 0; j < 4; j++) out[4 * i + j] = (uint8_t)(s.h[i] >> (24 - 8 * j));
}
std::vector<uint8_t> guest_bytes(Machine &m, uint32_t a, uint32_t n)
{
    std::vector<uint8_t> v(n);
    for (uint32_t i = 0; i < n; i++) v[i] = m.rd8(a + i);
    return v;
}
// RC4: the key structure is S[256], then i and j (bytes)
K(XcRC4Key)
{
    // (KeyStruct*, KeyLength, Key*)
    const uint32_t ks = k.arg(0), kl = k.arg(1);
    std::vector<uint8_t> key = guest_bytes(k.m, k.arg(2), kl);
    uint8_t S[256];
    for (int i = 0; i < 256; i++) S[i] = (uint8_t)i;
    for (int i = 0, j = 0; i < 256 && kl; i++) {
        j = (j + S[i] + key[i % kl]) & 255;
        std::swap(S[i], S[j]);
    }
    for (int i = 0; i < 256; i++) k.m.wr8(ks + i, S[i]);
    k.m.wr8(ks + 256, 0), k.m.wr8(ks + 257, 0);
    return 0;
}
K(XcRC4Crypt)
{
    // (KeyStruct*, InputLength, Input*): in place
    const uint32_t ks = k.arg(0), n = k.arg(1), p = k.arg(2);
    uint8_t S[256];
    for (int i = 0; i < 256; i++) S[i] = k.m.rd8(ks + i);
    uint8_t i = k.m.rd8(ks + 256), j = k.m.rd8(ks + 257);
    for (uint32_t q = 0; q < n; q++) {
        i = (uint8_t)(i + 1);
        j = (uint8_t)(j + S[i]);
        std::swap(S[i], S[j]);
        k.m.wr8(p + q, k.m.rd8(p + q) ^ S[(uint8_t)(S[i] + S[j])]);
    }
    for (int q = 0; q < 256; q++) k.m.wr8(ks + q, S[q]);
    k.m.wr8(ks + 256, i), k.m.wr8(ks + 257, j);
    return 0;
}
K(XcHMAC)
{
    // (KeyMaterial*, KeyLength, Data*, DataLength, Data2*, Data2Length, Digest*): HMAC-SHA1 of Data || Data2
    std::vector<uint8_t> key = guest_bytes(k.m, k.arg(0), k.arg(1));
    if (key.size() > 64) { uint8_t h[20]; sha1(key.data(), key.size(), h); key.assign(h, h + 20); }
    key.resize(64, 0);
    std::vector<uint8_t> inner(64), outer(64);
    for (int i = 0; i < 64; i++) inner[i] = key[i] ^ 0x36, outer[i] = key[i] ^ 0x5C;
    std::vector<uint8_t> d1 = guest_bytes(k.m, k.arg(2), k.arg(3)), d2 = guest_bytes(k.m, k.arg(4), k.arg(5));
    inner.insert(inner.end(), d1.begin(), d1.end());
    inner.insert(inner.end(), d2.begin(), d2.end());
    uint8_t ih[20], oh[20];
    sha1(inner.data(), inner.size(), ih);
    outer.insert(outer.end(), ih, ih + 20);
    sha1(outer.data(), outer.size(), oh);
    for (int i = 0; i < 20; i++) k.m.wr8(k.arg(6) + i, oh[i]);
    return 0;
}
K(XcDESKeyParity)
{
    // (Key*, KeyLength): each byte gets odd parity in bit 0
    for (uint32_t i = 0; i < k.arg(1); i++) {
        uint8_t b = k.m.rd8(k.arg(0) + i) & 0xFE, ones = (uint8_t)__builtin_popcount(b);
        k.m.wr8(k.arg(0) + i, b | ((ones & 1) ? 0 : 1));
    }
    return 0;
}
// DES / 3DES and RSA are used by the network stack (system link) and signature checks: not emulated yet
K(XcKeyTable)
{
    k.m.logf("[kernel] XcKeyTable cipher %u: DES not implemented", k.arg(0));
    return 0;
}
K(XcBlockCryptCBC)
{
    // (Cipher, InputLength, Output*, Input*, KeyTable*, Op, Feedback*): copies the input through (no cipher)
    static bool warned;
    if (!warned) warned = true, k.m.logf("[kernel] XcBlockCryptCBC: DES not implemented (data copied)");
    for (uint32_t i = 0; i < k.arg(1); i++) k.m.wr8(k.arg(2) + i, k.m.rd8(k.arg(3) + i));
    return 0;
}
K(XcModExp)
{
    static bool warned;
    if (!warned) warned = true, k.m.logf("[kernel] XcModExp: RSA not implemented");
    return 0;
}
// EEPROM: a synthetic 256-byte image with the real layout (NTSC-M, North America, English), so whole-block reads
// (XC_MAX_ALL, nxdk's rand_s seed) and single settings agree.
//   0x30 factory: 0x34 serial[12], 0x40 MAC[6], 0x48 online key[16], 0x58 AV region
//   0x60 user: 0x64 timezone bias, ..., 0x90 language, 0x94 video, 0x98 audio, 0x9C/0xA0/0xA4 parental, 0xBC misc
void eeprom_image(uint8_t e[256])
{
    memset(e, 0, 256);
    static const char serial[] = "000000000000";
    memcpy(e + 0x34, serial, 12);
    static const uint8_t mac[6] = {0x00, 0x50, 0xF2, 0x00, 0x00, 0x01};
    memcpy(e + 0x40, mac, 6);
    auto put = [&](int off, uint32_t v) { e[off] = (uint8_t)v; e[off + 1] = (uint8_t)(v >> 8); e[off + 2] = (uint8_t)(v >> 16); e[off + 3] = (uint8_t)(v >> 24); };
    put(0x58, 0x00400100);  // NTSC-M
    put(0x90, 1);           // English
    // the factory and user sections' checksums (the first dword of each): the complement of the 64-bit sum of the
    // section's other dwords folded to 32 bits, as the kernel / dashboard compute it
    auto crc = [&](int from, int len) {
        uint32_t high = 0, low = 0;
        for (int i = from; i < from + len; i += 4) {
            const uint32_t v = e[i] | e[i + 1] << 8 | e[i + 2] << 16 | (uint32_t)e[i + 3] << 24;
            const uint64_t sum = ((uint64_t)high << 32 | low) + v;
            high = (uint32_t)(sum >> 32), low = (uint32_t)sum;
        }
        return ~(high + low);
    };
    put(0x30, crc(0x34, 0x2C));
    put(0x60, crc(0x64, 0x5C));
}
K(ExQueryNonVolatileSetting)
{
    // (ValueIndex, Type*, Value*, ValueLength, ResultLength*)
    uint8_t e[256];
    eeprom_image(e);
    uint32_t idx = k.arg(0), type = 4, off = 0, size = 4;
    switch (idx) {
    case 0xFFFF: type = 3; off = 0; size = 256; break;  // XC_MAX_ALL: the whole EEPROM, REG_BINARY
    case 0x00FF: type = 3; off = 0x60; size = 0x60; break;  // XC_MAX_OS: the user section (language, video, audio...)
    case 0x01FF: type = 3; off = 0x30; size = 0x30; break;  // XC_MAX_FACTORY: the factory section
    case 0x0000: off = 0x64; break;                     // XC_TIMEZONE_BIAS
    case 0x0007: off = 0x90; break;                     // XC_LANGUAGE
    case 0x0008: off = 0x94; break;                     // XC_VIDEO
    case 0x0009: off = 0x98; break;                     // XC_AUDIO
    case 0x000A: off = 0x9C; break;                     // XC_P_CONTROL_GAMES
    case 0x000B: off = 0xA0; break;                     // XC_P_CONTROL_PASSWORD
    case 0x000C: off = 0xA4; break;                     // XC_P_CONTROL_MOVIES
    case 0x0011: off = 0xBC; break;                     // XC_MISC
    case 0x0100: type = 3; off = 0x34; size = 12; break;  // XC_FACTORY_SERIAL_NUMBER
    case 0x0101: type = 3; off = 0x40; size = 6; break;   // XC_FACTORY_ETHERNET_ADDR
    case 0x0103: off = 0x58; break;                     // XC_FACTORY_AV_REGION
    case 0x0104: if (k.arg(1)) k.m.wr32(k.arg(1), 4); if (k.arg(2)) k.m.wr32(k.arg(2), 1); if (k.arg(4)) k.m.wr32(k.arg(4), 4);
        return STATUS_SUCCESS;                          // XC_FACTORY_GAME_REGION: North America (stored encrypted)
    default:
        k.m.logf("[kernel] ExQueryNonVolatileSetting(%#x): unknown index, returning 0", idx);
        off = 0xFC;  // a zero dword
        break;
    }
    if (k.arg(3) < size) return 0xC0000023;  // STATUS_BUFFER_TOO_SMALL
    if (k.arg(1)) k.m.wr32(k.arg(1), type);
    for (uint32_t i = 0; i < size; i++) k.m.wr8(k.arg(2) + i, e[off + i]);
    if (k.arg(4)) k.m.wr32(k.arg(4), size);
    return STATUS_SUCCESS;
}
// object namespace: OBJECT_ATTRIBUTES {RootDirectory, ObjectName (ANSI_STRING*), Attributes}
std::string ansi(Machine &m, uint32_t str)
{
    if (!str) return {};
    uint16_t len = m.rd16(str);
    uint32_t buf = m.rd32(str + 4);
    std::string s;
    for (uint32_t i = 0; i < len; i++) s += (char)m.rd8(buf + i);
    return s;
}
std::string lower(std::string s)
{
    for (char &c : s) c = (char)tolower((unsigned char)c);
    return s;
}
K(NtOpenSymbolicLinkObject)
{
    // (LinkHandle*, ObjectAttributes*)
    std::string name = lower(ansi(k.m, k.m.rd32(k.arg(1) + 4)));
    auto it = k.m.symlinks.find(name);
    if (it == k.m.symlinks.end()) return STATUS_OBJECT_NAME_NOT_FOUND;
    uint32_t obj = k.m.pool_alloc(16 + (uint32_t)name.size() + 1);
    k.m.wr32(obj, SYMLINK_MAGIC);
    for (size_t i = 0; i <= name.size(); i++) k.m.wr8(obj + 16 + (uint32_t)i, i < name.size() ? (uint8_t)name[i] : 0);
    k.m.wr32(k.arg(0), k.m.handle_new(obj));
    return STATUS_SUCCESS;
}
K(NtQuerySymbolicLinkObject)
{
    // (LinkHandle, LinkTarget* ANSI_STRING, ReturnedLength*)
    uint32_t obj = k.m.handle_object(k.arg(0));
    if (!obj || k.m.rd32(obj) != SYMLINK_MAGIC) return STATUS_INVALID_HANDLE;
    auto it = k.m.symlinks.find(k.m.rdstr(obj + 16));
    if (it == k.m.symlinks.end()) return STATUS_OBJECT_NAME_NOT_FOUND;
    const std::string &t = it->second;
    uint32_t dst = k.arg(1), max = k.m.rd16(dst + 2), buf = k.m.rd32(dst + 4);
    if (k.arg(2)) k.m.wr32(k.arg(2), (uint32_t)t.size());
    if (t.size() > max) return 0xC0000023;  // STATUS_BUFFER_TOO_SMALL
    for (size_t i = 0; i < t.size(); i++) k.m.wr8(buf + (uint32_t)i, (uint8_t)t[i]);
    k.m.wr16(dst, (uint16_t)t.size());
    return STATUS_SUCCESS;
}
K(IoCreateSymbolicLink)
{
    // (SymbolicLinkName* ANSI_STRING, DeviceName* ANSI_STRING)
    std::string name = lower(ansi(k.m, k.arg(0))), target = ansi(k.m, k.arg(1));
    if (k.m.symlinks.count(name)) return STATUS_OBJECT_NAME_COLLISION;
    k.m.symlinks[name] = target;
    k.m.logf("[kernel] symbolic link %s -> %s", name.c_str(), target.c_str());
    return STATUS_SUCCESS;
}
K(IoDeleteSymbolicLink)
{
    std::string name = lower(ansi(k.m, k.arg(0)));
    return k.m.symlinks.erase(name) ? STATUS_SUCCESS : STATUS_OBJECT_NAME_NOT_FOUND;
}

// PCI configuration space (HalReadWritePCISpace): only what software reads so far
K(HalReadWritePCISpace)
{
    // (BusNumber, SlotNumber {device:5, function:3}, RegisterNumber, Buffer*, Length, WritePCISpace)
    uint32_t bus = k.arg(0), slot = k.arg(1), reg = k.arg(2), buf = k.arg(3), len = k.arg(4);
    if (k.arg(5)) return 0;  // writes ignored
    uint32_t v = 0xFFFFFFFFu;  // no device
    if (bus == 0 && slot == 0x60 && reg == 0x6C) v = 0x00000801;  // FSB PLL: 16.67 MHz * 8 / 1 = 133 MHz
    else k.m.logf("[kernel] HalReadWritePCISpace read bus %u slot %#x reg %#x len %u: no model, returning ~0", bus, slot, reg, len);
    for (uint32_t i = 0; i < len; i++) k.m.wr8(buf + i, (uint8_t)(v >> (8 * (i & 3))));
    return 0;
}
K(XeLoadSection) { return STATUS_SUCCESS; }  // all sections are loaded at boot
K(XeUnloadSection) { return STATUS_SUCCESS; }


// ---------------------------------------------------------------- small ones
K(KeSetDisableBoostThread) { return 0; }  // (Thread*, Disable) -> previous setting
K(KeStallExecutionProcessor) { return 0; }  // (Microseconds): busy wait; virtual time moves with the instructions
K(KeSaveFloatingPointState) { return STATUS_SUCCESS; }  // the FPU state is per thread here already
K(KeRestoreFloatingPointState) { return STATUS_SUCCESS; }
K(KeSynchronizeExecution)
{
    // (Interrupt*, SynchronizeRoutine, SynchronizeContext): the routine at the interrupt's IRQL; nothing preempts here
    if (!k.m.call_guest(k.arg(1), {k.arg(2)})) return 0;
    return k.m.guest_ret & 0xFF;
}
K(ExQueryPoolBlockSize) { return k.m.pool_size(k.arg(0)); }
K(HalIsResetOrShutdownPending) { return 0; }
K(HalInitiateShutdown)
{
    k.m.logf("[kernel] HalInitiateShutdown");
    k.m.stopped = true;
    k.m.exit_code = 0;
    return 0;
}

// strings: ANSI_STRING / UNICODE_STRING {Length u16 (bytes), MaximumLength u16, Buffer}
K(RtlEqualString)
{
    // (String1*, String2*, CaseInSensitive)
    uint32_t a = k.arg(0), b = k.arg(1);
    uint16_t la = k.m.rd16(a), lb = k.m.rd16(b);
    if (la != lb) return 0;
    uint32_t pa = k.m.rd32(a + 4), pb = k.m.rd32(b + 4);
    for (uint32_t i = 0; i < la; i++) {
        uint8_t x = k.m.rd8(pa + i), y = k.m.rd8(pb + i);
        if (k.arg(2)) x = (uint8_t)toupper(x), y = (uint8_t)toupper(y);
        if (x != y) return 0;
    }
    return 1;
}
K(RtlAnsiStringToUnicodeString)
{
    // (Destination UNICODE_STRING*, Source ANSI_STRING*, AllocateDestinationString)
    uint32_t d = k.arg(0), s = k.arg(1);
    uint16_t n = k.m.rd16(s);
    uint32_t src = k.m.rd32(s + 4), buf;
    if (k.arg(2)) {
        buf = k.m.pool_alloc(n * 2u + 2);
        if (!buf) return STATUS_NO_MEMORY;
        k.m.wr32(d + 4, buf);
        k.m.wr16(d + 2, (uint16_t)(n * 2 + 2));
    } else {
        buf = k.m.rd32(d + 4);
        if (n * 2u > k.m.rd16(d + 2)) return STATUS_BUFFER_OVERFLOW;
    }
    for (uint32_t i = 0; i < n; i++) k.m.wr16(buf + 2 * i, k.m.rd8(src + i));
    if (n * 2u + 2 <= k.m.rd16(d + 2)) k.m.wr16(buf + 2u * n, 0);
    k.m.wr16(d, (uint16_t)(n * 2));
    return STATUS_SUCCESS;
}
K(RtlUnicodeStringToAnsiString)
{
    // (Destination ANSI_STRING*, Source UNICODE_STRING*, AllocateDestinationString)
    uint32_t d = k.arg(0), s = k.arg(1);
    uint16_t n = k.m.rd16(s) / 2;
    uint32_t src = k.m.rd32(s + 4), buf;
    if (k.arg(2)) {
        buf = k.m.pool_alloc(n + 1u);
        if (!buf) return STATUS_NO_MEMORY;
        k.m.wr32(d + 4, buf);
        k.m.wr16(d + 2, (uint16_t)(n + 1));
    } else {
        buf = k.m.rd32(d + 4);
        if (n > k.m.rd16(d + 2)) return STATUS_BUFFER_OVERFLOW;
    }
    for (uint32_t i = 0; i < n; i++) {
        uint16_t ch = k.m.rd16(src + 2 * i);
        k.m.wr8(buf + i, ch < 256 ? (uint8_t)ch : '?');
    }
    if (n + 1u <= k.m.rd16(d + 2)) k.m.wr8(buf + n, 0);
    k.m.wr16(d, n);
    return STATUS_SUCCESS;
}

// time: LARGE_INTEGER 100 ns units since 1601-01-01 <-> TIME_FIELDS {Year, Month, Day, Hour, Minute, Second,
// Milliseconds, Weekday} (16-bit each)
int64_t days_from_civil(int64_t y, unsigned mo, unsigned d)  // days since 1970-01-01
{
    y -= mo <= 2;
    const int64_t era = (y >= 0 ? y : y - 399) / 400;
    const unsigned yoe = (unsigned)(y - era * 400);
    const unsigned doy = (153 * (mo + (mo > 2 ? -3 : 9)) + 2) / 5 + d - 1;
    const unsigned doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    return era * 146097 + (int64_t)doe - 719468;
}
constexpr int64_t DAYS_1601_TO_1970 = 134774;
K(RtlTimeToTimeFields)
{
    // (Time*, TimeFields*)
    uint64_t t = k.m.rd64(k.arg(0));
    uint32_t f = k.arg(1);
    int64_t days = (int64_t)(t / 864000000000ull) - DAYS_1601_TO_1970;
    uint64_t rem = t % 864000000000ull;
    // civil_from_days
    int64_t z = days + 719468;
    const int64_t era = (z >= 0 ? z : z - 146096) / 146097;
    const unsigned doe = (unsigned)(z - era * 146097);
    const unsigned yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    const unsigned doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    const unsigned mp = (5 * doy + 2) / 153;
    const unsigned d = doy - (153 * mp + 2) / 5 + 1, mo = mp < 10 ? mp + 3 : mp - 9;
    const int64_t y = (int64_t)yoe + era * 400 + (mo <= 2);
    k.m.wr16(f + 0, (uint16_t)y);
    k.m.wr16(f + 2, (uint16_t)mo);
    k.m.wr16(f + 4, (uint16_t)d);
    k.m.wr16(f + 6, (uint16_t)(rem / 36000000000ull));
    k.m.wr16(f + 8, (uint16_t)(rem / 600000000ull % 60));
    k.m.wr16(f + 10, (uint16_t)(rem / 10000000ull % 60));
    k.m.wr16(f + 12, (uint16_t)(rem / 10000ull % 1000));
    k.m.wr16(f + 14, (uint16_t)((days % 7 + 7 + 4) % 7));  // 1970-01-01 was a Thursday (0 = Sunday)
    return 0;
}
K(RtlTimeFieldsToTime)
{
    // (TimeFields*, Time*) -> BOOLEAN
    uint32_t f = k.arg(0);
    unsigned y = k.m.rd16(f), mo = k.m.rd16(f + 2), d = k.m.rd16(f + 4), h = k.m.rd16(f + 6), mi = k.m.rd16(f + 8),
             s = k.m.rd16(f + 10), ms = k.m.rd16(f + 12);
    if (y < 1601 || mo < 1 || mo > 12 || d < 1 || d > 31 || h > 23 || mi > 59 || s > 59 || ms > 999) return 0;
    int64_t days = days_from_civil(y, mo, d) + DAYS_1601_TO_1970;
    uint64_t t = (uint64_t)days * 864000000000ull + h * 36000000000ull + mi * 600000000ull + s * 10000000ull + ms * 10000ull;
    k.m.wr64(k.arg(1), t);
    return 1;
}

// structured exception handling: unwind the registration chain (fs:[0]) up to TargetFrame. The handlers are not
// called (no __finally blocks run); logged so a title that depends on it shows up.
K(RtlUnwind)
{
    // (TargetFrame, TargetIp, ExceptionRecord*, ReturnValue)
    uint32_t target = k.arg(0), head = k.m.rd32(KPCR_ADDR), n = 0;
    while (head != 0xFFFFFFFFu && head && head != target && n < 1000) { head = k.m.rd32(head); n++; }
    k.m.wr32(KPCR_ADDR, target ? head : 0xFFFFFFFFu);
    k.m.logf("[kernel] RtlUnwind to %08x: %u frames removed (their handlers not called)", target, n);
    return k.arg(3);
}


}  // namespace kern
}  // namespace olive
