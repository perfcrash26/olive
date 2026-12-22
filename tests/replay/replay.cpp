// Replays native-oracle vectors (tests/oracle) through the interpreter and reports mismatches per form.
// Portable: runs on the PC and (via tests/wiiu) on the Wii U, where it also proves the big-endian host paths.
#include "replay.h"

#include <stdio.h>
#include <math.h>
#include <string.h>

#include "cpu/x86_interp.h"
#include "../oracle/vectors.h"

namespace {

struct Reader {
    const uint8_t *p, *end;
    bool ok = true;
    const uint8_t *take(size_t n)
    {
        if ((size_t)(end - p) < n) { ok = false; return nullptr; }
        const uint8_t *r = p;
        p += n;
        return r;
    }
    uint32_t u8() { const uint8_t *q = take(1); return q ? q[0] : 0; }
    uint32_t u16() { const uint8_t *q = take(2); return q ? (uint32_t)(q[0] | q[1] << 8) : 0; }
    uint32_t u32() { const uint8_t *q = take(4); return q ? x86::ld32(q) : 0; }
};

struct FormStat {
    uint32_t run, pass, fail, unimpl;
    char first[600];
    char key[24];
};

const char *fault_name(x86::Fault f)
{
    switch (f) {
    case x86::Fault::None: return "none";
    case x86::Fault::DE: return "DE";
    case x86::Fault::UD: return "UD";
    case x86::Fault::GP: return "GP";
    case x86::Fault::PF: return "PF";
    case x86::Fault::BP: return "BP";
    case x86::Fault::INT: return "INT";
    case x86::Fault::HLT: return "HLT";
    case x86::Fault::UNIMPL: return "UNIMPL";
    }
    return "?";
}

bool fault_matches(uint8_t vf, x86::Fault f)
{
    switch (vf) {
    case VF_NONE: return f == x86::Fault::None;
    case VF_SEGV: return f == x86::Fault::PF || f == x86::Fault::GP;
    case VF_FPE: return f == x86::Fault::DE;
    case VF_ILL: return f == x86::Fault::UD;
    default: return false;
    }
}

double f80_to_double(const uint8_t *p)
{
    uint64_t sig = x86::ld32(p) | (uint64_t)x86::ld32(p + 4) << 32;
    unsigned se = x86::ld16(p + 8), e = se & 0x7FFF;
    double v = e == 0x7FFF ? (sig << 1 ? NAN : INFINITY) : ldexp((double)sig, (int)(e ? e : 1) - 16383 - 63);
    return (se & 0x8000) ? -v : v;
}

// x87/SSE state after the instruction (FXSAVE images); instruction pointers are not compared
void cmp_fx(const uint8_t *nat, const uint8_t *ours, const x86::Cpu &cpu, char *why, size_t n)
{
    if (x86::ld16(nat) != x86::ld16(ours)) { snprintf(why, n, "fcw native=%04x ours=%04x", x86::ld16(nat), x86::ld16(ours)); return; }
    uint16_t m = (uint16_t)~cpu.undef_fsw;
    if ((x86::ld16(nat + 2) ^ x86::ld16(ours + 2)) & m) {
        const uint8_t *a = nat + 32, *b = ours + 32;
        snprintf(why, n, "fsw native=%04x ours=%04x (st0 native=%04x:%08x%08x ours=%04x:%08x%08x)", x86::ld16(nat + 2),
                 x86::ld16(ours + 2), x86::ld16(a + 8), x86::ld32(a + 4), x86::ld32(a), x86::ld16(b + 8), x86::ld32(b + 4), x86::ld32(b));
        return;
    }
    if (nat[4] != ours[4]) { snprintf(why, n, "ftw native=%02x ours=%02x", nat[4], ours[4]); return; }
    if (x86::ld32(nat + 24) != x86::ld32(ours + 24)) { snprintf(why, n, "mxcsr native=%08x ours=%08x", x86::ld32(nat + 24), x86::ld32(ours + 24)); return; }
    for (int i = 0; i < 8; i++) {
        const uint8_t *a = nat + 32 + 16 * i, *b = ours + 32 + 16 * i;
        if (!memcmp(a, b, 10) || ((cpu.undef_st >> i) & 1)) continue;
        if ((cpu.approx_st >> i) & 1) {
            double x = f80_to_double(a), y = f80_to_double(b);
            if (x == y || (isnan(x) && isnan(y)) || fabs(x - y) <= 1e-13 * fabs(x)) continue;
        }
        snprintf(why, n, "st%d native=%04x:%08x%08x ours=%04x:%08x%08x", i, x86::ld16(a + 8), x86::ld32(a + 4), x86::ld32(a),
                 x86::ld16(b + 8), x86::ld32(b + 4), x86::ld32(b));
        return;
    }
    for (int r = 0; r < 8; r++)
        for (int l = 0; l < 4; l++) {
            uint32_t x = x86::ld32(nat + 160 + 16 * r + 4 * l), y = x86::ld32(ours + 160 + 16 * r + 4 * l);
            if (x == y) continue;
            if ((cpu.approx_xmm >> (r * 4 + l)) & 1) {  // RCPPS/RSQRTPS: |error| <= 1.5 * 2^-12 relative
                float fx, fy;
                memcpy(&fx, &x, 4);
                memcpy(&fy, &y, 4);
                if (fabsf(fx - fy) <= fabsf(fx) * (1.5f / 4096.0f) * 1.01f) continue;
            }
            snprintf(why, n, "xmm%d[%d] native=%08x ours=%08x", r, l, x, y);
            return;
        }
}

}  // namespace

void (*g_replay_engine)(x86::Cpu &) = nullptr;
void (*g_replay_setup)(x86::Memory &, uint8_t *, uint32_t, uint32_t) = nullptr;
uint8_t *(*g_replay_backing)(uint32_t, uint32_t) = nullptr;

ReplayResult replay_vectors(const uint8_t *data, size_t size, void (*log)(const char *), int max_fail_logs)
{
    static uint8_t scr_own[SCR_SIZE], scr_pre[SCR_SIZE], code_own[CODE_SIZE];
    uint8_t *scr = g_replay_backing ? g_replay_backing(SCR, SCR_SIZE) : nullptr, *code = g_replay_backing ? g_replay_backing(CODE, CODE_SIZE) : nullptr;
    if (!scr) scr = scr_own;
    if (!code) code = code_own;
    static FormStat stats[1024];
    memset(stats, 0, sizeof stats);
    ReplayResult res{};
    char line[600];

    Reader rd{data, data + size};
    const uint8_t *magic = rd.take(4);
    if (!magic || memcmp(magic, "XV02", 4) != 0) {
        log("replay: bad vector file");
        res.bad_file = true;
        return res;
    }

    x86::Memory mem;
    mem.map(SCR, SCR_SIZE, scr);
    mem.map(CODE, CODE_SIZE, code);
    if (g_replay_setup) g_replay_setup(mem, scr, SCR, SCR_SIZE);
    x86::Cpu cpu;
    int logged = 0;

    while (rd.p < rd.end) {
        uint32_t form = rd.u16(), seed = rd.u32(), len = rd.u8();
        const uint8_t *bytes = rd.take(len);
        uint32_t pre[10], post[10];
        for (uint32_t &v : pre) v = rd.u32();
        uint32_t npatch = rd.u8();
        const uint8_t *patch = rd.take(npatch * 3);
        for (uint32_t &v : post) v = rd.u32();
        uint8_t vf = (uint8_t)rd.u8(), trapno = (uint8_t)rd.u8();
        bool hasfx = rd.u8() != 0;
        const uint8_t *fx_pre = hasfx ? rd.take(FX_REC) : nullptr;
        const uint8_t *fx_post = hasfx ? rd.take(FX_REC) : nullptr;
        uint32_t ndiff = rd.u16();
        const uint8_t *diff = rd.take(ndiff * 3);
        if (!rd.ok) { log("replay: truncated vector file"); res.bad_file = true; break; }
        (void)trapno;

        vec_fill(scr, SCR_SIZE, seed);
        for (uint32_t i = 0; i < npatch; i++) scr[patch[i * 3] | patch[i * 3 + 1] << 8] = patch[i * 3 + 2];
        memcpy(scr_pre, scr, SCR_SIZE);
        memset(code, 0xCC, CODE_SIZE);
        memcpy(code + (INSN_AT - CODE), bytes, len);

        cpu.reset();
        cpu.mem = &mem;
        memcpy(cpu.r, pre, 32);
        cpu.eip = pre[EIP_];
        cpu.eflags = pre[EFL_];
        if (hasfx) {
            uint8_t img[512] = {};
            memcpy(img, fx_pre, FX_REC);
            x86::fxrstor_image(cpu, img);
        }
        if (g_replay_engine) {
            // the reference interpreter supplies the undefined-result masks; then the engine runs it for real
            static uint8_t save[SCR_SIZE];
            memcpy(save, scr, SCR_SIZE);
            x86::Cpu ref = cpu;
            x86::step(ref);
            memcpy(scr, save, SCR_SIZE);
            g_replay_engine(cpu);
            cpu.undef_flags = ref.undef_flags;
            cpu.undef_regs = ref.undef_regs;
            cpu.undef_mem = ref.undef_mem;
            cpu.undef_fsw = ref.undef_fsw;
            cpu.approx_st = ref.approx_st;
            cpu.undef_st = ref.undef_st;
            cpu.approx_xmm = ref.approx_xmm;
        } else {
            x86::step(cpu);
        }

        FormStat &st = stats[form & 1023];
        st.run++;
        res.run++;
        if (!st.key[0]) {
            x86::Insn in;
            x86::decode(bytes, len, in);
            snprintf(st.key, sizeof st.key, "%s", x86::op_name(in));
        }
        if (cpu.fault == x86::Fault::UNIMPL) { st.unimpl++; res.unimpl++; continue; }

        // compare
        char why[240] = "";
        if (!fault_matches(vf, cpu.fault)) {
            snprintf(why, sizeof why, "fault native=%u ours=%s", vf, fault_name(cpu.fault));
        } else {
            static const char *const rn[10] = {"eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi", "eip", "efl"};
            for (int i = 0; i < 9 && !why[0]; i++) {
                if (i < 8 && (cpu.undef_regs >> i) & 1) continue;
                uint32_t ours = i < 8 ? cpu.r[i] : cpu.eip;
                if (ours != post[i]) snprintf(why, sizeof why, "%s native=%08x ours=%08x", rn[i], post[i], ours);
            }
            const uint32_t fmask = (F_CF | F_PF | F_AF | F_ZF | F_SF | F_OF | F_DF | x86::F_NT | F_AC | x86::F_ID) & ~cpu.undef_flags;
            if (!why[0] && ((cpu.eflags ^ post[EFL_]) & fmask))
                snprintf(why, sizeof why, "eflags native=%08x ours=%08x diff=%03x", post[EFL_], cpu.eflags,
                         (cpu.eflags ^ post[EFL_]) & fmask);
            if (!why[0] && hasfx) {
                uint8_t img[512];
                x86::fxsave_image(cpu, img);
                cmp_fx(fx_post, img, cpu, why, sizeof why);
            }
            if (!why[0] && vf == VF_NONE && !cpu.undef_mem) {
                // memory: every native change present, and nothing else changed
                uint32_t ours_changed = 0;
                for (uint32_t i = 0; i < SCR_SIZE; i++) ours_changed += scr[i] != scr_pre[i];
                for (uint32_t i = 0; i < ndiff && !why[0]; i++) {
                    uint32_t off = diff[i * 3] | diff[i * 3 + 1] << 8;
                    if (scr[off] != diff[i * 3 + 2])
                        snprintf(why, sizeof why, "mem[%05x] native=%02x ours=%02x", SCR + off, diff[i * 3 + 2], scr[off]);
                }
                if (!why[0] && ours_changed != ndiff)
                    snprintf(why, sizeof why, "mem: native changed %u bytes, ours %u", ndiff, ours_changed);
            }
        }
        if (!why[0]) { st.pass++; res.pass++; continue; }
        st.fail++;
        res.fail++;
        if (!st.first[0] || logged < max_fail_logs) {
            char hex[48] = "";
            for (uint32_t i = 0; i < len && i < 15; i++) snprintf(hex + i * 3, 4, "%02x ", bytes[i]);
            char extra[200] = "";
            if (hasfx) {
                x86::Insn in;
                x86::decode(bytes, len, in);
                const uint8_t *s0 = fx_pre + 32, *s1 = fx_pre + 48;
                int n = snprintf(extra, sizeof extra, " | cw=%04x sw=%04x tag=%02x st0=%04x:%08x%08x st1=%04x:%08x%08x",
                                 x86::ld16(fx_pre), x86::ld16(fx_pre + 2), fx_pre[4], x86::ld16(s0 + 8), x86::ld32(s0 + 4),
                                 x86::ld32(s0), x86::ld16(s1 + 8), x86::ld32(s1 + 4), x86::ld32(s1));
                if (in.mod != 3) {
                    uint32_t a = (uint32_t)in.disp + (in.base >= 0 ? pre[in.base] : 0) + (in.index >= 0 ? pre[in.index] * in.scale : 0);
                    if (a - SCR < SCR_SIZE - 10) {
                        n += snprintf(extra + n, sizeof extra - n, " m=");
                        for (int b = 9; b >= 0; b--) n += snprintf(extra + n, sizeof extra - n, "%02x", scr_pre[a - SCR + b]);
                    }
                }
            }
            snprintf(line, sizeof line, "FAIL form %u %s [%s] %s | pre eax=%08x ecx=%08x edx=%08x ebx=%08x esp=%08x efl=%08x%s",
                     form, st.key, hex, why, pre[0], pre[1], pre[2], pre[3], pre[4], pre[9], extra);
            if (!st.first[0]) snprintf(st.first, sizeof st.first, "%s", line);
            if (logged < max_fail_logs) { log(line); logged++; }
        }
    }

    for (int f = 0; f < 1024; f++) {
        FormStat &st = stats[f];
        if (!st.run || (!st.fail && !st.unimpl)) continue;
        snprintf(line, sizeof line, "form %3d %-10s run %5u pass %5u fail %5u unimpl %5u", f, st.key, st.run, st.pass,
                 st.fail, st.unimpl);
        log(line);
        res.forms_failing += st.fail ? 1 : 0;
        if (st.fail) log(st.first);
    }
    snprintf(line, sizeof line, "REPLAY run %u pass %u fail %u unimpl %u (forms failing %u)", res.run, res.pass, res.fail,
             res.unimpl, res.forms_failing);
    log(line);
    return res;
}
