// Whole-Cpu comparison for the PPC tests and the routine harnesses: field by field (the F80 registers have padding).
#pragma once
#include <stdio.h>
#include <string.h>

#include "cpu/x86_cpu.h"

static inline bool fpu_eq(const x86::Fpu &a, const x86::Fpu &b, char *why, size_t n)
{
    for (int i = 0; i < 8; i++)
        if (a.st[i].sig != b.st[i].sig || a.st[i].se != b.st[i].se) {
            snprintf(why, n, "st phys %d %04x:%016llx / %04x:%016llx", i, a.st[i].se, (unsigned long long)a.st[i].sig,
                     b.st[i].se, (unsigned long long)b.st[i].sig);
            return false;
        }
    if (a.cw != b.cw || a.sw != b.sw || a.top != b.top || a.empty != b.empty) {
        snprintf(why, n, "cw %04x/%04x sw %04x/%04x top %u/%u empty %02x/%02x", a.cw, b.cw, a.sw, b.sw, a.top, b.top,
                 a.empty, b.empty);
        return false;
    }
    if (a.fop != b.fop || a.fcs != b.fcs || a.fds != b.fds || a.fip != b.fip || a.fdp != b.fdp) {
        snprintf(why, n, "fop %03x/%03x fip %08x/%08x fdp %08x/%08x fcs %x/%x fds %x/%x", a.fop, b.fop, a.fip, b.fip,
                 a.fdp, b.fdp, a.fcs, b.fcs, a.fds, b.fds);
        return false;
    }
    return true;
}

// the architectural state: eip, fault, GPRs, EFLAGS (fold lazy records first), the FPU, SSE
static inline bool cpu_state_eq(const x86::Cpu &a, const x86::Cpu &b, char *why, size_t n)
{
    if (a.eip != b.eip || a.fault != b.fault) return snprintf(why, n, "eip %08x/%08x fault %d/%d", a.eip, b.eip, (int)a.fault, (int)b.fault), false;
    for (int q = 0; q < 8; q++)
        if (a.r[q] != b.r[q]) return snprintf(why, n, "r%d %08x/%08x", q, a.r[q], b.r[q]), false;
    if (a.eflags != b.eflags) return snprintf(why, n, "eflags %08x/%08x", a.eflags, b.eflags), false;
    if (!fpu_eq(a.fpu, b.fpu, why, n)) return false;
    if (memcmp(a.xmm, b.xmm, sizeof a.xmm) || a.mxcsr != b.mxcsr) return snprintf(why, n, "xmm / mxcsr %08x/%08x", a.mxcsr, b.mxcsr), false;
    return true;
}

// an engine's state a against the interpreter's: as cpu_state_eq, without what the hardware leaves open (flags the
// interpreter marks undefined, SSE lanes holding an approximate result). The first difference goes to why
static inline bool cpu_state_matches(const x86::Cpu &a, const x86::Cpu &interp, char *why, size_t n)
{
    x86::Cpu b = interp;
    b.eflags = (b.eflags & ~interp.undef_flags) | (a.eflags & interp.undef_flags);
    for (int q = 0; q < 32; q++)
        if ((interp.approx_xmm >> q) & 1) b.xmm[q >> 2][q & 3] = a.xmm[q >> 2][q & 3];
    for (int q = 0; q < 32; q++)
        if (a.xmm[q >> 2][q & 3] != b.xmm[q >> 2][q & 3])
            return snprintf(why, n, "xmm%d[%d] %08x/%08x", q >> 2, q & 3, (unsigned)a.xmm[q >> 2][q & 3], (unsigned)b.xmm[q >> 2][q & 3]), false;
    return cpu_state_eq(a, b, why, n);
}
