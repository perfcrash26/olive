// Emits every instruction form the JIT uses, next to the GNU as spelling; tests/ppc/run.sh assembles the text
// and compares the words.
#include <stdio.h>

#include "jit/ppc_asm.h"

namespace x86 { namespace jit { uint32_t *g_emit; bool g_range_error; } }
using namespace x86::jit;
static uint32_t buf[64];

#define E(text, ...)                                    \
    do {                                                \
        g_emit = buf;                                   \
        __VA_ARGS__;                                    \
        for (uint32_t *p = buf; p < g_emit; p++) printf("%08x %s\n", *p, text); \
    } while (0)

int main()
{
    E("addi 3,4,-5", ppc_addi(3, 4, (u32)-5));
    E("addis 12,22,-8192", ppc_addis(12, 22, 0xE000));
    E("ori 3,4,0x1234", ppc_ori(3, 4, 0x1234));
    E("or 22,14,14", ppc_orx(22, 14, 14, 0));
    E("add 24,14,15", ppc_addx(24, 14, 15, 0, 0));
    E("subf 26,25,23", ppc_subfx(26, 25, 23, 0, 0));
    E("and 26,14,25", ppc_andx(26, 14, 25, 0));
    E("xor 26,14,25", ppc_xorx(26, 14, 25, 0));
    E("nor 26,23,23", ppc_norx(26, 23, 23, 0));
    E("andc 9,7,12", ppc_andcx(9, 7, 12, 0));
    E("eqv 10,7,3", ppc_eqvx(10, 7, 3, 0));
    E("xori 9,9,0x7fff", ppc_xori(9, 9, 0x7FFF));
    E("neg 26,23", ppc_negx(26, 23, 0, 0));
    E("mullw 26,23,25", ppc_mullwx(26, 23, 25, 0, 0));
    E("mulhw 3,23,25", ppc_mulhwx(3, 23, 25, 0));
    E("mulli 3,3,2049", ppc_mulli(3, 3, 2049));
    E("slw 26,23,25", ppc_slwx(26, 23, 25, 0));
    E("srw 26,23,25", ppc_srwx(26, 23, 25, 0));
    E("sraw 26,23,25", ppc_srawx(26, 23, 25, 0));
    E("srawi 16,14,31", ppc_srawix(16, 14, 31, 0));
    E("extsb 3,3", ppc_extsbx(3, 3, 0));
    E("extsh 3,3", ppc_extshx(3, 3, 0));
    E("rlwinm. 0,22,0,1,5", ppc_rlwinmx(0, 22, 0, 1, 5, 1));
    E("rlwinm 12,22,0,6,31", ppc_rlwinmx(12, 22, 0, 6, 31, 0));
    E("rlwinm 0,12,20,12,31", ppc_rlwinmx(0, 12, 20, 12, 31, 0));
    E("rlwimi 14,23,8,16,23", ppc_rlwimix(14, 23, 8, 16, 23, 0));
    E("lwz 14,4(31)", ppc_lwz(14, 31, 4));
    E("stw 14,-8(31)", ppc_stw(14, 31, (u32)-8));
    E("lbz 0,100(31)", ppc_lbz(0, 31, 100));
    E("lwbrx 23,29,12", ppc_lwbrx(23, 29, 12));
    E("lhbrx 23,29,12", ppc_lhbrx(23, 29, 12));
    E("lbzx 23,29,12", ppc_lbzx(23, 29, 12));
    E("lwzx 0,7,10", ppc_lwzx(0, 7, 10));
    E("stwx 0,5,10", ppc_stwx(0, 5, 10));
    E("stwbrx 26,29,12", ppc_stwbrx(26, 29, 12));
    E("sthbrx 26,29,12", ppc_sthbrx(26, 29, 12));
    E("stbx 26,29,12", ppc_stbx(26, 29, 12));
    E("cmpw 0,3,4", ppc_cmp(0, 3, 4, 0));
    E("cmplw 0,3,4", ppc_cmpl(0, 3, 4, 0));
    E("cmpwi 7,3,0", ppc_cmpi(7, 3, 0, 0));
    E("cmplwi 0,30,64", ppc_cmpli(0, 30, 64, 0));
    E("mtctr 12", mtctr(12));
    E("mflr 0", mflr(0));
    E("mtlr 0", mtlr(0));
    E("bctrl", bctrl());
    E("bctr", bctr());
    E("blr", blr());
    E("stwu 1,-112(1)", ppc_stwu(1, 1, (u32)-112));
    E("stmw 14,32(1)", ppc_stmw(14, 1, 32));
    E("lmw 14,32(1)", ppc_lmw(14, 1, 32));
    E("bne 0,.+8", { uint32_t *p = bc_fwd(BO_FALSE, CR_EQ); ppc_ori(0, 0, 0); bind(p); g_emit--; });
    E("beq 7,.+12", { uint32_t *p = bc_fwd(BO_TRUE, 4 * 7 + CR_EQ); g_emit += 2; bind(p); g_emit -= 2; });
    E("b .+16", { uint32_t *p = b_fwd(); g_emit += 3; bind(p); g_emit -= 3; });
    E("b .-8", { g_emit += 2; uint32_t *t = buf; uint32_t *p = b_fwd(); patch(p, t); buf[0] = *p; g_emit = buf + 1; });
    E("lfs 1,8(1)", ppc_lfs(1, 1, 8));
    E("stfs 3,16(1)", ppc_stfs(3, 1, 16));
    E("stfd 0,16(1)", ppc_stfd(0, 1, 16));
    E("fadds 3,1,2", ppc_faddsx(3, 1, 2, 0));
    E("fsubs 3,1,2", ppc_fsubsx(3, 1, 2, 0));
    E("fmuls 3,1,2", ppc_fmulsx(3, 1, 2, 0));
    E("fdivs 3,1,2", ppc_fdivsx(3, 1, 2, 0));
    E("mffs 0", ppc_mffsx(0, 0));
    E("mtfsb0 6", ppc_mtfsb0x(6, 0));
    E("mfcr 3", ppc_mfcr(3));
    E("cntlzw 3,23", ppc_cntlzwx(3, 23, 0));
    E("subfic 14,3,31", ppc_subfic(14, 3, 31));
    E("divwu 26,14,23", ppc_divwux(26, 14, 23, 0, 0));
    E("divw 26,14,23", ppc_divwx(26, 14, 23, 0, 0));
    E("mulhwu 24,14,23", ppc_mulhwux(24, 14, 23, 0));
    E("lwzx 4,4,3", ppc_lwzx(4, 4, 3));
    E("andi. 0,22,15", ppc_andi(0, 22, 15));
    E("addic. 30,30,-11", ppc_addic(30, 30, (u32)-11, 1));
    E("fmsub 4,1,2,3", ppc_fmsubx(4, 1, 3, 2, 0));
    E("fnmsub 4,3,2,1", ppc_fnmsubx(4, 3, 1, 2, 0));
    E("fmul 3,1,2", ppc_fmulx(3, 1, 2, 0));
    E("fneg 2,2", ppc_fnegx(2, 2, 0));
    E("fadd 3,1,2", ppc_faddx(3, 1, 2, 0));
    E("fsub 5,3,1", ppc_fsubx(5, 3, 1, 0));
    E("fdiv 3,1,2", ppc_fdivx(3, 1, 2, 0));
    E("lfd 1,0(27)", ppc_lfd(1, 27, 0));
    return 0;
}
