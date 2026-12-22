#!/usr/bin/env python3
# The Bink 1 IDCTs (8x8 inverse DCT of dequantised coefficients; src/hle/bink_idct.cpp) transliterated from their
# guest code into C++: every instruction one statement, so the native leaves the registers, the stack frame and the
# pixels as the guest does. Reads objdump's Intel listing of the function (one build; the code is the same in every
# build but for the add variant's table address at +0x1d, a parameter here) and writes the body that
# src/hle/bink_idct.cpp includes:
#   objdump -D -b binary -m i386 -M intel --adjust-vma=0 fn.bin | tools/bink-idct-gen.py add > src/hle/bink_idct_body.inc
#   objdump ... put.bin | tools/bink-idct-gen.py put > src/hle/bink_idct_put_body.inc
# add: stdcall (destination, pitch, coefficients, quantiser index, prediction), the result added to the prediction;
# put: eax = coefficients, edx = the dequant row, [esp + 4] destination, [esp + 8] pitch, the result stored.
# fn.bin: the function's bytes through its ret. Fails on any instruction form it does not know.
import re
import sys

R32 = ["eax", "ecx", "edx", "ebx", "esp", "ebp", "esi", "edi"]
R16 = {r[1:]: r for r in R32}
R8 = {"al": "eax", "cl": "ecx", "dl": "edx", "bl": "ebx"}
# memory by base register and phase: S = the stack frame (host words), C = coefficients (int16), T = the dequant
# table (dwords), P = the prediction (bytes), D = the destination rows (bytes, row dr)
V = sys.argv[1] if len(sys.argv) > 1 else "add"
# length, the column pass, the row pass (offsets), the frame past esp0, the row pass's stack pointer, ret's pop
LEN, COL, ROW, ARGS, ROW_STACK, RET = {
    "add": (0x7a4, (0x31, 0x20e), (0x230, 0x797), 0x18, "esi", 0x14),
    "put": (0x6ab, (0x20, 0x1fd), (0x210, 0x6a0), 0xc, "ecx", 0),
}[V]

ins = []
for line in sys.stdin:
    m = re.match(r"\s*([0-9a-f]+):\t([0-9a-f ]+)\t(\S+)\s*(.*)$", line)
    if not m:
        continue
    a, op, args = int(m.group(1), 16), m.group(3), m.group(4).strip()
    ins.append((a, op, [x.strip() for x in re.split(r",(?![^\[]*\])", args)] if args else []))
ins = [i for i in ins if i[0] < LEN and i[1] != "nop"]
targets = {int(i[2][0], 16) for i in ins if i[1] in ("jne", "jmp")}

out = []
esp = 0  # esp - esp0 (static)


def phase(a):
    return "col" if COL[0] <= a < COL[1] else "row" if ROW[0] <= a < ROW[1] else "fix"


def ea(m, a):
    m = m.strip("[]")
    base, idx, sc, disp = None, None, 1, 0
    for t in re.findall(r"[+-]?[^+-]+", m):
        sign = -1 if t.startswith("-") else 1
        t = t.lstrip("+-")
        if "*" in t:
            idx, s = t.split("*")
            sc = int(s)
        elif t in R32:
            base = t
        else:
            disp += sign * int(t, 16)
    return base, idx, sc, disp


def addr_expr(base, idx, sc, disp):
    e = []
    if base:
        e.append("(%s)" % ("esp0 + %d" % (esp) if base == "esp" else base))
    if idx:
        e.append("%s * %d" % (idx, sc) if sc != 1 else idx)
    e.append("%du" % (disp & 0xFFFFFFFF))
    return "(uint32_t)(" + " + ".join(e) + ")"


def mem(m, a, size, write=None):
    base, idx, sc, disp = ea(m, a)
    ph = phase(a)
    if idx:
        raise SystemExit("index in a memory operand at %x" % a)
    if base == "esp":
        o = esp + disp - FRAME_LO
        assert o % 4 == 0 and 0 <= o < FRAME_LEN and (size == 4 or (size == 2 and not write)), hex(a)
        if size == 2:
            return "(S[%d] & 0xFFFF)" % (o // 4)
        ref = "S[%d]" % (o // 4)
    elif (ph == "col" and base == "ecx") or (ph == "row" and base == ROW_STACK):
        assert size == 4, hex(a)
        ref = "S[(%s - esp0 + %d) >> 2]" % (addr_expr(base, None, 1, disp), -FRAME_LO)
    elif ph == "col" and base == "ebx" and size == 2 and not write:
        return "(uint32_t)(int32_t)(int16_t)ld16(C + (uint32_t)(ebx + %du - c0))" % (disp & 0xFFFFFFFF)
    elif ph == "col" and base == "edx" and size == 4 and not write:
        return "ld32(T + (uint32_t)(edx + %du - t0))" % (disp & 0xFFFFFFFF)
    elif V == "add" and ph == "row" and base == "ecx" and size == 1 and not write:
        return "(uint32_t)P[(uint32_t)(ecx + %du - p0)]" % (disp & 0xFFFFFFFF)
    elif ph == "row" and base == "eax" and size == 1 and write:
        assert 0 <= disp < 8, hex(a)
        return "D[dr][%d] = (uint8_t)(%s)" % (disp, write)
    else:
        raise SystemExit("memory operand %s at %x (%s)" % (m, a, ph))
    return ref + (" = %s" % write if write else "")


FRAME_LO = -0x13c  # esp0 - 0x13c (after the sub and the 4 pushes) ..
FRAME_LEN = 0x13c + ARGS  # .. esp0 + ARGS (return address, arguments)


def src(x, a, size=4):
    x = x.strip()
    if x in R32:
        return x
    if x in R16:
        return "(%s & 0xFFFF)" % R16[x]
    if x in R8:
        return "(%s & 0xFF)" % R8[x]
    if x == "q":
        return x
    if "PTR" in x:
        sz = {"DWORD": 4, "WORD": 2, "BYTE": 1}[x.split()[0]]
        return mem(x.split("PTR")[1].strip(), a, sz)
    return "%du" % (int(x, 16) & 0xFFFFFFFF)


def dst_set(x, val, a):
    if x in R32:
        return "%s = (uint32_t)(%s);" % (x, val)
    if x in R16:
        r = R16[x]
        return "%s = (%s & 0xFFFF0000u) | ((uint32_t)(%s) & 0xFFFF);" % (r, r, val)
    if x in R8:
        r = R8[x]
        return "%s = (%s & 0xFFFFFF00u) | ((uint32_t)(%s) & 0xFF);" % (r, r, val)
    if "PTR" in x:
        sz = {"DWORD": 4, "WORD": 2, "BYTE": 1}[x.split()[0]]
        return mem(x.split("PTR")[1].strip(), a, sz, write=val) + ";"
    raise SystemExit("destination %s at %x" % (x, a))


blocks = []  # (label or None, [statements], instruction count)
cur = [None, [], 0]


def flush():
    global cur
    if cur[1] or cur[0] is not None:
        blocks.append(cur)
    cur = [None, [], 0]


for a, op, ar in ins:
    if a in targets:
        flush()
        cur[0] = a
    st = cur[1]
    cur[2] += 1
    if op == "mov":
        st.append(dst_set(ar[0], src(ar[1], a), a))
    elif op == "movsx":
        st.append(dst_set(ar[0], "(int32_t)(int16_t)%s" % src(ar[1], a), a))
    elif op == "lea":
        if ar[0] == "esp":
            assert ar[1] == "[esp+0x0]"
            continue
        base, idx, sc, disp = ea(ar[1], a)
        st.append(dst_set(ar[0], addr_expr(base, idx, sc, disp), a))
    elif op in ("add", "sub", "or", "xor"):
        if ar[0] == "esp":
            esp += int(ar[1], 16) if op == "add" else -int(ar[1], 16)
            continue
        o = {"add": "+", "sub": "-", "or": "|", "xor": "^"}[op]
        if V == "add" and a == 0x1b:  # add edx, <the dequant tables>: the build's address (+0x1d), a parameter
            assert op == "add" and ar[0] == "edx"
            ar = [ar[0], "q"]
        st.append(dst_set(ar[0], "%s %s %s" % (src(ar[0], a), o, src(ar[1], a)), a))
        if phase(a) == "row" and ar[0] == "eax" and op == "add":
            st.append("dr++;")
    elif op == "imul":
        if len(ar) == 3:
            st.append(dst_set(ar[0], "(uint32_t)%s * (uint32_t)%s" % (src(ar[1], a), src(ar[2], a)), a))
        else:
            st.append(dst_set(ar[0], "(uint32_t)%s * (uint32_t)%s" % (src(ar[0], a), src(ar[1], a)), a))
    elif op == "sar":
        st.append(dst_set(ar[0], "(int32_t)%s >> %d" % (src(ar[0], a), int(ar[1], 16)), a))
    elif op == "shl":
        st.append(dst_set(ar[0], "%s << %d" % (src(ar[0], a), int(ar[1], 16)), a))
    elif op in ("inc", "dec"):
        st.append(dst_set(ar[0], "%s %s 1" % (src(ar[0], a), "+" if op == "inc" else "-"), a))
        if op == "dec":
            st.append("zf = %s == 0;" % ar[0])
    elif op == "test":
        assert ar[0] == ar[1] and ar[0] in R16
        st.append("zf = (%s & 0xFFFF) == 0;" % R16[ar[0]])
    elif op == "push":
        esp -= 4
        st.append("S[%d] = %s;" % ((esp - FRAME_LO) // 4, ar[0]))
    elif op == "pop":
        st.append("%s = S[%d];" % (ar[0], (esp - FRAME_LO) // 4))
        esp += 4
    elif op == "jne":
        st.append("if (!zf) goto L%x;" % int(ar[0], 16))
        flush()
    elif op == "jmp":
        st.append("goto L%x;" % int(ar[0], 16))
        flush()
    elif op == "ret":
        assert esp == 0 and ar == (["0x%x" % RET] if RET else [])
        st.append("goto done;")
        flush()
    else:
        raise SystemExit("instruction %s at %x" % (op, a))
flush()

print("// generated by tools/bink-idct-gen.py from the guest code (src/hle/bink_idct.cpp includes it): do not edit")
for lab, st, n in blocks:
    if lab is not None:
        print("L%x:" % lab)
    print("    n += %d;" % n)
    for s in st:
        print("    " + s)
