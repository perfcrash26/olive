// Function discovery (discover.h). Two steps per function: walk its instructions from the entry along every path
// (scan), then cut the instructions into basic blocks at branch targets and after branches.
#include "jit/funit/discover.h"

#include "cpu/x86_decode.h"

namespace x86 {
namespace funit {

namespace {

enum Kind { PLAIN, COND, JMP, CALL, ICALL, IJMP, RET, STOP };

struct Ins {
    uint32_t len = 0;
    Kind kind = PLAIN;
    uint32_t target = 0;  // COND / JMP / CALL: the branch target
};

const uint32_t MAX_INSNS = 20000;  // per function: a walk this long is data decoded as code
const uint32_t MAX_TABLE = 1024;   // switch table entries read at most

// decode at addr with as many bytes as the code view gives (sections can end closer than 15 bytes)
bool decode_at(const CodeBytes &code, uint32_t addr, Insn &in)
{
    static const uint32_t sizes[] = {15, 8, 4, 2, 1};
    for (uint32_t n : sizes)
        if (const uint8_t *p = code(addr, n)) return decode(p, n, in) == DecodeResult::OK;
    return false;
}

Ins classify(const Insn &in, uint32_t addr)
{
    Ins r;
    r.len = in.len;
    const uint32_t next = addr + in.len;
    const uint32_t rel = in.imm_size == 1 ? (uint32_t)(int32_t)(int8_t)in.imm
                       : in.imm_size == 2 ? (uint32_t)(int32_t)(int16_t)in.imm : in.imm;
    const unsigned op = in.op;
    const bool ctl = (op >= 0x70 && op <= 0x7F) || (op >= 0x180 && op <= 0x18F) || (op >= 0xE0 && op <= 0xE3) || op == 0xE8 || op == 0xE9 ||
                     op == 0xEB || op == 0xC2 || op == 0xC3 || (op == 0xFF && in.has_modrm && in.reg >= 2 && in.reg <= 5);
    if (ctl && in.opsize != 4) { r.kind = STOP; return r; }  // 66: eip wraps to 16 bits (the interpreter decides)
    if ((op >= 0x70 && op <= 0x7F) || (op >= 0x180 && op <= 0x18F) || (op >= 0xE0 && op <= 0xE3))
        r.kind = COND, r.target = next + rel;  // jcc, loop / loope / loopne, jcxz
    else if (op == 0xE9 || op == 0xEB) r.kind = JMP, r.target = next + rel;
    else if (op == 0xE8) r.kind = CALL, r.target = next + rel;
    else if (op == 0xFF && in.has_modrm && (in.reg == 2 || in.reg == 3)) r.kind = ICALL;
    else if (op == 0xFF && in.has_modrm && (in.reg == 4 || in.reg == 5)) r.kind = IJMP;
    else if (op == 0xC3 || op == 0xC2 || op == 0xCB || op == 0xCA || op == 0xCF) r.kind = RET;
    else if (op == 0xCC || op == 0xF4 || op == 0x10B) r.kind = STOP;  // int3, hlt, ud2
    return r;
}

// jmp [table + index*4] (no base register): the switch targets, read from the table while they point at code
std::vector<uint32_t> switch_targets(const CodeBytes &code, const Insn &in, uint32_t jmp_addr)
{
    std::vector<uint32_t> t;
    if (!(in.mod == 0 && in.rm == 4 && in.base == -1 && in.index >= 0 && in.scale == 4)) return t;
    const uint32_t table = (uint32_t)in.disp;
    for (uint32_t i = 0; i < MAX_TABLE; i++) {
        const uint8_t *p = code(table + i * 4, 4);
        if (!p) break;
        const uint32_t v = p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24;
        // a target far from the jmp, or not code, ends the table (switch tables sit next to their function)
        const uint32_t dist = v > jmp_addr ? v - jmp_addr : jmp_addr - v;
        if (dist > 0x10000 || !code(v, 1)) break;
        t.push_back(v);
    }
    return t;
}

bool ends_block(Kind k) { return k == COND || k == JMP || k == IJMP || k == RET || k == STOP; }

}  // namespace

void FunctionMap::scan(const CodeBytes &code, uint32_t entry, Function &f, std::set<uint32_t> *new_calls)
{
    f = Function();
    f.entry = entry;
    std::map<uint32_t, Ins> insns;
    std::map<uint32_t, std::vector<uint32_t>> tables;  // jmp address -> switch targets
    std::set<uint32_t> leaders = {entry}, calls;
    std::vector<uint32_t> work = {entry};

    // 1. walk every path from the entry
    while (!work.empty() && !f.truncated) {
        uint32_t a = work.back();
        work.pop_back();
        for (;;) {
            if (insns.count(a)) break;  // reached code already walked
            auto prev = insns.lower_bound(a);
            if (prev != insns.begin() && (--prev)->first + prev->second.len > a) { f.truncated = true, f.trunc_at = a; break; }
            Insn in;
            if (!decode_at(code, a, in) || insns.size() >= MAX_INSNS) { f.truncated = true, f.trunc_at = a | 0x80000000u; break; }
            const Ins ins = classify(in, a);
            insns[a] = ins;
            const uint32_t next = a + ins.len;
            if (ins.kind == COND) {
                if (code(ins.target, 1)) leaders.insert(ins.target), work.push_back(ins.target);
                leaders.insert(next);
            } else if (ins.kind == JMP) {
                if (ins.target != entry && entries_.count(ins.target)) f.tail_calls++;
                else if (code(ins.target, 1)) leaders.insert(ins.target), work.push_back(ins.target);
                break;
            } else if (ins.kind == CALL) {
                if (code(ins.target, 1)) {
                    calls.insert(ins.target);
                    if (new_calls && !entries_.count(ins.target)) new_calls->insert(ins.target);
                }
            } else if (ins.kind == ICALL) {
                f.indirect_calls++;
            } else if (ins.kind == IJMP) {
                std::vector<uint32_t> t = switch_targets(code, in, a);
                if (t.empty()) f.indirect_jumps++;
                else {
                    f.switch_tables++;
                    for (uint32_t x : t) leaders.insert(x), work.push_back(x);
                    tables[a] = t;
                }
                break;
            } else if (ins.kind == RET || ins.kind == STOP) {
                if (ins.kind == RET) f.rets++;
                break;
            }
            a = next;
        }
    }

    // 2. basic blocks: a new block at a leader, after a gap, or after a branch
    Block cur;
    uint32_t prev_end = 0;
    Kind prev_kind = PLAIN;
    auto close = [&]() {
        if (cur.ninsn) f.blocks.push_back(cur);
        cur = Block();
    };
    for (auto &kv : insns) {
        const uint32_t a = kv.first;
        const Ins &ins = kv.second;
        if (cur.ninsn && (leaders.count(a) || a != prev_end || ends_block(prev_kind))) {
            if (!ends_block(prev_kind) && a == prev_end) cur.succ.push_back(a);  // fall through into a leader
            close();
        }
        if (!cur.ninsn) cur.start = a;
        cur.end = a + ins.len, cur.ninsn++;
        f.ninsn++, f.bytes += ins.len;
        if (ins.kind == COND) {
            if (insns.count(ins.target)) cur.succ.push_back(ins.target);
            cur.succ.push_back(cur.end);
        } else if (ins.kind == JMP && insns.count(ins.target)) {
            cur.succ.push_back(ins.target);
        } else if (ins.kind == IJMP && tables.count(a)) {
            for (uint32_t x : tables[a]) cur.succ.push_back(x);
        }
        prev_end = cur.end, prev_kind = ins.kind;
    }
    close();
    for (const Block &b : f.blocks)
        for (uint32_t s : b.succ)
            if (s <= b.start) f.back_edges++;
    f.calls.assign(calls.begin(), calls.end());
}

void FunctionMap::build(const CodeBytes &code, const std::vector<uint32_t> &seeds)
{
    entries_.clear(), fns_.clear(), blocks_.clear();
    for (uint32_t s : seeds)
        if (code(s, 1)) entries_.insert(s);

    // 1. the closure of entries: every direct call target of a discovered function is an entry too
    std::vector<uint32_t> work(entries_.begin(), entries_.end());
    while (!work.empty()) {
        const uint32_t e = work.back();
        work.pop_back();
        std::set<uint32_t> found;
        Function f;
        scan(code, e, f, &found);
        for (uint32_t c : found)
            if (entries_.insert(c).second) work.push_back(c);
    }
    // 2. every function again, now that all entries are known (a jmp to any entry is a tail call)
    for (uint32_t e : entries_) scan(code, e, fns_[e], nullptr);

    for (auto &kv : fns_)  // entries ascend: a shared block keeps the lowest entry as its owner
        for (const Block &b : kv.second.blocks) blocks_.emplace(b.start, std::make_pair(b.end, kv.first));
}

uint32_t FunctionMap::owner(uint32_t addr) const
{
    auto it = blocks_.upper_bound(addr);
    for (int i = 0; i < 8 && it != blocks_.begin(); i++) {  // a few back: overlapping blocks of other functions
        --it;
        if (addr < it->second.first) return it->second.second;
    }
    return 0;
}

}  // namespace funit
}  // namespace x86
