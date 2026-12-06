// Compiler: stubs, flag liveness across blocks (FlagScan), compiling a block
#include "jit/jit_internal.h"

namespace x86 {
namespace jit {

// one ordinary item (not a run, not the block's final branch), after the main loop's flags-record handling: its code,
// or the interpreter; a store that hit this block leaves after it. Shared with block runs (comp_x87_block.cpp).
void Compiler::emit_item(const Item &it)
{
    const bool pend_before = pend;
    uint32_t *const w0 = g_emit;  // body words per x86 opcode (stats.op_words)
    if (emit(it)) {
        j.stats.insns++;
        // a consumer used the record from registers: store it only if somebody reads the flags later
        if (pend_keep) {
            // a plain store kept the record (store_flags): it stays pending for a later consumer
        } else if (pend && pend_before && !(it.live_after & F_ARITH)) drop_rec();
        else if (pend && pend_before) flush_rec();
        if (store_in_insn) {
            if (j.inval_move && item_stores == 1 && last_store_end == g_emit && last_store_def < deferred.size()) {
                deferred[last_store_def].inval_exit = true, j.stats.inval_moved++;  // its slow path leaves on invalidation
                Deferred &ld = deferred[last_store_def];
                if (ld.bare && ld.site == g_emit - 1 && ld.back == g_emit) {  // W5: nobody reads cr7: drop the compare
                    g_emit[-2] = g_emit[-1];
                    g_emit--;
                    ld.site--, ld.back--;
                }
            } else {  // a store overwrote this block: leave after the instruction
                stubs.push_back({Stub::INVAL_NEXT, bc_fwd(BO_FALSE, 4 * 7 + CR_EQ), cur_k, dirty, it.next, pend_snap()});
            }
        }
    } else {
        fallback(it);
    }
    j.stats.op_words[it.in.op & 0x1FF] += (uint64_t)(g_emit - w0), j.stats.op_n[it.in.op & 0x1FF]++;
}

// T3a API skips (native_api.h ApiSkipDesc): at an installed entry whose apiskip bit is set (code signature checked),
// compare the new value with what the state already holds; equal: return as the call would (ret N), charged a fixed
// instruction count; else the call runs. Counters per apiskip bit position in Jit::stats.api_calls / api_skips.
void Compiler::api_skip_check()
{
    const ApiSkipDesc *e = nullptr;
    size_t ei = 0;
    for (size_t i = 0; i < j.api_skip_table().size(); i++) {
        const ApiSkipDesc &x = j.api_skip_table()[i];
        if (x.eip == b->eip && (j.api_skip & x.bit) && !e) e = &x, ei = i;
    }
    if (!e) return;
    const uint8_t *h = c.mem->translate(e->eip, 16);
    if (!h || memcmp(h, e->sig, 16)) return;
    unsigned slot = 0;
    while (slot < API_SKIP_SLOTS - 1 && !((e->bit >> slot) & 1)) slot++;
    auto count = [&](uint32_t *ctr) {
        li32(R12, (uint32_t)(uintptr_t)ctr);
        ppc_lwz(R11, R12, 0);
        ppc_addi(R11, R11, 1);
        ppc_stw(R11, R12, 0);
    };
    count(&j.stats.api_calls[slot]);
    ea_hoist = false;
    std::vector<uint32_t *> body;  // to the call's own code
    const uint32_t pop = e->pop;
    if (e->kind == ApiSkipDesc::STATE_TABLE) {
        if (e->index_from == 0) {  // index = [esp + 4]
            ppc_addi(T0, get(4), 4);
            load(4, T0, T1);
        } else {  // index = ecx * 32 + edx
            rlwinm(T1, get(1), 5, 0, 26);
            ppc_addx(T1, T1, get(2), 0, 0);
        }
        ppc_cmpli(0, T1, (uint16_t)e->bound, 0);
        body.push_back(bc_fwd(BO_FALSE, CR_LT));
        ppc_addi(T0, get(4), (int16_t)e->value_arg);
        load(4, T0, T3);  // value
        rlwinm(T0, T1, 2, 0, 29);
        addi32(T0, T0, e->table);
        load(4, T0, T4);  // the library's copy
        ppc_cmp(0, T3, T4, 0);
        body.push_back(bc_fwd(BO_FALSE, CR_EQ));
        if (e->split) {  // charge below the split index, charge_hi from it
            ppc_cmpli(0, T1, (uint16_t)e->split, 0);
            li(T3, (int16_t)e->charge);
            uint32_t *lt = bc_fwd(BO_TRUE, CR_LT);
            li(T3, (int16_t)e->charge_hi);
            bind(lt);
        } else {
            li(T3, (int16_t)e->charge);
        }
    } else if (e->kind == ApiSkipDesc::DEVICE_FIELD) {  // value = [esp + value_arg] against [[table] + field]
        ppc_addi(T0, get(4), (int16_t)e->value_arg);
        load(4, T0, T1);
        li32(T0, e->table);
        load(4, T0, T3);  // the device
        ppc_addi(T0, T3, (int16_t)e->field);
        load(4, T0, T4);
        ppc_cmp(0, T1, T4, 0);
        body.push_back(bc_fwd(BO_FALSE, CR_EQ));
        li(T3, (int16_t)e->charge);
    } else if (e->kind == ApiSkipDesc::INPUTS_SAME) {
        // host pointers of the inputs (fixed guest addresses: the mapping does not change) and of the shadow copy
        std::vector<std::pair<const uint8_t *, uint32_t>> in;
        for (uint32_t k = 0; k < e->ranges_n; k++) {
            const uint8_t *p = c.mem->translate(e->ranges[k][0], e->ranges[k][1]);
            if (!p) return;  // (before anything is emitted that needs undoing: count() above only counts the call)
            in.push_back({p, e->ranges[k][1] / 4});
        }
        uint32_t *const sh = j.api_shadow(ei);
        ppc_addi(T0, get(4), (int16_t)e->value_arg);
        load(4, T0, T1);  // the argument
        li32(T2, (uint32_t)(uintptr_t)sh);
        ppc_cmpli(0, T1, 0, 0);
        uint32_t *zero = bc_fwd(BO_TRUE, CR_EQ);
        li(T0, 0);  // a nonzero argument: forget the copy, the call runs
        ppc_stw(T0, T2, 0);
        body.push_back(b_fwd());
        bind(zero);
        std::vector<uint32_t *> miss;
        ppc_lwz(T0, T2, 0);
        ppc_cmpli(0, T0, 1, 0);
        miss.push_back(bc_fwd(BO_FALSE, CR_EQ));
        uint32_t w = 1;
        for (auto &r : in) {
            li32(T3, (uint32_t)(uintptr_t)r.first);
            for (uint32_t q = 0; q < r.second; q++, w++) {
                ppc_lwz(T0, T3, (int16_t)(4 * q));
                ppc_lwz(T1, T2, (int16_t)(4 * w));
                ppc_cmp(0, T0, T1, 0);
                miss.push_back(bc_fwd(BO_FALSE, CR_EQ));
            }
        }
        li(T3, (int16_t)e->charge);
        uint32_t *hit = b_fwd();
        for (uint32_t *p : miss) bind(p);  // a miss: take the inputs, mark the copy valid, the call runs
        w = 1;
        for (auto &r : in) {
            li32(T3, (uint32_t)(uintptr_t)r.first);
            for (uint32_t q = 0; q < r.second; q++, w++) {
                ppc_lwz(T0, T3, (int16_t)(4 * q));
                ppc_stw(T0, T2, (int16_t)(4 * w));
            }
        }
        li(T0, 1);
        ppc_stw(T0, T2, 0);
        body.push_back(b_fwd());
        bind(hit);
    } else {  // ALWAYS: ceiling, timing only
        li(T3, (int16_t)e->charge);
    }
    // only when the charge fits the slice (budget left before this block: RBUDGET + ninsn), as a native's count does
    addi32(T4, RBUDGET, (int32_t)b->ninsn);
    ppc_cmp(0, T3, T4, 0);
    body.push_back(bc_fwd(BO_TRUE, CR_GT));
    count(&j.stats.api_skips[slot]);
    // charged: the entry check already took this block's count; put it back and take the call's instead
    addi32(RBUDGET, RBUDGET, (int32_t)b->ninsn);
    ppc_subfx(RBUDGET, T3, RBUDGET, 0, 0);
    // ret N
    const u32 sp = get(4);
    load(4, sp, T1);
    addi32(def(4), sp, 4 + (int32_t)pop);  // the return address and the stdcall arguments
    flush();
    dynamic_exit_reg(T1);
    for (uint32_t *p : body) bind(p);
}

void Compiler::emit_stubs()
{
    // identical stubs (same kind, instruction, dirty registers, eip) are emitted once: every branch to one of them
    // binds to the first (blocks with several accesses per instruction had a stub per access)
    std::vector<bool> emitted(stubs.size());
    for (size_t i = 0; i < stubs.size(); i++) {
        if (emitted[i]) continue;
        const auto &s = stubs[i];
        for (size_t q = i; q < stubs.size(); q++) {
            const auto &t = stubs[q];
            const bool same_rec = t.pr.on == s.pr.on && (!s.pr.on || (t.pr.kind == s.pr.kind && t.pr.a == s.pr.a && t.pr.b == s.pr.b &&
                                                                      t.pr.r == s.pr.r && t.pr.undo == s.pr.undo));
            if (!emitted[q] && t.kind == s.kind && t.k == s.k && t.dirty == s.dirty && t.eip == s.eip && same_rec) {
                bind(t.br);
                emitted[q] = true;
            }
        }
        const uint32_t adjust = b->ninsn - (s.k + 1);  // instructions after the stopping one
        if (s.kind != Stub::BUDGET && s.pr.on) store_pend(s.pr);  // a plain store kept the flag record: save it first (R0 only)
        if (s.kind != Stub::BUDGET && s.k < x87_snap_at.size() && x87_snap_at[s.k] >= 0) {
            // inside a block run: the x87 stack is in FPRs; the guest FPU must be current on the way out (a side exit:
            // the run's own inline commit, as at its end; at most two a block)
            if (s.kind == Stub::FAULT_INTERP) mr(T3, R3);  // the interpreter's result
            uint32_t *const com0 = g_emit;
            x87_run_commit(x87_snaps[(size_t)x87_snap_at[s.k]], s.kind != Stub::SIDE);
            if (s.kind == Stub::SIDE && j.profile && x87_snaps[(size_t)x87_snap_at[s.k]].any) x87ch_commit((uint32_t)(g_emit - com0));
            if (s.kind == Stub::SIDE && j.x87flow && x87_snaps[(size_t)x87_snap_at[s.k]].any)  // a side exit's commit (no start partner)
                x87f_run_done(0, x87_snaps[(size_t)x87_snap_at[s.k]], s.k, 0, 0, 0, true);
            if (s.kind == Stub::FAULT_INTERP) mr(R3, T3);
        }
        switch (s.kind) {
        case Stub::FAULT_PRE:
            flush_regs(s.dirty);
            li32(R0, s.eip);
            ppc_stw(R0, RCPU, OFF_EIP);
            addi32(RBUDGET, RBUDGET, (int32_t)adjust);
            li(R3, EXIT_FAULT);
            b_to(j.exit_);
            break;
        case Stub::FAULT_INTERP: {
            // 1: fault (eip at the instruction); 2: the instruction finished but dropped this block. Either way
            // Cpu::r is current (synced before the call): reload so the exit trampoline stores those values
            reload();
            addi32(RBUDGET, RBUDGET, (int32_t)adjust);
            ppc_cmpi(0, R3, 1, 0);
            li(R3, EXIT_FAULT);
            uint32_t *f = bc_fwd(BO_TRUE, CR_EQ);
            li(R3, EXIT_DISPATCH);
            bind(f);
            b_to(j.exit_);
            break;
        }
        case Stub::INVAL_NEXT:
            flush_regs(s.dirty);
            li32(R0, s.eip);  // next instruction
            ppc_stw(R0, RCPU, OFF_EIP);
            addi32(RBUDGET, RBUDGET, (int32_t)adjust);
            li(R3, EXIT_DISPATCH);
            b_to(j.exit_);
            break;
        case Stub::SIDE:  // H1: the jcc ran; the items after it did not
            flush_regs(s.dirty);
            addi32(RBUDGET, RBUDGET, (int32_t)adjust);
            static_exit(s.eip);
            break;
        case Stub::BUDGET:
            ppc_addi(RBUDGET, RBUDGET, b->ninsn);
            li32(R0, s.eip);
            ppc_stw(R0, RCPU, OFF_EIP);
            li(R3, EXIT_BUDGET);
            b_to(j.exit_);
            break;
        default: break;
        }
    }
}

// flags a successor may read before writing them all (decoded, not compiled); its pages are added to `pages` so
// that rewriting it also drops the block that relied on this
// The scan follows direct jumps / calls and both sides of conditional branches (up to 4 levels, 64 instructions in
// all), so a flag that every path overwrites before reading is dead even across a loop's back-edge or a jmp to the
// code that overwrites it: inc / dec loops then neither materialize EFLAGS to keep CF nor store a flag record.
struct FlagScan {
    Cpu &c;
    uint8_t *ram;
    uint32_t ram_size;
    std::vector<std::pair<uint32_t, uint32_t>> &ranges;
    std::vector<std::pair<uint32_t, uint32_t>> seen;  // (address, flags written when it was reached)
    int budget = 64;
};
static uint32_t scan_flags_from(FlagScan &s, uint32_t addr, uint32_t written, int depth)
{
    // reached before with no more flags written: whatever it reads is already counted (loops end here)
    for (const auto &v : s.seen)
        if (v.first == addr && (v.second & ~written) == 0) return 0;
    s.seen.push_back({addr, written});
    uint32_t live = 0;
    while (s.budget-- > 0) {
        const uint8_t *h = s.c.mem->translate(addr, 15);
        if (!h || h < s.ram || h + 15 > s.ram + s.ram_size) return live | (F_ARITH & ~written);
        const uint32_t off = (uint32_t)(h - s.ram);
        s.ranges.push_back({off, off + 15});
        Insn in;
        if (decode(h, 15, in) != DecodeResult::OK) return live | (F_ARITH & ~written);
        FlagUse u = flag_use(in);
        live |= u.reads & ~written;
        written |= u.writes;
        if ((written & F_ARITH) == F_ARITH) return live;
        const uint32_t next = addr + in.len;
        if (is_control_flow(in)) {
            const unsigned o = in.op;
            const bool near = in.opsize == 4 && in.adsize == 4;
            const uint32_t target = next + (in.imm_size == 1 ? (uint32_t)(int32_t)(int8_t)in.imm : in.imm);
            if (depth > 0 && near && (o == 0xEB || o == 0xE9 || o == 0xE8))
                return live | scan_flags_from(s, target, written, depth - 1);
            if (depth > 0 && near && ((o >= 0x70 && o <= 0x7F) || (o >= 0x180 && o <= 0x18F)))
                return live | scan_flags_from(s, target, written, depth - 1) | scan_flags_from(s, next, written, depth - 1);
            return live | (F_ARITH & ~written);  // returns, indirect jumps, interrupts: anything may read them
        }
        addr = next;
    }
    return live | (F_ARITH & ~written);
}
uint32_t Compiler_scan_flags(Cpu &c, uint8_t *ram, uint32_t ram_size, uint32_t addr,
                             std::vector<std::pair<uint32_t, uint32_t>> &ranges, bool follow)
{
    FlagScan s{c, ram, ram_size, ranges, {}};
    return scan_flags_from(s, addr, 0, follow ? 4 : 0);
}

bool Compiler::compile()
{
    // decode the block
    uint32_t pc = b->eip, seg_start = b->eip;
    unsigned follows = 0, sides = 0;
    std::vector<std::pair<uint32_t, uint32_t>> segs;
    const unsigned max_insns = j.max_block_insns;
    for (;;) {
        uint8_t buf[16];
        size_t n = 0;
        while (n < 15) {
            const uint8_t *h = c.mem->translate(pc + (uint32_t)n, 1);
            if (!h) break;
            buf[n++] = *h;
        }
        Item it{};
        if (decode(buf, n, it.in) != DecodeResult::OK) break;
        it.eip = pc;
        it.next = pc + it.in.len;
        // follow jmp rel through to its target (superblock): RAM only, at most 4 times, never back into the block
        if ((it.in.op == 0xEB || it.in.op == 0xE9) && it.in.opsize == 4 && it.in.adsize == 4 && follows < 4 &&
            items.size() + 2 < max_insns && j.ram_guest_ == 0) {
            const uint32_t target = it.next + (it.in.imm_size == 1 ? (uint32_t)(int32_t)(int8_t)it.in.imm : it.in.imm);
            bool seen = target == b->eip;
            for (auto &x : items) seen |= x.eip == target;
            const uint8_t *th = c.mem->translate(target, 15);
            Insn tin;
            if (!seen && th && th >= j.ram_ && th + 15 <= j.ram_ + j.ram_size_ && decode(th, 15, tin) == DecodeResult::OK) {
                it.followed = true;
                items.push_back(it);
                segs.push_back({seg_start, it.next});
                seg_start = pc = target;
                follows++;
                continue;
            }
        }
        // H1: the x87 compare idiom's jcc (fnstsw ax; test ah, imm8 or sahf; jcc): go on in its probed direction (the
        // other one becomes a side exit); unknown yet: the block ends here and probes it (Jit::cmp_follow)
        const unsigned jo = it.in.op;
        if (j.cmp_follow && ((jo >= 0x70 && jo <= 0x7F) || (jo >= 0x180 && jo <= 0x18F)) && it.in.opsize == 4 && it.in.adsize == 4 &&
            j.ram_guest_ == 0 && (j.follow_all || cmp_idiom())) {
            const uint32_t target = it.next + (it.in.imm_size == 1 ? (uint32_t)(int32_t)(int8_t)it.in.imm : it.in.imm);
            unsigned pred = j.cmp_follow_mode == 2 ? 1 : j.cmp_follow_mode == 3 ? 2 : 0;
            if (!pred) {
                auto f = j.jcc_pred_.find(it.eip);
                pred = f == j.jcc_pred_.end() ? 0 : f->second;
            }
            const uint32_t go = pred == 1 ? target : it.next;
            bool ok = (pred == 1 || pred == 2) && sides < 2 && follows < 4 && items.size() + 2 < max_insns;
            if (ok) {
                for (auto &x : items) ok &= x.eip != go;
                ok &= go != b->eip && j.native_index(go) < 0;
                const uint8_t *th = c.mem->translate(go, 15);
                Insn tin;
                ok &= th && th >= j.ram_ && th + 15 <= j.ram_ + j.ram_size_ && decode(th, 15, tin) == DecodeResult::OK;
            }
            if (ok) {
                it.side = true;
                it.side_target = pred == 1 ? it.next : target;
                items.push_back(it);
                if (go != it.next) {
                    segs.push_back({seg_start, it.next});
                    seg_start = go;
                }
                pc = go;
                follows++, sides++;
                continue;
            }
            if (!pred && j.cmp_follow_mode == 1 && !j.follow_all) b->probe_eip = it.eip;  // the block's final jcc probes
        }
        items.push_back(it);
        pc = it.next;
        if (is_control_flow(it.in) || items.size() >= max_insns) break;
    }
    if (items.empty()) return false;
    segs.push_back({seg_start, pc});
    b->first_end = segs[0].second;
    for (size_t i = 1; i < segs.size(); i++) {  // later segments: watched like successor bytes
        const uint8_t *h = c.mem->translate(segs[i].first, 1);
        if (h && h >= j.ram_ && h < j.ram_ + j.ram_size_) {
            uint32_t off = (uint32_t)(h - j.ram_);
            b->dep_ranges.push_back({off, off + (segs[i].second - segs[i].first)});
        }
    }
    b->ninsn = (uint32_t)items.size();
    b->end = pc;
    for (auto &it : items) b->insns.push_back(it.in);
    // flags live at the end of the block: what the static successors may read (everything for dynamic exits)
    {
        const Insn &last_in = items.back().in;
        const unsigned lo = last_in.op;
        std::vector<uint32_t> targets;
        const bool cf = is_control_flow(last_in);
        auto rel = [&]() {
            const Item &it = items.back();
            return it.next + (last_in.imm_size == 1 ? (uint32_t)(int32_t)(int8_t)last_in.imm : last_in.imm);
        };
        if (!cf) targets.push_back(b->end);
        else if (last_in.opsize == 4 && last_in.adsize == 4 &&
                 ((lo >= 0x70 && lo <= 0x7F) || (lo >= 0x180 && lo <= 0x18F))) { targets.push_back(rel()); targets.push_back(items.back().next); }
        else if (last_in.opsize == 4 && last_in.adsize == 4 && (lo == 0xEB || lo == 0xE9 || lo == 0xE8)) targets.push_back(rel());
        if (!targets.empty() && j.ram_guest_ == 0) {
            live_out = 0;
            for (uint32_t t : targets) live_out |= Compiler_scan_flags(c, j.ram_, j.ram_size_, t, b->dep_ranges, true);
        }
    }
    // flag liveness, backwards
    uint32_t live = live_out;
    for (size_t i = items.size(); i-- > 0;) {
        if (items[i].side) live |= j.ram_guest_ == 0 ? Compiler_scan_flags(c, j.ram_, j.ram_size_, items[i].side_target, b->dep_ranges, true) : F_ARITH;
        items[i].live_after = live;
        FlagUse u = flag_use(items[i].in);
        uint32_t rd = u.reads == F_ARITH ? F_ARITH : u.reads;
        live = (live & ~u.writes) | rd;
    }

    if (j.block_align > 4) j.code_.used = (j.code_.used + j.block_align - 1) & ~(j.block_align - 1);  // block entries on a cache line (power of two)
    b->code = g_emit = (uint32_t *)(j.code_.base + j.code_.used);
    if (j.profile) {
        for (auto &it : items) b->ops.push_back(it.in.op);
        li32(R12, (uint32_t)(uintptr_t)&b->execs);
        ppc_lwz(R11, R12, 0);
        ppc_addi(R11, R11, 1);  // (addi with rA = r0 would read 0)
        ppc_stw(R11, R12, 0);
    }
    // entry: enough budget for the whole block?
    // budget -= n; negative: not enough left (the stub adds n back). The budget never exceeds 2^30.
    ppc_addic(RBUDGET, RBUDGET, (u32)-(int32_t)b->ninsn, 1);
    stubs.push_back({Stub::BUDGET, bc_fwd(BO_TRUE, CR_LT), 0, 0, b->eip});
    if (!j.bench_targets.empty() && std::find(j.bench_targets.begin(), j.bench_targets.end(), b->eip) != j.bench_targets.end()) {
        sync();  // I5 harness: hand the state at this block's entry to the frontend
        mr(R3, RCPU);
        li32(R4, b->eip);
        call((const void *)h_bench_cap);
        ppc_cmpi(0, R3, 0, 0);
        reload();  // (loads only: cr0 survives)
        uint32_t *go = bc_fwd(BO_TRUE, CR_EQ);
        // captured: leave run() before the block runs (budget back, eip here); the frontend replays at this moment
        addi32(RBUDGET, RBUDGET, (int32_t)b->ninsn);
        li32(R0, b->eip);
        ppc_stw(R0, RCPU, OFF_EIP);
        li(R3, EXIT_FAULT);
        b_to(j.exit_);
        bind(go);
    }
    if (j.api_skip) api_skip_check();
    if (const int ni = j.native_index(b->eip); ni >= 0) {  // a native routine: host code, else the compiled body below
        j.native_deps(ni, b->dep_ranges);
        sync();
        mr(R3, RCPU);
        li(R4, ni);
        addi32(R5, RBUDGET, (int32_t)b->ninsn);  // the budget before this block
        call((const void *)h_native);
        ppc_cmpi(0, R3, 0, 0);
        uint32_t *no = bc_fwd(BO_TRUE, CR_EQ);
        ppc_cmpi(0, R3, (u32)-1, 0);
        uint32_t *as_block = bc_fwd(BO_TRUE, CR_EQ);
        addi32(RBUDGET, RBUDGET, (int32_t)b->ninsn);  // charged exactly: the instructions it stood for
        ppc_subfx(RBUDGET, R3, RBUDGET, 0, 0);
        bind(as_block);
        reload();
        ppc_lwz(T1, RCPU, OFF_EIP);
        flush();
        dynamic_exit_reg(T1);
        bind(no);
    }
    b->poll = poll_block();
    if (j.spin_detect && b->poll) {  // a busy-wait candidate: sample the registers every 16 passes (h_spin)
        ppc_lwz(R12, RCTX, CTX_SPIN);
        ppc_addic(R12, R12, (u32)-1, 1);
        ppc_stw(R12, RCTX, CTX_SPIN);
        uint32_t *not_yet = bc_fwd(BO_FALSE, CR_LT);
        sync();
        mr(R3, RCPU);
        mr(R4, RCTX);
        li32(R5, b->eip);
        call((const void *)h_spin);
        ppc_cmpi(0, R3, 0, 0);
        uint32_t *no = bc_fwd(BO_TRUE, CR_EQ);
        li(RBUDGET, 0);  // a spin: the slice ends at the next block entry (the scheduler skips to the next event)
        bind(no);
        bind(not_yet);
    }

    bool ended = false;
    for (cur_k = 0; cur_k < items.size(); cur_k++) {
        const Item &it = items[cur_k];
        const bool last = cur_k + 1 == items.size();
        store_in_insn = false;
        item_stores = 0, last_store_end = nullptr, pend_keep = false;
        ea_hoist = false;
        if (j.pc_map && !it.followed) b->pc_ops.push_back({(uint16_t)std::min<size_t>(g_emit - b->code, 0xFFFF), (uint16_t)(it.in.op & 0x1FF)});
        if (it.followed) {  // the jump itself: counted, no code
            j.stats.insns++;
            continue;
        }
        cur_seg_override = it.in.seg == FS || it.in.seg == GS;
        {
            const unsigned op = it.in.op;
            const bool consumer = ((op >= 0x70 && op <= 0x7F) || (op >= 0x180 && op <= 0x18F)) ||
                                  ((op >= 0x190 && op <= 0x19F) && it.in.mod == 3) ||
                                  ((op >= 0x140 && op <= 0x14F) && it.in.mod == 3);
            const bool static_branch = last && it.in.opsize == 4 && (op == 0xEB || op == 0xE9 || op == 0xE8);
            if (static_branch && !live_out) drop_rec();
            else if (!consumer && j.store_flags && pend && plain_store(it.in) && keep_rec_across_store()) pend_keep = true, j.stats.rec_kept++;
            else if (!consumer) flush_rec();
        }
        if (j.x87_runs && it.in.op >= 0xD8 && it.in.op <= 0xDF) {
            uint32_t *const w0 = g_emit;
            const uint32_t k0 = cur_k;
            x87_block_n = 0;
            const size_t n = j.x87_block ? x87_block_run(k0) : x87_run(k0);
            if (j.x87_block && n) {  // the integer items inside counted themselves (emit_item)
                if (j.profile)  // the run report counts the block run's x87 instructions
                    b->x87n.push_back({(uint16_t)(it.in.op & 0x1FF), run_end_op, (uint8_t)(it.in.reg | (it.in.mod == 3 ? 8 | it.in.rm << 4 : 0)),
                                       run_end_sub, (uint8_t)std::min<size_t>(x87_block_n, 255), run_cand, run_why});
                cur_k = k0 + (uint32_t)n - 1;
                j.stats.insns += x87_block_n;
                j.stats.x87_runs++;
                j.stats.x87_run_insns += x87_block_n;
                j.stats.op_words[it.in.op & 0x1FF] += (uint64_t)(g_emit - w0), j.stats.op_n[it.in.op & 0x1FF] += x87_block_n;
                continue;
            }
            cur_k = k0;
            if (j.profile)
                b->x87n.push_back({(uint16_t)(it.in.op & 0x1FF), run_end_op, (uint8_t)(it.in.reg | (it.in.mod == 3 ? 8 | it.in.rm << 4 : 0)),
                                   run_end_sub, (uint8_t)std::min<size_t>(n, 255), run_cand, run_why});
            if (n) {
                j.stats.insns += n;
                j.stats.x87_runs++;
                j.stats.x87_run_insns += n;
                j.stats.op_words[it.in.op & 0x1FF] += (uint64_t)(g_emit - w0), j.stats.op_n[it.in.op & 0x1FF] += n;
                cur_k += (uint32_t)(n - 1);
                continue;
            }
        }
        if (last && is_control_flow(it.in)) {
            if (!emit_branch(*this, it)) {
                fallback(it);
                // eip was set by the interpreter
                flush();
                li(R3, EXIT_DISPATCH);
                b_to(j.exit_);
            }
            ended = true;
            break;
        }
        emit_item(it);
    }
    if (!ended) {  // fell off the end (size limit or undecodable next instruction)
        if (live_out) flush_rec(); else drop_rec();
        flush();
        static_exit(b->end);
    }
    j.stats.hot_bytes += (uint32_t)(g_emit - b->code) * 4;
    b->body_end = (uint32_t)(g_emit - b->code);
    emit_x87_cold();
    emit_deferred();
    emit_stubs();
    b->words = (uint32_t)(g_emit - b->code);
    j.code_.used += b->words * 4;
    return true;
}


}  // namespace jit
}  // namespace x86
