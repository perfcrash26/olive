// Function map report (function-unit compiler, step 1): builds the guest function map of an XBE (src/jit/funit)
// from the entry and the call targets of an exact host profile, then reports how much of the executed guest code
// the functions cover and how many functions it takes.
//   olive_funcs file.xbe funcprof.txt [--samples console.log] [--top N] [--vblanks V] [--units a,b,..] [--natives a,b,..]
//               [--callees N] [--mix N]
// funcprof.txt: olive_run OLIVE_FUNCPROF output. console.log: a battery log with the sampler's "SAMPLE blocks" lines
// (marker sampler, run key sampleblocks for the whole list), weighted by samples instead of instructions.
// --callees N (tier-2 data D2): the N hottest direct call edges with the callee's shape (inlining candidates).
// --mix N (D6): executed x87 / MMX / SSE instructions and the functions holding them (mixed x87 + MMX, SSE).
// --vblanks: the profile's length (per-vblank rates); --units / --natives: entries to mark (U / N).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <algorithm>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <vector>

#include "cpu/x86_decode.h"
#include "jit/funit/discover.h"
#include "machine/machine.h"

namespace {

bool read_file(const char *path, std::vector<uint8_t> &d)
{
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "cannot open %s\n", path); return false; }
    fseek(f, 0, SEEK_END);
    d.resize((size_t)ftell(f));
    fseek(f, 0, SEEK_SET);
    const bool ok = fread(d.data(), 1, d.size(), f) == d.size();
    fclose(f);
    return ok;
}

// code sections: .text and the XDK library sections (D3D, DSOUND, ...); not data (.data, .rdata, $$XTIMAGE, DOLBY ...)
bool is_code(const std::string &n)
{
    if (n == ".text") return true;
    if (n.empty() || n[0] == '.' || n.compare(0, 2, "$$") == 0) return false;
    return n != "DOLBY" && n != "XON_RD";
}

struct Weights {
    std::map<uint32_t, uint64_t> by_fn;  // function entry -> weight
    uint64_t total = 0, uncovered = 0;
    std::map<uint32_t, uint64_t> uncovered_at;
};

Weights weigh(const x86::funit::FunctionMap &fm, const std::map<uint32_t, uint64_t> &w)
{
    Weights r;
    for (auto &kv : w) {
        r.total += kv.second;
        const uint32_t o = fm.owner(kv.first);
        if (o) r.by_fn[o] += kv.second;
        else r.uncovered += kv.second, r.uncovered_at[kv.first] += kv.second;
    }
    return r;
}

void report(const char *what, const x86::funit::FunctionMap &fm, const Weights &w, int top)
{
    std::vector<std::pair<uint64_t, uint32_t>> v;
    for (auto &kv : w.by_fn) v.push_back({kv.second, kv.first});
    std::sort(v.rbegin(), v.rend());
    printf("\n== %s: weight %llu, inside functions %.1f %%, %zu functions touched\n", what, (unsigned long long)w.total,
           w.total ? 100.0 * (double)(w.total - w.uncovered) / (double)w.total : 0.0, v.size());
    const double pcts[] = {50, 80, 90, 95, 99};
    for (double p : pcts) {
        uint64_t acc = 0, insns = 0, bytes = 0;
        size_t n = 0;
        while (n < v.size() && (double)acc < (double)w.total * p / 100) {
            const x86::funit::Function &f = fm.functions().at(v[n].second);
            acc += v[n].first, insns += f.ninsn, bytes += f.bytes, n++;
        }
        printf("  %2.0f %% of all: %5zu functions, %7llu guest instructions, %6llu KB of guest code\n", p, n,
               (unsigned long long)insns, (unsigned long long)(bytes / 1024));
    }
    // the shape of the units that cover 90 %
    uint64_t acc = 0;
    std::vector<uint32_t> ninsn, nblocks;
    unsigned loops = 0, ijmp = 0, sw = 0, trunc = 0, icall = 0, tail = 0, n = 0;
    for (auto &e : v) {
        if ((double)acc >= (double)w.total * 0.9) break;
        const x86::funit::Function &f = fm.functions().at(e.second);
        acc += e.first, n++;
        ninsn.push_back(f.ninsn), nblocks.push_back((uint32_t)f.blocks.size());
        loops += f.back_edges > 0, ijmp += f.indirect_jumps > 0, sw += f.switch_tables > 0, trunc += f.truncated;
        icall += f.indirect_calls > 0, tail += f.tail_calls > 0;
    }
    if (n) {
        std::sort(ninsn.begin(), ninsn.end());
        std::sort(nblocks.begin(), nblocks.end());
        printf("  90 %% set (%u functions): guest instructions median %u, max %u; blocks median %u, max %u\n", n,
               ninsn[n / 2], ninsn.back(), nblocks[n / 2], nblocks.back());
        printf("    with loops %u, switch tables %u, unresolved indirect jmp %u, indirect calls %u, tail calls %u, "
               "truncated %u\n", loops, sw, ijmp, icall, tail, trunc);
    }
    printf("  top %d:\n", top);
    for (int i = 0; i < top && i < (int)v.size(); i++) {
        const x86::funit::Function &f = fm.functions().at(v[i].second);
        printf("    %08x %5.1f %%  insns %5u blocks %4zu loops %3u calls %3zu icalls %2u%s\n", f.entry,
               100.0 * (double)v[i].first / (double)w.total, f.ninsn, f.blocks.size(), f.back_edges, f.calls.size(),
               f.indirect_calls, f.truncated ? " TRUNCATED" : "");
    }
    std::vector<std::pair<uint64_t, uint32_t>> u;
    for (auto &kv : w.uncovered_at) u.push_back({kv.second, kv.first});
    std::sort(u.rbegin(), u.rend());
    printf("  outside every function (%.1f %%), hottest:", w.total ? 100.0 * (double)w.uncovered / (double)w.total : 0.0);
    for (size_t i = 0; i < 10 && i < u.size(); i++) printf(" %08x:%llu", u[i].second, (unsigned long long)u[i].first);
    printf("\n");
}


// instruction family as tier 2's lift sees it: x87 (D8-DF), MMX (0F 60-7F / C4 / C5 / D0-FF without a 66 / F2 / F3
// prefix), SSE (those with one, and 0F 10-17 / 28-2F / 50-5F / C2 / C6 / AE)
enum Fam { F_NONE, F_X87, F_MMX, F_SSE };
int family(const x86::Insn &in)
{
    const unsigned o = in.op;
    if (o >= 0xD8 && o <= 0xDF) return F_X87;
    if ((o >= 0x160 && o <= 0x17F) || o == 0x1C4 || o == 0x1C5 || (o >= 0x1D0 && o <= 0x1FF))
        return in.opsize_prefix || in.rep ? F_SSE : F_MMX;
    if ((o >= 0x110 && o <= 0x117) || (o >= 0x128 && o <= 0x12F) || (o >= 0x150 && o <= 0x15F) || o == 0x1C2 || o == 0x1C6 || o == 0x1AE)
        return F_SSE;
    return F_NONE;
}

// esp read as a value (not as a stack or address base): mov r/m, esp; mov r, esp; lea r, [esp + d]; xchg; the
// ebp frame (mov ebp, esp) counted apart
struct EspUse { unsigned frame = 0, copies = 0; };
void esp_use(const x86::Insn &in, EspUse &u)
{
    const bool reg_esp = in.has_modrm && in.reg == 4, rm_esp = in.has_modrm && in.mod == 3 && in.rm == 4;
    if (in.op == 0x89 && reg_esp) { if (in.mod == 3 && in.rm == 5) u.frame++; else u.copies++; }  // mov r/m, esp
    else if (in.op == 0x8B && rm_esp) { if (in.reg == 5) u.frame++; else u.copies++; }            // mov r, esp
    else if (in.op == 0x8D && in.mod != 3 && in.base == 4) u.copies++;                              // lea r, [esp + ..]
    else if ((in.op == 0x87 && (reg_esp || rm_esp)) || in.op == 0x94) u.copies++;
}

struct Shape {
    unsigned x87 = 0, mmx = 0, sse = 0, ret_imm = 0;
    EspUse esp;
    uint64_t w[4] = {};  // executed instructions by family
};

// static counts over all of f's blocks; executions (w) only where f owns the block (shared blocks counted once)
Shape shape(const x86::funit::FunctionMap &fm, const x86::funit::Function &f,
            const std::function<const uint8_t *(uint32_t, uint32_t)> &code, const std::map<uint32_t, uint64_t> &insn,
            std::vector<std::pair<uint32_t, uint32_t>> *sites)
{
    Shape s;
    for (const x86::funit::Block &b : f.blocks)
        for (uint32_t a = b.start; a < b.end;) {
            x86::Insn in;
            const uint8_t *p = nullptr;
            for (uint32_t n : {15u, 8u, 4u, 2u, 1u})
                if ((p = code(a, n)) && x86::decode(p, n, in) == x86::DecodeResult::OK) break; else p = nullptr;
            if (!p) break;
            const int fam = family(in);
            s.x87 += fam == F_X87, s.mmx += fam == F_MMX, s.sse += fam == F_SSE;
            auto it = insn.find(a);
            if (fm.owner(a) == f.entry) s.w[fam] += it == insn.end() ? 0 : it->second;
            esp_use(in, s.esp);
            if (in.op == 0xC2) s.ret_imm = in.imm & 0xFFFF;
            if (in.op == 0xE8 && sites && fm.owner(a) == f.entry) sites->push_back({a, a + in.len + in.imm});
            a += in.len;
        }
    return s;
}

std::vector<uint32_t> hex_list(const char *s)
{
    std::vector<uint32_t> v;
    for (const char *p = s; *p;) {
        v.push_back((uint32_t)strtoul(p, (char **)&p, 16));
        while (*p == ',') p++;
    }
    return v;
}

}  // namespace

int main(int argc, char **argv)
{
    if (argc < 3) { fprintf(stderr, "usage: olive_funcs file.xbe funcprof.txt [--samples console.log] [--top N]\n"); return 2; }
    const char *samples = nullptr;
    int top = 25, ncallees = 0, nmix = 0;
    double vblanks = 0;
    std::vector<uint32_t> units, natives;
    for (int i = 3; i + 1 < argc; i++) {
        if (!strcmp(argv[i], "--samples")) samples = argv[++i];
        else if (!strcmp(argv[i], "--top")) top = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--callees")) ncallees = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--mix")) nmix = atoi(argv[++i]);
        else if (!strcmp(argv[i], "--vblanks")) vblanks = atof(argv[++i]);
        else if (!strcmp(argv[i], "--units")) units = hex_list(argv[++i]);
        else if (!strcmp(argv[i], "--natives")) natives = hex_list(argv[++i]);
    }
    std::vector<uint8_t> d;
    if (!read_file(argv[1], d)) return 2;
    olive::Machine *m = new olive::Machine;
    std::string err;
    if (!m->load_xbe(d.data(), d.size(), err)) { fprintf(stderr, "load failed: %s\n", err.c_str()); return 2; }

    std::vector<std::pair<uint32_t, uint32_t>> code;  // [start, end) of the code sections
    printf("code sections:");
    for (auto &s : m->xbe.sections)
        if (is_code(s.name)) code.push_back({s.vaddr, s.vaddr + s.vsize}), printf(" %s", s.name.c_str());
    printf("\n");
    x86::funit::CodeBytes bytes = [&](uint32_t a, uint32_t n) -> const uint8_t * {
        for (auto &c : code)
            if (a >= c.first && a + n <= c.second) return m->ptr(a, n);
        return nullptr;
    };

    std::map<uint32_t, uint64_t> insn, calls;
    FILE *f = fopen(argv[2], "r");
    if (!f) { fprintf(stderr, "cannot open %s\n", argv[2]); return 2; }
    char kind;
    unsigned addr;
    unsigned long long n;
    while (fscanf(f, " %c %x %llu", &kind, &addr, &n) == 3) (kind == 'C' ? calls : insn)[addr] += n;
    fclose(f);

    std::vector<uint32_t> seeds = {m->xbe.entry};
    for (auto &kv : calls) seeds.push_back(kv.first);
    x86::funit::FunctionMap fm;
    fm.build(bytes, seeds);
    uint64_t fi = 0, fb = 0;
    unsigned trunc = 0;
    for (auto &kv : fm.functions()) fi += kv.second.ninsn, fb += kv.second.blocks.size(), trunc += kv.second.truncated;
    printf("seeds: entry + %zu call targets; functions %zu (truncated %u), blocks %llu, guest instructions %llu\n",
           calls.size(), fm.functions().size(), trunc, (unsigned long long)fb, (unsigned long long)fi);

    report("host profile, executed guest instructions", fm, weigh(fm, insn), top);

    if (samples) {
        std::map<uint32_t, uint64_t> w;
        FILE *s = fopen(samples, "r");
        if (!s) { fprintf(stderr, "cannot open %s\n", samples); return 2; }
        char line[4096];
        while (fgets(line, sizeof line, s)) {
            const char *p = strstr(line, "SAMPLE blocks ");
            if (!p) continue;
            p += 14;
            unsigned a, c;
            int used;
            while (sscanf(p, "%x:%u%n", &a, &c, &used) == 2) w[a] += c, p += used;
        }
        fclose(s);
        report("console sampler, translated-code samples per block", fm, weigh(fm, w), top);
    }
    if (ncallees || nmix) {
        const double per = vblanks > 0 ? vblanks : 1;
        const char *unit_s = vblanks > 0 ? "/ vblank" : "(total)";
        const Weights wi = weigh(fm, insn);
        auto mark = [&](uint32_t e) {
            const bool u = std::find(units.begin(), units.end(), e) != units.end();
            const bool n = std::find(natives.begin(), natives.end(), e) != natives.end();
            return u && n ? "UN" : u ? "U " : n ? "N " : "  ";
        };
        // direct call graph (static) for recursion: does the callee reach itself?
        auto reaches_self = [&](uint32_t e) {
            std::set<uint32_t> seen;
            std::vector<uint32_t> work = {e};
            while (!work.empty()) {
                const uint32_t x = work.back();
                work.pop_back();
                auto it = fm.functions().find(x);
                if (it == fm.functions().end()) continue;
                for (uint32_t c : it->second.calls) {
                    if (c == e) return true;
                    if (seen.insert(c).second) work.push_back(c);
                }
            }
            return false;
        };
        std::map<uint32_t, Shape> shapes;
        struct Edge { uint64_t n; uint32_t site, caller, callee; };
        std::vector<Edge> edges;
        Shape all;
        for (auto &kv : wi.by_fn) {
            const x86::funit::Function &fn = fm.functions().at(kv.first);
            std::vector<std::pair<uint32_t, uint32_t>> sites;
            const Shape s = shape(fm, fn, bytes, insn, &sites);
            shapes[kv.first] = s;
            for (int k = 0; k < 4; k++) all.w[k] += s.w[k];
            for (auto &st : sites) {
                auto it = insn.find(st.first);
                if (it != insn.end() && it->second) edges.push_back({it->second, st.first, kv.first, st.second});
            }
        }
        auto shape_of = [&](uint32_t e) -> const Shape & {
            auto it = shapes.find(e);
            if (it == shapes.end()) shapes[e] = shape(fm, fm.functions().at(e), bytes, insn, nullptr);
            return shapes[e];
        };
        if (ncallees) {
            std::sort(edges.begin(), edges.end(), [](const Edge &a, const Edge &b) { return a.n > b.n; });
            uint64_t tot = 0;
            for (auto &e : edges) tot += e.n;
            printf("\n== D2 direct call edges: %zu executed, %.0f calls %s in all; top %d\n", edges.size(), (double)tot / per,
                   unit_s, ncallees);
            printf("  calls %s   site      caller      callee     | callee: insns blocks loops calls icalls sw leaf rec "
                   "x87/mmx/sse esp(frame,copies) ret-imm | its insns per call (own body)\n", unit_s);
            for (int i = 0; i < ncallees && i < (int)edges.size(); i++) {
                const Edge &e = edges[i];
                auto ft = fm.functions().find(e.callee);
                if (ft == fm.functions().end()) {
                    printf("  %10.1f  %08x  %s%08x  %08x (not a discovered function)\n", (double)e.n / per, e.site, mark(e.caller), e.caller, e.callee);
                    continue;
                }
                const x86::funit::Function &f = ft->second;
                const Shape &s = shape_of(e.callee);
                auto cw = wi.by_fn.find(e.callee);
                auto cc = calls.find(e.callee);
                const double own = cw != wi.by_fn.end() && cc != calls.end() && cc->second ? (double)cw->second / (double)cc->second : 0;
                printf("  %10.1f  %08x  %s%08x  %s%08x | %5u %4zu %3u %3zu %2u %2u %s %s %4u/%u/%u (%u,%u) %3u | %7.1f%s\n",
                       (double)e.n / per, e.site, mark(e.caller), e.caller, mark(e.callee), e.callee, f.ninsn, f.blocks.size(),
                       f.back_edges, f.calls.size(), f.indirect_calls, f.switch_tables,
                       f.calls.empty() && !f.indirect_calls ? "Y" : "-", reaches_self(e.callee) ? "Y" : "-", s.x87, s.mmx, s.sse,
                       s.esp.frame, s.esp.copies, s.ret_imm, own, f.truncated ? " TRUNCATED" : "");
            }
        }
        if (nmix) {
            const uint64_t T = wi.total ? wi.total : 1;
            printf("\n== D6 instruction families, executed: x87 %.2f %%, MMX %.2f %%, SSE %.2f %% of %llu guest instructions\n",
                   100.0 * (double)all.w[F_X87] / (double)T, 100.0 * (double)all.w[F_MMX] / (double)T,
                   100.0 * (double)all.w[F_SSE] / (double)T, (unsigned long long)wi.total);
            struct Row { uint64_t w; uint32_t e; };
            std::vector<Row> mixed, sse, mmx;
            uint64_t wm = 0, ws = 0, wx = 0;
            for (auto &kv : wi.by_fn) {
                const Shape &s = shapes[kv.first];
                if (s.x87 && s.mmx) mixed.push_back({kv.second, kv.first}), wm += kv.second;
                if (s.sse) sse.push_back({kv.second, kv.first}), ws += kv.second;
                if (s.mmx) mmx.push_back({kv.second, kv.first}), wx += kv.second;
            }
            auto list = [&](const char *what, std::vector<Row> &v, uint64_t w) {
                std::sort(v.begin(), v.end(), [](const Row &a, const Row &b) { return a.w > b.w; });
                printf("  %s: %zu executed functions, %.2f %% of executed instructions\n", what, v.size(), 100.0 * (double)w / (double)T);
                for (int i = 0; i < nmix && i < (int)v.size(); i++) {
                    const x86::funit::Function &f = fm.functions().at(v[i].e);
                    const Shape &s = shapes[v[i].e];
                    auto cc = calls.find(v[i].e);
                    printf("    %s%08x %6.2f %%  insns %5u loops %3u  x87/mmx/sse %u/%u/%u  executed x87/mmx/sse %.2f/%.2f/%.2f %%  calls %s %.1f\n",
                           mark(v[i].e), v[i].e, 100.0 * (double)v[i].w / (double)T, f.ninsn, f.back_edges, s.x87, s.mmx, s.sse,
                           100.0 * (double)s.w[F_X87] / (double)T, 100.0 * (double)s.w[F_MMX] / (double)T,
                           100.0 * (double)s.w[F_SSE] / (double)T, unit_s, cc != calls.end() ? (double)cc->second / per : 0.0);
                }
            };
            list("mixed x87 + MMX (backend refuses)", mixed, wm);
            list("with MMX", mmx, wx);
            list("with SSE (backend refuses)", sse, ws);
        }
    }
    return 0;
}
