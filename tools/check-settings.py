#!/usr/bin/env python3
# Checks src/common/settings.inc and the titles' src/titles/<title>/settings.inc against the code: every marker("x"),
# g_run_keys key, getenv("OLIVE_*") read and TitleSwitch row must be in the tables, and every table entry must be read
# somewhere; a TitleSwitch must name a native or group of its own title's table. With --doc it also writes
# docs/SETTINGS.md from the tables. Run in Docker: tools/check-settings.sh
import glob, re, subprocess, sys, os
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
tabfiles = ["src/common/settings.inc"] + sorted(glob.glob("src/titles/*/settings.inc"))
tab = [r for f in tabfiles for r in re.findall(r'^SWITCH\((MARKER|KEY|ENV), "([^"]+)", "([^"]+)", "((?:[^"\\]|\\.)*)"\)', open(f).read(), re.M)]
files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "src", "frontends", "tests", "tools"], capture_output=True, text=True).stdout.split()
src = "".join(open(f, errors="replace").read() for f in files if f.endswith((".cpp", ".h", ".c")))
used = {("MARKER", n) for n in re.findall(r'marker\("([a-z0-9_]+)"\)', src)}
used |= {("KEY", n) for n in re.findall(r'g_run_keys(?:\.count\(|\.find\(|\[)"([a-z0-9_]+)"', src)}
used |= {("ENV", n) for n in re.findall(r'getenv\("(OLIVE_[A-Z0-9_]+)"\)', src)}
bad = 0
# title switch tables (src/titles/<title>/profile.cpp): {"marker", "native or group"} rows; the target must be a
# name or group of a NativeDesc row of the same title folder
for f in sorted(glob.glob("src/titles/*/profile.cpp")):
    p = open(f).read()
    folder = "".join(open(g).read() for g in sorted(glob.glob(os.path.join(os.path.dirname(f), "*.cpp"))))
    natives = set(re.findall(r'^    \{"([^"]+)", "([^"]+)", 0x', folder, re.M))
    targets = {x for pair in natives for x in pair}
    for body in re.findall(r'const TitleSwitch \w+\[\] = \{(.*?)\n\};', p, re.S):
        for m, t in re.findall(r'\{"([a-z0-9_]+)", "([^"]+)"\}', body):
            used.add(("MARKER", m))
            if t not in targets: print(f"NO SUCH NATIVE  {f}: {m} -> {t}"); bad = 1
listed = {(k, n) for k, n, _, _ in tab}
for k, n in sorted(used - listed): print(f"NOT IN TABLE  {k} {n}"); bad = 1
for k, n in sorted(listed - used): print(f"NOT READ      {k} {n}"); bad = 1
if len(listed) != len(tab): print("DUPLICATE entries in the table"); bad = 1
if "--doc" in sys.argv:
    kinds = {"MARKER": "Content markers (Wii U app): a file of this name in the kit's content folder, or a word on a battery `run=` line",
             "KEY": "Run keys (Wii U app): `key=value` words on a battery `run=` line",
             "ENV": "Environment variables (host tools, PC / PPC tests)"}
    out = ["# olive settings", "", "Generated from `src/common/settings.inc` and `src/titles/*/settings.inc` by `tools/check-settings.sh --doc`; edit the tables, not this file.", "",
           "Release builds (`RELEASE=1 tools/build-wiiu.sh`, CMake `OLIVE_RELEASE`; README \"Release builds\") compile out the logging, the bench code and the profiling: their markers and run keys (area `bench`, the statistics and diagnostics lines, `cardlog`, `ledger`, `sampler`, `jitprof`, `forms`, ...) then do nothing.", ""]
    for k in ("MARKER", "KEY", "ENV"):
        out += [f"## {kinds[k]}", "", "| name | area | what it does |", "|---|---|---|"]
        out += [f"| `{n}` | {o} | {d.replace('|', '/')} |" for kk, n, o, d in tab if kk == k] + [""]
    open("docs/SETTINGS.md", "w").write("\n".join(out))
print(f"SETTINGS {len(tab)} switches, {len(used)} read in code: {'FAIL' if bad else 'ok'}")
sys.exit(bad)
