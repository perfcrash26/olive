#!/usr/bin/env python3
# Checks src/common/settings.inc and the titles' src/titles/<title>/settings.inc against the code: every marker("x"),
# g_run_keys key, getenv("OLIVE_*") read and TitleSwitch row must be in the tables, and every table entry must be read
# somewhere; a TitleSwitch must name a native or group of its own title's table. Run in Docker: tools/check-settings.sh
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
print(f"SETTINGS {len(tab)} switches, {len(used)} read in code: {'FAIL' if bad else 'ok'}")
sys.exit(bad)
