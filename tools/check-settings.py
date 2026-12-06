#!/usr/bin/env python3
# Checks src/common/settings.inc against the code: every marker("x"), g_bat_keys key and
# getenv("OLIVE_*") read must be in the table, and every table entry must be read somewhere. With --doc it also
# writes docs/SETTINGS.md from the table. Run in Docker: tools/check-settings.sh
import re, subprocess, sys, os
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
tab = re.findall(r'^SWITCH\((MARKER|KEY|ENV), "([^"]+)", "([^"]+)", "((?:[^"\\]|\\.)*)"\)', open("src/common/settings.inc").read(), re.M)
files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard", "src", "frontends", "tests", "tools"], capture_output=True, text=True).stdout.split()
src = "".join(open(f, errors="replace").read() for f in files if f.endswith((".cpp", ".h", ".c")))
used = {("MARKER", n) for n in re.findall(r'marker\("([a-z0-9_]+)"\)', src)}
used |= {("KEY", n) for n in re.findall(r'g_bat_keys(?:\.count\(|\.find\(|\[)"([a-z0-9_]+)"', src)}
used |= {("ENV", n) for n in re.findall(r'getenv\("(OLIVE_[A-Z0-9_]+)"\)', src)}
listed = {(k, n) for k, n, _, _ in tab}
bad = 0
for k, n in sorted(used - listed): print(f"NOT IN TABLE  {k} {n}"); bad = 1
for k, n in sorted(listed - used): print(f"NOT READ      {k} {n}"); bad = 1
if len(listed) != len(tab): print("DUPLICATE entries in the table"); bad = 1
if "--doc" in sys.argv:
    kinds = {"MARKER": "Content markers (Wii U app): a file of this name in the kit's content folder, or a word on a battery `run=` line",
             "KEY": "Run keys (Wii U app): `key=value` words on a battery `run=` line",
             "ENV": "Environment variables (host tools, PC / PPC tests)"}
    out = ["# olive settings", "", "Generated from `src/common/settings.inc` by `tools/check-settings.sh --doc`; edit the table, not this file.", ""]
    for k in ("MARKER", "KEY", "ENV"):
        out += [f"## {kinds[k]}", "", "| name | area | what it does |", "|---|---|---|"]
        out += [f"| `{n}` | {o} | {d.replace('|', '/')} |" for kk, n, o, d in tab if kk == k] + [""]
    open("docs/SETTINGS.md", "w").write("\n".join(out))
print(f"SETTINGS {len(tab)} switches, {len(used)} read in code: {'FAIL' if bad else 'ok'}")
sys.exit(bad)
