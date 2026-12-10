#!/usr/bin/env python3
# Game-specific code stays in src/titles: fails when a tracked file outside src/titles/, tests/, docs/, bench/,
# third_party/ and the top-level *.md names a title (its name or XBE title id) or includes a header of a title folder
# (only src/titles/title.h is public). A path into a title folder (src/titles/<title>/...) is a pointer, not a leak.
# The lines that keep a title name on purpose are in tools/check-titles-allow.txt ("<path>: <text the line contains>");
# an entry that matches nothing fails too, so the list stays short. Run in Docker: tools/check-titles.sh
import os, re, subprocess, sys
os.chdir(os.path.join(os.path.dirname(__file__), ".."))
NAMES = re.compile(r"mvc2|marvel|capcom|halo|bungie|43430007|4d530004|\bmv\.[a-z]", re.I)
TITLE_PATH = re.compile(r"(src/)?titles/[a-z0-9_]+/[A-Za-z0-9_./-]*|src/titles/[a-z0-9_]+\b")
INCLUDE = re.compile(r'#include\s+"titles/[a-z0-9_]+/')
SKIP = ("src/titles/", "tests/", "docs/", "bench/", "third_party/")
ALLOW_FILE = "tools/check-titles-allow.txt"
allow = []
for ln in open(ALLOW_FILE):
    ln = ln.rstrip("\n")
    if ln.strip() and not ln.startswith("#"):
        path, text = ln.split(": ", 1)
        allow.append([path, text, 0])
files = subprocess.run(["git", "ls-files", "--cached", "--others", "--exclude-standard"], capture_output=True, text=True).stdout.split()
files = [f for f in files if not f.startswith(SKIP) and not (f.endswith(".md") and "/" not in f) and f not in (ALLOW_FILE, "tools/check-titles.py")
         and os.path.isfile(f)]
bad = found = allowed = 0
for f in files:
    for i, line in enumerate(open(f, errors="replace"), 1):
        if INCLUDE.search(line):
            print(f"INCLUDE  {f}:{i}: {line.strip()[:150]}"); bad = 1
        if not NAMES.search(TITLE_PATH.sub("", line)): continue
        found += 1
        hit = [a for a in allow if a[0] == f and a[1] in line]
        for a in hit: a[2] += 1
        if hit: allowed += 1
        else: print(f"LEAK     {f}:{i}: {line.strip()[:150]}"); bad = 1
for path, text, n in allow:
    if not n: print(f"UNUSED   {ALLOW_FILE}: {path}: {text}"); bad = 1
print(f"TITLES {found} lines name a title outside src/titles ({allowed} allowed): {'FAIL' if bad else 'ok'}")
sys.exit(bad)
