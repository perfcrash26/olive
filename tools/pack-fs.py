# pack-fs.py SRC DST: one ustar archive per gate file tree (SRC/<name>/ -> DST/<name>.tar), sorted, no metadata
import os, sys, tarfile
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
for name in sorted(os.listdir(src)):
    root = os.path.join(src, name)
    if not os.path.isdir(root): continue
    with tarfile.open(os.path.join(dst, name + '.tar'), 'w', format=tarfile.USTAR_FORMAT) as t:
        for dirpath, dirs, files in os.walk(root):
            dirs.sort()
            rel = os.path.relpath(dirpath, root)
            if rel != '.':
                ti = tarfile.TarInfo(rel); ti.type = tarfile.DIRTYPE; ti.mode = 0o755; t.addfile(ti)
            for f in sorted(files):
                if f == '.keep' or f.startswith('._') or f == '.DS_Store': continue
                p = os.path.join(dirpath, f)
                ti = tarfile.TarInfo(os.path.normpath(os.path.join(rel, f))); ti.size = os.path.getsize(p); ti.mode = 0o644
                with open(p, 'rb') as fh: t.addfile(ti, fh)
