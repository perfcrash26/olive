#!/usr/bin/env bash
# Build and run the frame shot test on the PC (Docker, image olive-x86test), then tools/frame-compare.py on its files
# (image olive-wiiu: python3; the files pass through a temporary volume): a = b must be SAME, a against c (one pixel
# off by 40) DIFFER. Prints "FRAMESHOT: PASS" / "FAIL".
set -euo pipefail
cd "$(dirname "$0")/../.."
D="docker --context ${CTX:-desktop-linux}"
V=olive-frameshot-$$
$D volume create "$V" >/dev/null
trap '$D volume rm -f "$V" >/dev/null 2>&1 || true' EXIT
$D run --rm -v "$PWD:/src:ro" -v "$V:/fs" olive-x86test bash -c "
  set -e
  g++ -std=c++17 -O2 -g -Wall -Wextra -o /tmp/frameshot_test /src/tests/frameshot/main.cpp
  /tmp/frameshot_test /fs"
$D run --rm -v "$PWD:/src:ro" -v "$V:/fs:ro" olive-wiiu bash -c "
  s=\$(python3 /src/tools/frame-compare.py /fs/a.frm /fs/b.frm || true); echo \"\$s\"
  d=\$(python3 /src/tools/frame-compare.py /fs/a.frm /fs/c.frm || true); echo \"\$d\"
  case \"\$s\" in 'FRAMECMP: SAME '*) ;; *) echo 'FRAMESHOT: FAIL (a / b not SAME)'; exit 1;; esac
  case \"\$d\" in 'FRAMECMP: DIFFER '*' max=40 '*) ;; *) echo 'FRAMESHOT: FAIL (a / c not DIFFER by 40)'; exit 1;; esac
  echo 'FRAMESHOT: PASS'"
