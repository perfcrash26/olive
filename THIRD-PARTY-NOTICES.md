# olive: third-party code and licences

The app (`olive.wuhb`) contains or links the parts below. Texts not in the parts' own folders are in `licenses/`.

| Part | Where | Origin | Licence | Text |
|---|---|---|---|---|
| olive (emulator, Wii U app, tools) | everything not listed below | perfcrash26, with Claude (README) | not decided yet | — |
| Berkeley SoftFloat 3e (x87 arithmetic in the interpreter) | `third_party/softfloat/` | John R. Hauser, University of California | BSD-3-Clause | `third_party/softfloat/COPYING.txt` |
| PowerPC instruction emitters | `third_party/ppcemit/` | nullDC for the Wii U (`emitter/PPCEmit`, BenoitAdam94 and the nullDC authors) | MIT | `third_party/ppcemit/LICENSE` |
| Roboto font (bitmap rendering) | `third_party/roboto/font_roboto.h` | Google (Christian Robertson) | SIL Open Font License 1.1 | `third_party/roboto/LICENSE-OFL.txt` |
| FFmpeg 6.1.2: libavcodec (`bink` decoder only), libavutil; static | built by `docker/build-ffmpeg-bink.sh` from <https://ffmpeg.org> (sha256 checked) | the FFmpeg developers | LGPL-2.1-or-later (no GPL or nonfree parts) | `licenses/FFmpeg-LGPL-2.1.txt` |
| CafeGLSL v1.0.0-rc1 (GLSL to GX2 shader compiler), linked | downloaded and checked by `docker/Dockerfile`, <https://github.com/Exzap/CafeGLSL> | Exzap's CafeGLSL, a fork of Mesa | MIT for CafeGLSL's additions; Mesa's licences (mostly MIT, <https://docs.mesa3d.org/license.html>) for Mesa's code | `licenses/CafeGLSL-LICENSE.txt` |
| wut | linked library | the wut team, <https://github.com/devkitPro/wut> | zlib | `licenses/wut-LICENSE.txt` |
| devkitPPC runtime (newlib, libgcc, libstdc++) | linked library | devkitPro, Red Hat and contributors, the GNU project | newlib BSD-style licences; GPL-3.0-or-later with the GCC Runtime Library Exception | (named here) |

**FFmpeg is linked statically.** LGPL 2.1 section 6 requires that users can relink the app with a changed FFmpeg:
this repository's sources and `docker/` rebuild the app with any FFmpeg build.

**CafeGLSL's licence text** is its `LICENSE` exactly as the release ships it (Mesa's `licenses/MIT`), with the
unfilled copyright line "Copyright (c) <year> <copyright holders>"; upstream names no other holder.

The licence texts are not yet bundled inside the app.

No Microsoft code or data is included: olive implements the Xbox kernel and the XDK library routines it replaces
itself, needs no BIOS, and the games are supplied by the user.
