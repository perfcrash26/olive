// MvC2's own content markers (TitleSwitch table in profile.cpp; tools/check-settings.py reads this file with
// src/common/settings.inc). SWITCH(kind, name, owner, description)
SWITCH(MARKER, "mvnative", "jit", "MvC2 natives batch 2 on (off by default: +3 % slower on the console, _ftol diverges)")
SWITCH(MARKER, "setvs", "jit", "MvC2 D3D SetVertexShader (0x288130) and its call tree as one host routine (B1; default off: first cut +4 %)")
SWITCH(MARKER, "mvnative3", "jit", "MvC2 natives batch 3 on: single hot D3D routines (off by default: written to be timed, kit rt1)")
