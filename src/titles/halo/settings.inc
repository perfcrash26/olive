// Halo's own content markers (TitleSwitch table in profile.cpp; tools/check-settings.py reads this file with
// src/common/settings.inc). SWITCH(kind, name, owner, description)
SWITCH(MARKER, "halosetrs", "jit", "Halo SetRenderState (0x1820f0) and vertex copy (0x53ed0) natives on (default off since kit ST2b: -2.9 % / -1.0 % without them)")
SWITCH(MARKER, "ibrceil", "jit", "D2 step 0 ceiling, TIMING ONLY (wrong frames): DrawIndexedVertices (0x1842f0 on) writes BEGIN / END without its indices (native ibrceil)")
SWITCH(MARKER, "ibr", "jit", "D2 step 1, not hash-exact (same draws, other push-buffer words): DrawIndexedVertices passes its indices through the host index ring (native ibr)")
