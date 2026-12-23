# olive: benches

Measured on a Wii U from save states. 100% = full speed. Runs repeat within half a point.

## Exp6.1

Speed as Exp6 (same frames): MvC2 97%, Halo 86%. Exp6.1 adds the XMV video fix:
KOTOR's movies show their picture (they were black). With the native XMV decoder (marker `xmvnative`, off by
default; the release build has FFmpeg's wmv2) KOTOR's intro reaches the same point 22% sooner and its trailer plays
at ~24 fps (2-20 fps without). Bink as in Exp6: Halo's attract video 29.6 fps, PGR's boot video 29.9 fps.

## Exp6

| Game | Speed | Scene | Notes |
|---|---|---|---|
| Marvel vs. Capcom 2 | 97% | fight with sound effects playing, buttons mashed | 99% with no input. The Exp5.1 fix (sound effects slowed fights to ~83%) is in Exp6: the system audio (AX) runs on core 2 |
| Halo | 86% | the first level's ship interior | Exp5's runs on the same save gave identical frames |

Videos: Bink with the native decoder (markers `binknative binkwait`, off by default; a game folder's `markers.txt`
turns them on in the player) plays Halo's attract video at 29.2 fps (7.7 without) and PGR's boot video at 29.9 fps
(3.3 without). HL2's XMV loader runs at about 4% of real time.

## Exp5

| Game | Speed | Scene | Notes |
|---|---|---|---|
| Marvel vs. Capcom 2 | 96% | fight, buttons mashed | 98% with no input; about 83% with sound effects playing (fix in Exp5.1) |
| Halo | 72% | the first level's ship interior | |

## Over the Exps

MvC2 Exp1 to Exp4 were measured in a fight with no input, Exp5 with buttons mashed, Exp6 with buttons mashed and sound effects playing. Halo Exp1 was measured on a
longer route through the level.

| Exp | MvC2 | Halo |
|---|---|---|
| Exp1 | 55% | 33% |
| Exp2 | 71% | 59% |
| Exp3 | 80% | 61% |
| Exp4 | 94% | 71% |
| Exp5 | 96% | 72% |
| Exp6 | 97% | 86% |
| Exp6.1 | 97% | 86% |

## Routines and x87 operations (kit rt1, 2026-12-16)

Cycles on a Wii U, from two captures of the MvC2 fight (markers `blockbench`, `x87bench`, `apubench`). Each routine runs
alone on the registers and memory the game gave it; every end state was equal to the interpreter's (372 rows). A routine's
cycles are per call with the L1 data cache emptied first, the mean of the captures; (x) is tier 1's time over this one's,
so below 1.00x is slower than tier 1. "+ natives" turns on every native the routine reaches.

What it shows: of the natives off by default only `mvmatmulb` (28a440) is much faster than tier 1's code (3.70x); three
are within 5 %, the others slower. `transpose4`, on by default, is slower than tier 1's code. Tier 2 is slower than tier 1
on most routines. Gaps between the tiers: integer-memory x87 arithmetic (tier 1 calls a helper), fsqrt and frndint (tier 2
calls a helper).

| Routine | Native | Guest instructions | Tier 1 | Tier 2 | Tier 1 + natives | Tier 2 + natives |
|---|---|---|---|---|---|---|
| 1ecb00 | - | 256 | 10010 | 11170 (0.90x) | 10010 (1.00x) | 10820 (0.93x) |
| 1eead0 | mvxform_thunk | 53 | 2540 | 2920 (0.87x) | 3820 (0.66x) | 3830 (0.66x) |
| 1ef410 | - | 1650 | 19350 | 22270 (0.87x) | 30330 (0.64x) | 32350 (0.60x) |
| 1ef9c0 | mvrot3 | 85 | 3960 | - | 4370 (0.91x) | 4360 (0.91x) |
| 1efe60 | - | 34 | 4980 | 6430 (0.77x) | - | - |
| 1f0080 | - | 160 | 9670 | 10010 (0.97x) | - | - |
| 1f6b60 | - | 354 | 8870 | 9400 (0.94x) | 13100 (0.68x) | 13530 (0.66x) |
| 208980 | - | 18959 | 62360 | 124050 (0.50x) | - | - |
| 2127a7 | matmul4 | 69 | 10050 | - | 2660 (3.78x) | 2660 (3.78x) |
| 2128a5 | mvxpose | 21 | 1800 | - | 1940 (0.93x) | 1940 (0.93x) |
| 278dbc | mvftol | 22 | 2430 | 2750 (0.88x) | 3310 (0.73x) | 3300 (0.74x) |
| 283830 | mvviewport | 62 | 4190 | 3190 (1.31x) | 5240 (0.80x) | 5250 (0.80x) |
| 2843a0 | mvview | 117 | 5090 | 4990 (1.02x) | 6620 (0.77x) | 6610 (0.77x) |
| 286690 | mvsettex | 57 | 1860 | 2040 (0.91x) | 4400 (0.42x) | 4390 (0.42x) |
| 286840 | mvsetpal | 45 | 1670 | 1860 (0.90x) | 3980 (0.42x) | 3980 (0.42x) |
| 2870f0 | - | 958 | 10660 | 13330 (0.80x) | 15890 (0.67x) | 17140 (0.62x) |
| 2871ec | mvvtxcopy | 20 | 1620 | 1680 (0.96x) | 2280 (0.71x) | 2280 (0.71x) |
| 287250 | - | 1435 | 13590 | 16470 (0.83x) | 19500 (0.70x) | 21440 (0.63x) |
| 287390 | mvidxcopy | 36 | 2170 | 2050 (1.06x) | 2160 (1.00x) | 2140 (1.01x) |
| 287810 | mvconsts | 63 | 2460 | 2460 (1.00x) | 2340 (1.05x) | 2350 (1.05x) |
| 287cc0 | svsc4 | 36 | 2690 | 2290 (1.17x) | 2280 (1.18x) | 2280 (1.18x) |
| 287e00 | mvupload | 117 | 3110 | 3450 (0.90x) | 6370 (0.49x) | 6370 (0.49x) |
| 288040 | mvcblock | 131 | 3710 | 4090 (0.91x) | 6950 (0.53x) | 6940 (0.53x) |
| 288130 | mvsetvs | 386 | 8660 | 8850 (0.98x) | 12330 (0.70x) | 12330 (0.70x) |
| 2890c0 | transpose4 | 37 | 1320 | - | 1800 (0.73x) | 1800 (0.73x) |
| 28a440 | mvmatmulb | 68 | 9920 | - | 2680 (3.70x) | 2680 (3.70x) |
| 28be20 | mvfog | 114 | 3040 | 3540 (0.86x) | 5520 (0.55x) | 5510 (0.55x) |
| 28cce0 | mvdirty | 650 | 7920 | 9820 (0.81x) | 11260 (0.70x) | 11980 (0.66x) |
| 28cd60 | - | 1226 | 10800 | 13590 (0.79x) | 16730 (0.65x) | 18370 (0.59x) |
| 2906f0 | mvcombkey | 30 | 1490 | 1520 (0.98x) | 1940 (0.77x) | 1940 (0.77x) |
| 290790 | mvpscomb | 321 | 3310 | 3580 (0.92x) | 3330 (0.99x) | 3330 (0.99x) |

| x87 operation | Tier 1, cycles | Tier 2, cycles | Tier 2 against tier 1 |
|---|---|---|---|
| fadd_m32 | 41.2 | 46.9 | 0.88x |
| fsub_m32 | 41.9 | 47.5 | 0.88x |
| fmul_m32 | 40.6 | 37.5 | 1.08x |
| fdiv_m32 | 75.0 | 68.1 | 1.10x |
| fadd_m64 | 55.0 | 53.1 | 1.04x |
| fmul_m64 | 45.6 | 41.9 | 1.09x |
| fdiv_m64 | 80.0 | 72.5 | 1.10x |
| fiadd_m32 | 861.2 | 51.2 | 16.80x |
| fisub_m32 | 867.8 | 52.5 | 16.53x |
| fimul_m32 | 960.6 | 41.9 | 22.94x |
| fidiv_m32 | 1285.3 | 72.5 | 17.73x |
| fiadd_m16 | 865.3 | 52.5 | 16.48x |
| fadd_st1 | 43.1 | 36.2 | 1.19x |
| fmul_st1 | 33.1 | 26.9 | 1.23x |
| fxch | 8.8 | 0.6 | 14.00x |
| fchs | 8.8 | 3.1 | 2.80x |
| fsqrt | 151.9 | 630.6 | 0.24x |
| frndint | 264.1 | 547.5 | 0.48x |
| fcom_fnstsw | 36.2 | 35.6 | 1.02x |
| fld_fstp_m32 | 43.1 | 48.8 | 0.88x |
| fild_fistp | 63.1 | 79.1 | 0.80x |
| fld_fsubp | 58.1 | 61.9 | 0.94x |
| fsin | 1394.7 | 1732.2 | 0.81x |
| fcos | 1395.3 | 1730.9 | 0.81x |
| fsincos | 1999.7 | 1898.8 | 1.05x |
| fptan | 2010.9 | 1920.6 | 1.05x |
| f2xm1 | 917.2 | 790.0 | 1.16x |
| fyl2x | 1359.4 | 1112.5 | 1.22x |
| fpatan | 1415.0 | 1294.4 | 1.09x |

| Voice engine | Voices | Cycles a frame | Cycles a voice | Job hash |
|---|---|---|---|---|
| warm | 17.0 | 29020 | 1707 | 17842740 |
| l1d | 17.0 | 30320 | 1783 | 17842740 |
| mem | 17.0 | 127840 | 7520 | 17842740 |
| warm | 11.0 | 20940 | 1903 | 09d439d6 |
| l1d | 11.0 | 22420 | 2038 | 09d439d6 |
| mem | 11.0 | 98800 | 8981 | 09d439d6 |

## Kit rt2 (2026-12-17)

MvC2 heavy fight with sound effects, two runs each, the same picture in all four:

| Setup | fps | Wall time |
|---|---|---|
| natives as in rt1 | 51.0, 51.0 | 37.28 s, 37.29 s |
| `mvmatmulb` on, `transpose4` off (the defaults since) | 51.7, 51.7 | 36.81 s, 36.80 s |

x87 operations that changed after rt1, in cycles:

| Operation | Tier 1, rt1 | Tier 1, rt2 | Tier 2, rt1 | Tier 2, rt2 |
|---|---|---|---|---|
| fiadd m32 | 861.2 | 48.8 | 51.2 | 51.9 |
| fisub m32 | 867.8 | 48.8 | 52.5 | 52.5 |
| fimul m32 | 960.6 | 40.0 | 41.9 | 42.5 |
| fidiv m32 | 1285.3 | 81.2 | 72.5 | 73.1 |
| fiadd m16 | 865.3 | 48.8 | 52.5 | 52.5 |
| fsqrt | 151.9 | 152.5 | 630.6 | 315.0 |
| frndint | 264.1 | 260.0 | 547.5 | 35.6 |

## Kit rt3 (2026-12-17)

MvC2 heavy fight with sound effects, two runs each, the same picture in all four:

| Setup | fps | Wall time | Sound hash |
|---|---|---|---|
| tier 1 | 51.8, 51.8 | 36.73 s, 36.72 s | a344d073 in both |
| tier 2 (`funitir funitasync`) | 41.5, 41.5 | 46.80 s, 46.84 s | d161d6e6, cfe526e6 (GPU timing, see below) |

The sound hash follows the real-time GPU thread, not the tier: tier 1 also gave d161d6e6 once in Cemu, and with that thread
off (`nogputhread`, kit snd1 in Cemu) six runs, two of tier 1 and four of tier 2, gave one picture and one sound hash.

Every timed row ends in the interpreter's state, status flags included: the flag differences of some x87 and SSE rows
under Cemu are Cemu's. 21 of the 29 listed routines were captured. 2893c0 and 289510 write GPU registers: the bench's
interpreter pass does that for real, the guest then reported a GPU error and the capture ended. No number yet for
28cf00, 287ee0, 2846c0, 2b2a2a, 287620, 289c90, 289ea0 (2890c0: see rt2).

The "+ natives" columns have every installed native on, also those that are off by default (`mvsetvs`).

| Routine | Native | Guest instructions | Tier 1 | Tier 2 | Tier 1 + natives | Tier 2 + natives |
|---|---|---|---|---|---|---|
| 2837a0 | - | 8 | 1100 | 1320 (0.83x) | - | - |
| 283960 | - | 131 | 13000 | 13020 (1.00x) | 5180 (2.51x) | 5140 (2.53x) |
| 285d60 | - | 334 | 17340 | 18700 (0.93x) | 12540 (1.38x) | 13880 (1.25x) |
| 285e70 | - | 12 | 1380 | - | - | - |
| 286260 | - | 457 | 20780 | 20320 (1.02x) | 14320 (1.45x) | 14660 (1.42x) |
| 2868d0 | - | 25 | 1500 | 1580 (0.95x) | - | - |
| 286a50 | - | 124 | 4280 | 5340 (0.80x) | - | - |
| 286c70 | - | 152 | 4060 | 5420 (0.75x) | - | - |
| 287760 | - | 74 | 2380 | 2560 (0.93x) | - | - |
| 287c60 | - | 25 | 1580 | 1660 (0.95x) | - | - |
| 287d70 | - | 34 | 1580 | 1760 (0.90x) | - | - |
| 287e60 | - | 151 | 5420 | 4980 (1.09x) | 7080 (0.77x) | 7180 (0.75x) |
| 288130 | mvsetvs | 313 | 7920 | 7840 (1.01x) | 10800 (0.73x) | 10760 (0.74x) |
| 289890 | - | 11 | 1080 | 1300 (0.83x) | - | - |
| 28a440 | mvmatmulb | 68 | 10500 | - | 2760 (3.80x) | 2740 (3.83x) |
| 28bc30 | - | 158 | 2980 | 3520 (0.85x) | - | - |
| 28c000 | - | 8 | 980 | 1520 (0.64x) | - | - |
| 28c7a0 | - | 35 | 1660 | 1840 (0.90x) | - | - |
| 28cae0 | - | 20 | 1460 | 1500 (0.97x) | - | - |

| x87 operation | Tier 1, cycles | Tier 2, cycles | Tier 2 against tier 1 |
|---|---|---|---|
| fadd_m32 | 41.2 | 46.9 | 0.88x |
| fsub_m32 | 41.9 | 46.9 | 0.89x |
| fmul_m32 | 40.6 | 38.1 | 1.07x |
| fdiv_m32 | 74.4 | 68.8 | 1.08x |
| fadd_m64 | 55.0 | 53.8 | 1.02x |
| fmul_m64 | 45.6 | 41.2 | 1.11x |
| fdiv_m64 | 80.0 | 72.5 | 1.10x |
| fiadd_m32 | 48.1 | 50.6 | 0.95x |
| fisub_m32 | 48.1 | 51.9 | 0.93x |
| fimul_m32 | 40.0 | 42.5 | 0.94x |
| fidiv_m32 | 81.2 | 71.9 | 1.13x |
| fiadd_m16 | 48.1 | 51.9 | 0.93x |
| fidiv_m16 | 81.9 | 73.8 | 1.11x |
| ficom_m32 | 40.6 | 38.8 | 1.05x |
| fadd_st1 | 42.5 | 36.2 | 1.17x |
| fmul_st1 | 33.1 | 26.9 | 1.23x |
| fxch | 8.1 | 0.0 | - |
| fchs | 8.1 | 3.1 | 2.60x |
| fsqrt | 151.9 | 226.2 | 0.67x |
| frndint | 18.1 | 35.6 | 0.51x |
| rnd_near | 69.4 | 78.1 | 0.89x |
| rnd_down | 76.2 | 106.9 | 0.71x |
| rnd_up | 76.2 | 113.1 | 0.67x |
| rnd_chop | 83.1 | 96.2 | 0.86x |
| fcom_fnstsw | 35.6 | 35.0 | 1.02x |
| fld_fstp_m32 | 43.1 | 48.1 | 0.90x |
| fild_fistp | 62.5 | 76.9 | 0.81x |
| fld_fsubp | 58.1 | 61.9 | 0.94x |
| fsin | 1391.2 | 1711.2 | 0.81x |
| fcos | 1396.2 | 1705.0 | 0.82x |
| fsincos | 1997.5 | 1881.9 | 1.06x |
| fptan | 2005.0 | 1903.1 | 1.05x |
| f2xm1 | 929.4 | 784.4 | 1.18x |
| fyl2x | 1362.5 | 1102.5 | 1.24x |
| fpatan | 1421.9 | 1294.4 | 1.10x |

| sse operation | Tier 1, cycles | Tier 2, cycles | Tier 2 against tier 1 |
|---|---|---|---|
| movaps_rr | 8.1 | 15.6 | 0.52x |
| movaps_load | 15.0 | 22.5 | 0.67x |
| movaps_store | 21.9 | 30.0 | 0.73x |
| movups_load | 13.8 | 23.1 | 0.59x |
| movups_store | 18.8 | 28.1 | 0.67x |
| movntps | 21.9 | 30.0 | 0.73x |
| movss_rr | 1.9 | 10.0 | 0.19x |
| movss_load | 7.5 | 18.8 | 0.40x |
| movss_store | 1.9 | 23.1 | 0.08x |
| movlps_load | 15.0 | 23.8 | 0.63x |
| movlps_store | 16.2 | 24.4 | 0.67x |
| movhps_load | 15.0 | 23.8 | 0.63x |
| movhps_store | 15.6 | 24.4 | 0.64x |
| movhlps | 15.6 | 20.6 | 0.76x |
| movlhps | 15.0 | 20.6 | 0.73x |
| shufps_rr | 15.0 | 20.0 | 0.75x |
| shufps_m | 18.8 | 28.1 | 0.67x |
| unpcklps_rr | 15.6 | 20.6 | 0.76x |
| unpcklps_m | 18.8 | 28.1 | 0.67x |
| unpckhps_rr | 15.0 | 20.0 | 0.75x |
| addps_rr | 61.2 | 63.1 | 0.97x |
| addps_m | 72.5 | 75.0 | 0.97x |
| addss_rr | 23.8 | 27.5 | 0.86x |
| addss_m | 30.6 | 33.8 | 0.91x |
| subps_rr | 61.9 | 63.1 | 0.98x |
| subps_m | 72.5 | 75.0 | 0.97x |
| subss_rr | 23.8 | 26.9 | 0.88x |
| subss_m | 30.6 | 33.8 | 0.91x |
| mulps_rr | 60.6 | 63.1 | 0.96x |
| mulps_m | 71.9 | 75.6 | 0.95x |
| mulss_rr | 24.4 | 26.9 | 0.91x |
| mulss_m | 30.6 | 34.4 | 0.89x |
| divps_rr | 126.2 | 128.8 | 0.98x |
| divps_m | 138.1 | 140.6 | 0.98x |
| divss_rr | 40.0 | 42.5 | 0.94x |
| divss_m | 45.0 | 48.8 | 0.92x |
| minps_rr | 79.4 | 82.5 | 0.96x |
| minps_m | 93.1 | 96.2 | 0.97x |
| minss_rr | 23.1 | 25.6 | 0.90x |
| minss_m | 31.2 | 34.4 | 0.91x |
| maxps_rr | 78.8 | 81.2 | 0.97x |
| maxps_m | 93.1 | 95.6 | 0.97x |
| maxss_rr | 22.5 | 25.0 | 0.90x |
| maxss_m | 31.2 | 33.8 | 0.93x |
| subps_self | 107.5 | 110.0 | 0.98x |
| addps_chop | 1031.2 | 1051.2 | 0.98x |
| mulps_ftz | 1006.9 | 1027.5 | 0.98x |
| sqrtps | 975.6 | 982.5 | 0.99x |
| sqrtss | 328.1 | 336.2 | 0.98x |
| sqrtss_m | 335.6 | 345.0 | 0.97x |
| rsqrtps | 1058.8 | 1066.2 | 0.99x |
| rsqrtss | 348.8 | 356.2 | 0.98x |
| rsqrtss_m | 355.0 | 364.4 | 0.97x |
| rcpps | 352.5 | 360.0 | 0.98x |
| rcpss | 171.2 | 179.4 | 0.95x |
| rcpss_m | 178.8 | 188.1 | 0.95x |
| sqrtps_up | 1220.6 | 1246.2 | 0.98x |
| cmpeqps | 74.4 | 77.5 | 0.96x |
| cmpltps | 74.4 | 78.1 | 0.95x |
| cmpleps | 75.0 | 78.1 | 0.96x |
| cmpunordps | 69.4 | 72.5 | 0.96x |
| cmpneqps | 77.5 | 80.6 | 0.96x |
| cmpnltps | 76.2 | 79.4 | 0.96x |
| cmpnleps | 76.9 | 80.0 | 0.96x |
| cmpordps | 75.0 | 78.1 | 0.96x |
| cmpleps_self | 81.9 | 85.0 | 0.96x |
| cmpltps_self | 78.1 | 81.2 | 0.96x |
| cmpltss | 23.8 | 26.2 | 0.90x |
| cmpleps_m | 91.9 | 93.1 | 0.99x |
| andps_rr | 11.9 | 14.4 | 0.83x |
| andnps_rr | 11.9 | 15.0 | 0.79x |
| orps_rr | 11.9 | 14.4 | 0.83x |
| xorps_rr | 11.9 | 15.0 | 0.79x |
| andps_m | 18.8 | 21.2 | 0.88x |
| cvtsi2ss_rr | 106.9 | 115.0 | 0.93x |
| cvtsi2ss_m | 109.4 | 123.1 | 0.89x |
| cvttss2si_rr | 88.8 | 96.2 | 0.92x |
| cvttss2si_m | 81.2 | 96.2 | 0.84x |
| cvtss2si_rr | 96.9 | 104.4 | 0.93x |
| cvtss2si_up | 613.1 | 630.6 | 0.97x |
| cvtsi2ss_up | 600.6 | 626.2 | 0.96x |
| lahf_add | 305.0 | 311.2 | 0.98x |
| ucomiss_rr | -36.2 | -24.4 | - |
| ucomiss_m | -33.8 | -17.5 | - |
| comiss_rr | -36.2 | -25.0 | - |
| ucomiss_self | -36.2 | -23.1 | - |
| movmskps | 6.9 | 15.6 | 0.44x |
| emms | 3.1 | 0.6 | 5.00x |
| cvtpi2ps | 534.4 | 553.8 | 0.97x |
| cvtps2pi | 613.1 | 633.8 | 0.97x |
| cvttps2pi | 606.2 | 626.9 | 0.97x |
| stmxcsr | 301.9 | 319.4 | 0.95x |
| ldmxcsr | 280.0 | 299.4 | 0.94x |
| sfence | 0.6 | -0.6 | - |
| prefetch | 0.6 | 0.0 | - |
| movq_rr | 6.9 | 2.5 | 2.75x |
| movq_load | 12.5 | 4.4 | 2.86x |
| movq_store | 16.9 | 13.1 | 1.29x |
| movntq | 16.9 | 13.1 | 1.29x |
| movd_rm | 11.9 | 3.1 | 3.80x |
| pshufw_rr | 9.4 | 3.8 | 2.50x |
| pshufw_m | 16.2 | 11.9 | 1.37x |
| punpcklwd | 10.6 | 6.9 | 1.55x |
| punpckhwd | 11.2 | 6.2 | 1.80x |
| punpckldq | 8.8 | 1.9 | 4.67x |
| punpckhdq | 9.4 | 2.5 | 3.75x |
| punpckldq_m | 15.0 | 4.4 | 3.43x |
| pand | 10.0 | 4.4 | 2.29x |
| por | 10.6 | 4.4 | 2.43x |
| pxor | 10.6 | 5.0 | 2.12x |

## Kit nm1 (2026-12-17)

MvC2 heavy fight with sound effects, two runs each. Marker `nomask`: fastmem loads, and tier 1's bare stores, index the
window with the guest address itself (no mask instruction); off by default. The same picture in all eight runs.

| Setup | fps_win | Wall time | Against the mask |
|---|---|---|---|
| tier 1 | 51.7, 51.6 | 36.77 s, 36.78 s | - |
| tier 1, `nomask` | 52.6, 52.8 | 36.37 s, 36.48 s | +2.0 % fps_win |
| tier 2 (`funitir funitasync`) | 41.6, 41.6 | 46.79 s, 46.76 s | - |
| tier 2, `nomask` | 41.8, 41.9 | 46.74 s, 46.68 s | +0.6 % fps_win |

Tier 2 gains less: its stores keep the mask and the page check. Not one load on the console met the mirror ("0 loads
masked again").

The seven routines rt3 left without a number (cycles per call, L1 data cache emptied; as rt1). 2846c0: no number, its
capture runs into the kernel's thunks (eip 8f000454), which the bench's interpreter pass does not reach.

| Routine | Guest instructions | Tier 1 | Tier 2 | Tier 1 + natives | Tier 2 + natives |
|---|---|---|---|---|---|
| 287620 | 136 | 2180 | 2420 (0.90x) | 2180 (1.00x) | 2420 (0.90x) |
| 287ee0 | 210 | 3100 | 3400 (0.91x) | 3900 (0.79x) | 4240 (0.73x) |
| 289c90 | 92 | 1920 | 2280 (0.84x) | 1920 (1.00x) | 2280 (0.84x) |
| 289ea0 | 41 | 1520 | 2160 (0.70x) | 1520 (1.00x) | 2160 (0.70x) |
| 28cf00 | 1148 | 12200 | 14940 (0.82x) | 16560 (0.74x) | 18540 (0.66x) |
| 2b2a2a | 18650 | 111340 | 91280 (1.22x) | 110200 (1.01x) | 110200 (1.01x) |

The natives these reach (4 in 287ee0, 3 in 28cf00) are slower than tier 1's code with the cache emptied; 2b2a2a's one
native gains only with all caches emptied (375460 -> 252020 cycles). 2b2a2a is the only routine where tier 2 is faster.

## Kit hm1 (2026-12-17)

Halo, the ship state (save-2970), 30 s of game time, two runs each. Marker `slowmirror`: the old paths, where with window
views MMX / SSE accesses, short string copies and tier 2's stores reach the RAM mirror through C. The same picture in all
eight runs (v600 48b31422, v1200 c6fbef86, v1800 ed6e2e6b).

| Setup | fps_win | Wall time | Slow writes a 5 s (median) | Against the old paths |
|---|---|---|---|---|
| tier 1, `slowmirror` | 17.2, 17.1 | 41.45 s, 41.52 s | 706 k | - |
| tier 1 | 18.0, 18.0 | 40.04 s, 40.08 s | 13 k | +5.0 % fps_win, -3.5 % wall |
| tier 2 (`funitir funitasync`), `slowmirror` | 12.2, 12.2 | 55.89 s, 55.98 s | 3.2 M | - |
| tier 2 | 13.5, 13.5 | 51.52 s, 51.45 s | 10 k | +10.7 % fps_win, -8.0 % wall |

Tier 2's time over the scene against tier 1: +35 % before, +29 % after. Kit mm1 (MvC2, the same change) is the check
that the fight did not get slower.

## Kit mm1 (2026-12-17)

MvC2 heavy fight with sound effects, kit hm1's change (tier 2 stores to the kernel window inline; MvC2 has no window
views). The same picture in all six runs.

| Setup | fps_win | Wall time |
|---|---|---|
| tier 1 | 51.8, 51.9 | 36.73 s, 36.68 s |
| tier 2, `slowmirror` | 41.7, 41.6 | 46.76 s, 46.75 s |
| tier 2 | 41.9, 42.0 | 46.49 s, 46.34 s (-0.7 %) |
