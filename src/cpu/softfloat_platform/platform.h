/* SoftFloat 3e platform configuration for this project (host and Wii U builds). */
#pragma once
#if __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define LITTLEENDIAN 1
#endif
#define INLINE inline
#define THREAD_LOCAL /* one guest CPU per thread; plain globals */
#define SOFTFLOAT_FAST_INT64
#define SOFTFLOAT_FAST_DIV32TO16
#define SOFTFLOAT_FAST_DIV64TO32
#define SOFTFLOAT_ROUND_ODD
#define INLINE_LEVEL 5
