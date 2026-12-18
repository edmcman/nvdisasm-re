// SM89 MUFU fixed-point models: docs/hardware-facts.md and research/mufu/.
#pragma once
#include <bit>
#include <cstdint>
#include "sass/reciprocal_coefficients.hpp"
#include "sass/root_exp_coefficients.hpp"
#include "sass/softfloat.hpp"

namespace sass::mufu {
// Hardware-recovered coefficients: constant / 2^25, linear / 2^20, quadratic / 2^22.
inline constexpr int64_t COEFFICIENTS[64][3] = {
    {0, 25737, -14},
    {823463, 25730, -48},
    {1646436, 25706, -76},
    {2468414, 25668, -110},
    {3288906, 25613, -137},
    {4107418, 25544, -171},
    {4923453, 25459, -201},
    {5736526, 25358, -229},
    {6546141, 25243, -262},
    {7351816, 25112, -292},
    {8153060, 24966, -322},
    {8949394, 24805, -352},
    {9740335, 24629, -381},
    {10525413, 24438, -410},
    {11304145, 24233, -441},
    {12076070, 24013, -470},
    {12840725, 23778, -497},
    {13597643, 23529, -525},
    {14346367, 23266, -553},
    {15086452, 22989, -581},
    {15817450, 22698, -608},
    {16538916, 22394, -637},
    {17250422, 22076, -664},
    {17951542, 21744, -688},
    {18641840, 21400, -715},
    {19320916, 21042, -738},
    {19988350, 20672, -763},
    {20643746, 20290, -790},
    {21286703, 19895, -812},
    {21916841, 19489, -839},
    {22533776, 19070, -859},
    {23137138, 18640, -881},
    {23726565, 18199, -904},
    {24301698, 17747, -926},
    {24862194, 17284, -946},
    {25407711, 16811, -967},
    {25937924, 16328, -988},
    {26452518, 15834, -1004},
    {26951170, 15332, -1025},
    {27433593, 14820, -1043},
    {27899488, 14299, -1059},
    {28348583, 13769, -1074},
    {28780594, 13232, -1093},
    {29195273, 12686, -1107},
    {29592364, 12133, -1123},
    {29971632, 11572, -1136},
    {30332846, 11004, -1148},
    {30675788, 10430, -1162},
    {31000253, 9849, -1172},
    {31306042, 9263, -1185},
    {31592974, 8671, -1196},
    {31860879, 8073, -1203},
    {32109590, 7471, -1213},
    {32338961, 6864, -1220},
    {32548845, 6254, -1230},
    {32739132, 5639, -1236},
    {32909694, 5021, -1242},
    {33060432, 4400, -1247},
    {33191257, 3776, -1250},
    {33302087, 3151, -1258},
    {33392857, 2523, -1260},
    {33463517, 1893, -1260},
    {33514014, 1263, -1263},
    {33544326, 632, -1265}};

inline int64_t retained_square(uint32_t local, int width) {
  const int low_bits = width - 7;
  const int64_t high = local >> low_bits, low = local & ((1 << low_bits) - 1);
  int64_t square = 2 * high * high;
  for (int bit = 0; bit < 7; ++bit) {
    const int shift = low_bits - 2 - bit;
    square += ((high >> bit) & 1) * (shift >= 0 ? low >> shift : low << -shift);
  }
  return square;
}

inline uint32_t normalize(uint64_t accumulator, int fractional) {
  if (!accumulator) return 0;
  const int leading = 63 - std::countl_zero(uint64_t(accumulator));
  const uint64_t significand = leading >= 23 ? uint64_t(accumulator) >> (leading - 23) : uint64_t(accumulator) << (23 - leading);
  return uint32_t(leading - fractional + 127) << 23 | uint32_t(significand & 0x7fffff);
}

inline uint32_t tanh32(uint32_t bits) {
  const uint32_t magnitude = bits & 0x7fffffff, sign = bits ^ magnitude;
  if (magnitude < 0x3b800000) return bits;
  if (magnitude >= 0x41000000) return magnitude > 0x7f800000 ? 0x7fffffff : sign | 0x3f800000;
  static constexpr int64_t coefficients[][3] = {
    {131072, 16384, -2},
    {262140, 32766, -12},
    {524248, 65524, -104},
    {1048236, 65476, -164},
    {1571716, 65394, -220},
    {2094424, 130584, -1272},
    {3136536, 129952, -1776},
    {4172596, 129064, -2236},
    {5200620, 127944, -2704},
    {6218744, 126592, -3160},
    {7225152, 125012, -3564},
    {8218080, 246544, -16552},
    {10157208, 238240, -19296},
    {12024448, 228572, -21488},
    {13809984, 217804, -23152},
    {15506000, 412568, -98592},
    {18609312, 362992, -100608},
    {21312208, 312504, -96608},
    {23619344, 264088, -88688},
    {25555088, 219688, -78584},
    {27155824, 180408, -67824},
    {28463888, 146536, -57152},
    {29522280, 118004, -47384},
    {30371904, 94360, -38736},
    {31049608, 75040, -31376},
    {31587440, 59400, -25152},
    {32012536, 46864, -20072},
    {32347456, 36874, -15946},
    {32610690, 28942, -12590},
    {32817162, 22674, -9898},
    {32978842, 17746, -7784},
    {33105314, 13870, -6094},
    {33204138, 10835, -4776},
    {33281310, 8457, -3734},
    {33341530, 6599, -2920},
    {33388508, 5146, -2278},
    {33425140, 4012, -1778},
    {33453696, 3127, -1386},
    {33475954, 2437, -1082},
    {33493296, 1899, -842},
    {33506810, 1479, -654},
    {33517338, 1152, -508},
    {33525540, 897, -394},
    {33532000, 2636, -3504},
    {33546176, 972, -1296},
    {33551392, 356, -464},
    {33553312, 132, -176},
    {33554024, 48, -64},
    {33554280, 20, -32},
    {33554376, 8, -16},
    {33554408, 4, -8},
  };
  static constexpr uint32_t first[] = {0, 1, 2, 3, 5, 7, 11, 15, 19, 27, 43};
  static constexpr uint32_t shift[] = {6, 6, 6, 5, 5, 4, 4, 4, 3, 2, 3};
  const uint32_t index = (magnitude >> 23) - 119;
  const uint32_t offset = (bits & 0x7fffff) >> shift[index], local = offset & 0x1ffff;
  const auto [a, b, c] = coefficients[first[index] + (offset >> 17)];
  return sign | normalize((a << 14) + b * local + c * retained_square(local, 17), 39);
}

// The positive result word at an integer first-quadrant offset in [0, 2^23).
inline uint32_t reduced_sine(uint32_t offset) {
  const int64_t segment = offset >> 17, local = offset & 0x1ffff, square = retained_square(local, 17);
  const auto [a, b, c] = COEFFICIENTS[segment];
  const int64_t accumulator = (a << 12) + b * local + c * square;
  return normalize(accumulator, 37);
}

// F32 SIN/COS bits; source modifiers are applied by the caller. The argument is in turns.
inline uint32_t sincos(uint32_t bits, bool cosine) {
  const uint32_t exponent = bits >> 23 & 255;
  if (exponent == 255) return 0x7fffffff;
  // significand * 2^(exponent-150), scaled by 2^25 and truncated.
  uint32_t phase = 0;
  if (exponent != 0 && exponent >= 102 && exponent < 150) {
    const uint64_t significand = 1u << 23 | (bits & 0x7fffff);
    const int shift = int(exponent) - 125;
    phase = uint32_t((shift >= 0 ? significand << shift : significand >> -shift) & 0x1ffffff);
  }
  if (cosine) phase = (phase + (1u << 23)) & 0x1ffffff;
  const uint32_t quadrant = phase >> 23;
  uint32_t offset = phase & 0x7fffff;
  if (quadrant & 1) offset ^= 0x7fffff;
  const bool negative = (quadrant >= 2) ^ (!cosine && (bits >> 31));
  return reduced_sine(offset) | uint32_t(negative) << 31;
}

inline uint32_t polynomial(const int64_t table[][3], uint32_t fraction) {
  const auto [a, b, c] = table[fraction >> 17];
  const uint32_t local = fraction & 0x1ffff;
  return (a + b * local + c * retained_square(local, 17)) >> 17;
}

inline uint32_t sqrt32(uint32_t bits) {
  const uint32_t magnitude = bits & 0x7fffffff;
  if (magnitude < 0x800000) return bits & 0x80000000;
  if (bits > 0x7f800000) return 0x7fffffff;
  if (bits == 0x7f800000) return bits;
  const int exponent = int(bits >> 23) + 127;
  return ((exponent >> 1) << 23) + polynomial(SQRT32, ((exponent & 1) << 23) | (bits & 0x7fffff));
}

inline uint32_t ex2(uint32_t bits) {
  const uint32_t magnitude = bits & 0x7fffffff;
  if (magnitude > 0x7f800000) return 0x7fffffff;
  if (magnitude >= 0x43000000) return bits >> 31 ? 0 : 0x7f800000;
  const int exponent = int(magnitude >> 23) - 127;
  if (exponent < -23) return 0x3f800000;
  const int significand = (magnitude & 0x7fffff) | 0x800000;
  const int fixed = exponent < 0 ? significand >> -exponent : significand << exponent;
  // Negative nonintegral fixed-point arguments complement the fraction.
  const int argument = bits >> 31 ? -fixed - int((fixed & 0x7fffff) != 0) : fixed;
  const int biased = (argument >> 23) + 127;
  if (biased <= 0) return 0;
  return (uint32_t(biased) << 23) + polynomial(EX232, argument & 0x7fffff);
}

inline uint16_t root_exp16(uint16_t bits, bool root) {
  using namespace softfloat;
  const auto x = unpack<16>(bits);
  if (x.kind == NaN) return 0x7fff;
  const uint32_t wide = x.kind == Inf ? inf<32>(x.term.sign) : pack<32>(x.term, RN, x.term.sign);
  const auto y = unpack<32>(root ? sqrt32(wide) : ex2(wide));
  if (y.kind == NaN) return 0x7fff;
  if (y.kind == Inf || (y.kind == Finite && msb(y.term.sig) + y.term.exp > bias<16>()))
    return inf<16>(y.term.sign);
  return pack<16>(y.term, RZ, y.term.sign);
}

inline softfloat::u128 square_root(softfloat::u128 value) {
  softfloat::u128 result = 0, bit = softfloat::u128(1) << 126;
  while (bit > value) bit >>= 2;
  while (bit) {
    if (value >= result + bit) value -= result + bit, result = (result >> 1) + bit;
    else result >>= 1;
    bit >>= 2;
  }
  return result;
}

template <int W> inline uint64_t reciprocal(uint64_t bits, bool rsq) {
  using namespace softfloat;
  const auto x = unpack<W>(bits);
  const uint64_t sign = uint64_t(x.term.sign) << (W - 1);
  const uint64_t canonical = (uint64_t(1) << (W - 1)) - 1;
  if (x.kind == NaN) return canonical;
  const bool subnormal = W != 16 && !(bits & (exponents<W>() << Format<W>::M));
  if (x.kind == Zero || subnormal) return inf<W>(x.term.sign);
  if (rsq && x.term.sign) return canonical;
  if (x.kind == Inf) return sign;
  u128 significand;
  int exponent;
  if constexpr (W != 16) {
    const int fraction_bits = W == 32 ? 23 : 20;
    const uint32_t fraction = uint32_t(W == 32 ? bits : bits >> 32) & ((1 << fraction_bits) - 1);
    const int input_exponent = int(bits >> Format<W>::M & exponents<W>()) - bias<W>();
    const int parity = rsq ? input_exponent & 1 : 0;
    const int width = fraction_bits - (rsq ? 6 : 7), segment = fraction >> width;
    const int64_t local = fraction & ((1 << width) - 1);
    const int64_t (*coefficients)[3] = W == 32 ? (rsq ? RSQ32[parity] : RCP32) : (rsq ? RSQ64[parity] : RCP64);
    const auto [a, b, c] = coefficients[segment];
    significand = !fraction && !parity ? int64_t(1) << 57 :
                  (a << 15) + b * local + c * retained_square(uint32_t(local), width) * 4;
    exponent = -57 - (rsq ? (input_exponent - parity) / 2 : input_exponent);
  } else {
    auto t = x.term;
    const int zeros = std::countr_zero(uint64_t(t.sig));
    t.sig >>= zeros, t.exp += zeros;
    if (rsq) {
      if (t.exp % 2) t.sig <<= 1, --t.exp;
      significand = square_root((u128(1) << 120) / t.sig);
      exponent = -60 - t.exp / 2;
    } else {
      significand = (u128(1) << 120) / t.sig;
      exponent = -120 - t.exp;
    }
  }
  if constexpr (W == 16)
    if (msb(significand) + exponent > bias<W>()) return inf<W>(x.term.sign);
  uint64_t result = pack<W>({rsq ? 0 : x.term.sign, significand, exponent}, W == 32 ? RN : RZ, 0);
  if constexpr (W == 16)
    if (rsq && (bits & 0x7ff) == 0x713) ++result;
  if constexpr (W != 16)
    if (!(result & (exponents<W>() << Format<W>::M))) result &= uint64_t(1) << (W - 1);
  return result;
}
}  // namespace sass::mufu
