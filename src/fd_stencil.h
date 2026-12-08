#pragma once
// finite-difference 2nd derivative used by the real-space solver (evolve_strang.cpp)
// and by the kinetic energy in calc_energy, so that the diagnosed energy is the one
// conserved by the scheme.
//   __FD_POINTS__ = 3, 5 or 7 selects the stencil (default 3).

#include <cstdint>

#ifndef __FD_POINTS__
#define __FD_POINTS__ 3
#endif
#if __FD_POINTS__ != 3 && __FD_POINTS__ != 5 && __FD_POINTS__ != 7
#error "__FD_POINTS__ must be 3, 5 or 7."
#endif

namespace fd {

constexpr int32_t P = (__FD_POINTS__ - 1)/2;   // half width of the stencil

// 2nd derivative coefficients c_0..c_P (symmetric), multiplied by 1/dx^2
constexpr double coef[P+1] = {
#if __FD_POINTS__ == 3
  -2.0, 1.0
#elif __FD_POINTS__ == 5
  -5.0/2.0, 4.0/3.0, -1.0/12.0
#else
  -49.0/18.0, 3.0/2.0, -3.0/20.0, 1.0/90.0
#endif
};

} // namespace fd
