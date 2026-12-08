#pragma once
// common building blocks of the real-space solver (evolve_strang.cpp)
//   drift : psi <- Kx Ky Kz psi,  K = Cayley form of exp(i hbar dt/2 d^2/dx^2)  (kinetic term over dt)
//   kick  : psi <- exp(-i dt V/hbar) psi                                        (potential term over dt)
// dt may be negative (time reversal; the middle substep of S4).

#include "sch_3d.h"

namespace strang {

void drift(wf_complex *psi, double dt, run_param & tr);
void kick(wf_complex *psi, const wf_real *pot, double dt, run_param & tr);

} // namespace strang
