#include "sch_3d.h"
#include "prototype.h"


void evolve_spectral(wf_complex *psi, sch_moment & mom, run_param & tr)
{
  static bool is_first_call = true;
  static fft::plan_type plan_forward;
  static fft::plan_type plan_backward;

  auto *buf = reinterpret_cast<fft::complex_type*>(psi);

  if(is_first_call) {
    plan_forward  = fft::plan_dft_3d(tr.nmesh_x, tr.nmesh_y, tr.nmesh_z, buf, buf, FFTW_FORWARD, FFTW_ESTIMATE);
    plan_backward = fft::plan_dft_3d(tr.nmesh_x, tr.nmesh_y, tr.nmesh_z, buf, buf, FFTW_BACKWARD, FFTW_ESTIMATE);

    is_first_call = false;
  }

  // advance potential term by dtime/2
  wf_real delta_phase = -0.5*tr.dtime/tr.hbar;
#pragma omp parallel for schedule(auto)
  for(int32_t im=0;im<tr.nmesh_p;im++) {
    double angle = mom.pot[im]*delta_phase;
    wf_complex exp_angle = static_cast<wf_complex>(std::polar(1.0, angle));
    psi[im] *= exp_angle;
  }

  // advance kinetic term by dtime
  fft::execute(plan_forward);

  wf_real kin_fac = -0.5 * tr.hbar * tr.dtime;
  wf_real Lx = tr.xmax - tr.xmin;
  wf_real Ly = tr.ymax - tr.ymin;
  wf_real Lz = tr.zmax - tr.zmin;
#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ix=0;ix<tr.nmesh_x;ix++) {
    for(int32_t iy=0;iy<tr.nmesh_y;iy++) {
      for(int32_t iz=0;iz<tr.nmesh_z;iz++) {
        wf_real kx = kfreq(ix, tr.nmesh_x, Lx);
        wf_real ky = kfreq(iy, tr.nmesh_y, Ly);
        wf_real kz = kfreq(iz, tr.nmesh_z, Lz);

        int64_t imesh = iz + tr.nmesh_z*(iy + tr.nmesh_y*ix);

        wf_real angle = kin_fac* (kx*kx + ky*ky + kz*kz);
        // wf_complex exp_angle = polar(1.0, angle);
        // buf[imesh] = buf[imesh]*exp_angle;
        wf_real cs = cos(angle);
        wf_real sn = sin(angle);

        wf_real re = buf[imesh][0]*cs - buf[imesh][1]*sn;
        wf_real im = buf[imesh][0]*sn + buf[imesh][1]*cs;

        buf[imesh][0] = re;
        buf[imesh][1] = im;
      }
    }
  }

  fft::execute(plan_backward);

  // Normalize the fft operation
  wf_real ninv = 1.0/(tr.nmesh_x*tr.nmesh_y*tr.nmesh_z);
#pragma omp parallel for schedule(auto)
  for(int64_t im=0;im<tr.nmesh_p;im++){
    psi[im] *= ninv;
  }

  // advance potential term by dtime/2 again
#pragma omp parallel for schedule(auto)
  for(int32_t im=0;im<tr.nmesh_p;im++) {
    double angle = mom.pot[im]*delta_phase;
    wf_complex exp_angle = static_cast<wf_complex>(std::polar(1.0, angle));
    psi[im] *= exp_angle;
  }

}
