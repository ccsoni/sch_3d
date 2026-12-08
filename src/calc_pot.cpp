#include "sch_3d.h"
#include "prototype.h"
#include <cmath>

void calc_pot_harmonic(sch_moment & mom, run_param & tr)
{
  const wf_real omega2 = 4.0;

#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ix=0;ix<tr.nmesh_x;ix++){
    for(int32_t iy=0;iy<tr.nmesh_y;iy++) {
      for(int32_t iz=0;iz<tr.nmesh_z;iz++) {
        wf_real x = tr.xmin + (static_cast<wf_real>(ix) + 0.5) * tr.delta_x;
        wf_real y = tr.ymin + (static_cast<wf_real>(iy) + 0.5) * tr.delta_y;
        wf_real z = tr.zmin + (static_cast<wf_real>(iz) + 0.5) * tr.delta_z;

        int64_t im = iz + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        mom.pot[im] = static_cast<wf_real>(0.5*omega2*(x*x + y*y + z*z));
      }
    }
  }
}

void calc_pot_plummer(sch_moment & mom, run_param & tr)
{
  const wf_real rc = 0.5;
  // G = M = 1.0;

#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ix=0;ix<tr.nmesh_x;ix++){
    for(int32_t iy=0;iy<tr.nmesh_y;iy++) {
      for(int32_t iz=0;iz<tr.nmesh_z;iz++) {
        wf_real x = tr.xmin + (static_cast<wf_real>(ix) + 0.5) * tr.delta_x;
        wf_real y = tr.ymin + (static_cast<wf_real>(iy) + 0.5) * tr.delta_y;
        wf_real z = tr.zmin + (static_cast<wf_real>(iz) + 0.5) * tr.delta_z;

        wf_real r2    = x * x + y * y + z * z;
        wf_real r     = std::sqrt( r2 + rc * rc );
        wf_real inv_r = 1.0 / r;

        int64_t im = iz + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        mom.pot[im] = -1.0 * inv_r;
      }
    }
  }
}

void calc_pot_poisson(sch_moment & mom, sch_poisson & ps, run_param & tr)
{
#if defined(__POISSON_ISOLATED__)
  calc_pot_poisson_isolated(mom, ps, tr);
#elif defined(__POISSON_PERIODIC__)
  calc_pot_poisson_periodic(mom, ps, tr);
#else
#error "calc_pot_poisson : must define either of __POISSON_PERIODIC__ and __POISSON_ISOLATED__"
#endif
}

void calc_pot_poisson_periodic(sch_moment & mom, sch_poisson & ps, run_param & tr)
{
  if(ps.gk == nullptr || ps.fft_data == nullptr) {
    std::fprintf(stderr, "calc_pot_poisson_periodic : init_gk() has not been called.\n");
    std::exit(EXIT_FAILURE);
  }

  const int64_t nzc = tr.nmesh_z/2 + 1;
  const int64_t nzp = 2*nzc;   // padded length of the last dimension
  wf_real *fft_data = ps.fft_data;
  auto *fft_out = reinterpret_cast<fft::complex_type *>(fft_data);

  // making FFTW plans at the first call
  if(ps.plan_forward == nullptr) {
    ps.plan_forward  = fft::plan_dft_r2c_3d(tr.nmesh_x, tr.nmesh_y, tr.nmesh_z, fft_data, fft_out, FFTW_ESTIMATE);
    ps.plan_backward = fft::plan_dft_c2r_3d(tr.nmesh_x, tr.nmesh_y, tr.nmesh_z, fft_out, fft_data, FFTW_ESTIMATE);
  }

  // density -> padded buffer
#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ix=0; ix<tr.nmesh_x; ix++) {
    for(int32_t iy=0; iy<tr.nmesh_y; iy++) {
      for(int32_t iz=0; iz<tr.nmesh_z; iz++) {
        const int64_t row = iy + static_cast<int64_t>(tr.nmesh_y)*ix;
        const int64_t im = iz + tr.nmesh_z*row;
        const int64_t im_pad = iz + nzp*row;
        fft_data[im_pad] = mom.dens[im];
      }
    }
  }

  fft::execute(ps.plan_forward);

  // phi_hat = gk * rho_hat (gk includes the inverse FFT normalization)
#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ikx=0; ikx<tr.nmesh_x; ikx++) {
    for(int32_t iky=0; iky<tr.nmesh_y; iky++) {
      for(int32_t ikz=0; ikz<nzc; ikz++) {
        const int64_t row = iky + static_cast<int64_t>(tr.nmesh_y)*ikx;
        const int64_t ik = ikz + nzc*row;
        fft_out[ik][0] *= ps.gk[ik];
        fft_out[ik][1] *= ps.gk[ik];
      }
    }
  }

  fft::execute(ps.plan_backward);

  // padded buffer -> potential
#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ix=0; ix<tr.nmesh_x; ix++) {
    for(int32_t iy=0; iy<tr.nmesh_y; iy++) {
      for(int32_t iz=0; iz<tr.nmesh_z; iz++) {
        const int64_t row = iy + static_cast<int64_t>(tr.nmesh_y)*ix;
        const int64_t im = iz + tr.nmesh_z*row;
        const int64_t im_pad = iz + nzp*row;
        mom.pot[im] = fft_data[im_pad];
      }
    }
  }
}


void calc_pot_poisson_isolated(sch_moment & mom, sch_poisson & ps, run_param & tr)
{
  if(ps.gk == nullptr || ps.fft_data == nullptr) {
    std::fprintf(stderr, "calc_pot_poisson_isolated : init_gk() has not been called.\n");
    std::exit(EXIT_FAILURE);
  }

  const int32_t nx2 = 2*tr.nmesh_x;
  const int32_t ny2 = 2*tr.nmesh_y;
  const int32_t nz2 = 2*tr.nmesh_z;
  const int64_t nzc = nz2/2 + 1;
  const int64_t nzp = 2*nzc;
  wf_real *fft_data = ps.fft_data;
  auto *fft_out = reinterpret_cast<fft::complex_type *>(fft_data);

  // making FFTW plans at the first call
  if(ps.plan_forward == nullptr) {
    ps.plan_forward  = fft::plan_dft_r2c_3d(nx2, ny2, nz2, fft_data, fft_out, FFTW_ESTIMATE);
    ps.plan_backward = fft::plan_dft_c2r_3d(nx2, ny2, nz2, fft_out, fft_data, FFTW_ESTIMATE);
  }

  // density -> zero-padded buffer (the density occupies the lower octant)
#pragma omp parallel for schedule(auto) collapse(2)
  for(int32_t ix=0; ix<nx2; ix++) {
    for(int32_t iy=0; iy<ny2; iy++) {
      for(int64_t iz=0; iz<nzp; iz++) {
        const int64_t im_pad = iz + nzp*(iy + static_cast<int64_t>(ny2)*ix);
        if(ix < tr.nmesh_x && iy < tr.nmesh_y && iz < tr.nmesh_z) {
          const int64_t im = iz + tr.nmesh_z*(iy + static_cast<int64_t>(tr.nmesh_y)*ix);
          fft_data[im_pad] = mom.dens[im];
        } else {
          fft_data[im_pad] = 0.0;
        }
      }
    }
  }

  fft::execute(ps.plan_forward);

  // phi_hat = gk * rho_hat (gk is real; it includes the Green function and the inverse FFT normalization)
#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ikx=0; ikx<nx2; ikx++) {
    for(int32_t iky=0; iky<ny2; iky++) {
      for(int32_t ikz=0; ikz<nzc; ikz++) {
        const int64_t row = iky + static_cast<int64_t>(ny2)*ikx;
        const int64_t ik = ikz + nzc*row;
        fft_out[ik][0] *= ps.gk[ik];
        fft_out[ik][1] *= ps.gk[ik];
      }
    }
  }

  fft::execute(ps.plan_backward);

  // padded buffer (lower octant) -> potential
#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ix=0; ix<tr.nmesh_x; ix++) {
    for(int32_t iy=0; iy<tr.nmesh_y; iy++) {
      for(int32_t iz=0; iz<tr.nmesh_z; iz++) {
        const int64_t im = iz + tr.nmesh_z*(iy + static_cast<int64_t>(tr.nmesh_y)*ix);
        const int64_t im_pad = iz + nzp*(iy + static_cast<int64_t>(ny2)*ix);
        mom.pot[im] = fft_data[im_pad];
      }
    }
  }
}
