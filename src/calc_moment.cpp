#include "sch_3d.h"
#include "fd_stencil.h"
#include <cmath>

void calc_moment_husimi(wf_complex *psi, sch_moment & mom, run_param & tr)
{
  if(mom.dens == nullptr) {
    mom.dens = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    mom.flux_x = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    mom.flux_y = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    mom.flux_z = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
  }

  int32_t nfft = tr.nmesh_p/tr.nmesh_z/tr.nmesh_y;

  if ( mom.fft_buf_husimi == nullptr ) {


    mom.fft_buf_husimi = 
      static_cast<wf_complex *>(std::aligned_alloc(64, sizeof(wf_complex)*tr.nmesh_p*nfft));

    // initialize FFTW plan
    int32_t rank = 3;
    int32_t ndim[3] = {tr.nmesh_x, tr.nmesh_y, tr.nmesh_z};
    int32_t istride = nfft;
    int32_t ostride = nfft;
    int32_t idist = 1;
    int32_t odist = 1;
    const int32_t *inembed = NULL;
    const int32_t *onembed = NULL;

    mom.fft_plan_husimi =
    fft::plan_many_dft(rank, ndim, nfft,
                       (fft::complex_type *)mom.fft_buf_husimi, inembed, istride, idist,
                       (fft::complex_type *)mom.fft_buf_husimi, onembed, ostride, odist,
                       FFTW_FORWARD, FFTW_ESTIMATE
                      );
  }

  //auto fft_data =
  //  static_cast<wf_complex *>(std::aligned_alloc(64, sizeof(wf_complex)*tr.nmesh_p*nfft));
  wf_complex *fft_data = mom.fft_buf_husimi;

  wf_real delta3_xyz = tr.delta_x * tr.delta_y * tr.delta_z;
  wf_real sigma3_xyz = tr.sigma_x * tr.sigma_y * tr.sigma_z;
  const wf_real coef_fH
    = delta3_xyz / ( std::pow(2.0*MATH_PI, 1.5) * sigma3_xyz * static_cast<wf_real>(tr.nmesh_p) );
  
  // Prepare the table of momentum
  wf_real *px = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_x));
  wf_real *py = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_y));
  wf_real *pz = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_z));
  for ( int32_t i = 0; i < tr.nmesh_x; i++ ) {
    int32_t ks = ( i <= tr.nmesh_x/2 ) ? i : i - tr.nmesh_x;
    px[i] = tr.hbar * 2.0 * MATH_PI * ks / ( tr.nmesh_x * tr.delta_x );
  }
  for ( int32_t i = 0; i < tr.nmesh_y; i++ ) {
    int32_t ks = ( i <= tr.nmesh_y/2 ) ? i : i - tr.nmesh_y;
    py[i] = tr.hbar * 2.0 * MATH_PI * ks / ( tr.nmesh_y * tr.delta_y );
  }
  for ( int32_t i = 0; i < tr.nmesh_z; i++ ) {
    int32_t ks = ( i <= tr.nmesh_z/2 ) ? i : i - tr.nmesh_z;
    pz[i] = tr.hbar * 2.0 * MATH_PI * ks / ( tr.nmesh_z * tr.delta_z );
  }


  for(int64_t qm=0;qm<tr.nmesh_p;qm+=nfft) {

#pragma omp parallel for schedule(auto) collapse(3)
    for(int32_t ix=0;ix<tr.nmesh_x;ix++) {
      for(int32_t iy=0;iy<tr.nmesh_y;iy++) {
        for(int32_t iz=0;iz<tr.nmesh_z;iz++) {
          int64_t im = iz + tr.nmesh_z*(iy + tr.nmesh_y*ix);

          for(int32_t ifft=0;ifft<nfft;ifft++) {
            int64_t qindx = qm + ifft;

            int32_t qz = qindx % tr.nmesh_z;
            int32_t qy = (qindx/tr.nmesh_z) % tr.nmesh_y;
            int32_t qx = qindx / (tr.nmesh_z * tr.nmesh_y);

#ifdef __SCH_PERIODIC__
            const int32_t nx = ( qx - ix + tr.nmesh_x + tr.nmesh_x/2 ) % tr.nmesh_x - tr.nmesh_x/2 ;
            const int32_t ny = ( qy - iy + tr.nmesh_y + tr.nmesh_y/2 ) % tr.nmesh_y - tr.nmesh_y/2 ;
            const int32_t nz = ( qz - iz + tr.nmesh_z + tr.nmesh_z/2 ) % tr.nmesh_z - tr.nmesh_z/2 ;
#else
            const int32_t nx = qx - ix;
            const int32_t ny = qy - iy;
            const int32_t nz = qz - iz;
#endif
            wf_real dx = nx*tr.delta_x;
            wf_real dy = ny*tr.delta_y;
            wf_real dz = nz*tr.delta_z;

            wf_real exp_x = std::exp(-0.25*dx*dx/SQR(tr.sigma_x));
            wf_real exp_y = std::exp(-0.25*dy*dy/SQR(tr.sigma_y));
            wf_real exp_z = std::exp(-0.25*dz*dz/SQR(tr.sigma_z));
            wf_real exp_ = exp_x * exp_y * exp_z;

            fft_data[im*nfft + ifft] = psi[im]*exp_;
          }
        }
      }
    } // end ix iy iz loop


    fft::execute(mom.fft_plan_husimi);


    // calc moments of Husimi DF
#pragma omp parallel for schedule(auto)
    for ( int32_t ifft = 0; ifft < nfft; ifft++ ) {
      int64_t qindx = qm + ifft;
      wf_real mom0 = 0.0;
      wf_real mom1_x = 0.0;
      wf_real mom1_y = 0.0;
      wf_real mom1_z = 0.0;
      for ( int32_t ix = 0; ix < tr.nmesh_x; ix++ ) {
        for( int32_t iy = 0; iy < tr.nmesh_y; iy++ ) {
          for ( int32_t iz = 0; iz < tr.nmesh_z; iz++ ) {
            int64_t im = iz + tr.nmesh_z * ( iy + tr.nmesh_y * ix );
            wf_real norm2_fH = std::norm( fft_data[ im * nfft + ifft ] );
            mom0   += norm2_fH;
            mom1_x += norm2_fH * px[ix];
            mom1_y += norm2_fH * py[iy];
            mom1_z += norm2_fH * pz[iz];
          }
        }
      }
      mom.dens[qindx]   = coef_fH * mom0;
      mom.flux_x[qindx] = coef_fH * mom1_x;
      mom.flux_y[qindx] = coef_fH * mom1_y;
      mom.flux_z[qindx] = coef_fH * mom1_z;
    }

  } // end qm loop

  std::free( px );
  std::free( py );
  std::free( pz );

}

// Husimi distribution function f_H(x, vx) on the x-axis (iy = nmesh_y/2-1, iz = nmesh_z/2-1).
// Based on calc_moment_husimi, but the Husimi centres q are restricted to the x-axis
// (nfft = nmesh_x centres are transformed in one batch) and the DF is stored
// instead of the moments: the 3D Husimi DF is summed over (py, pz) only.
//   df[ qx*nmesh_x + j ] : f_H at x = xmin + (qx+0.5)*delta_x,
//                          vx = px/m (m = 1), px = hbar*2*pi*(j - nmesh_x/2)/(nmesh_x*delta_x)
// The normalization is such that sum_j df * dpx = density at x.
void calc_husimi_df_x(wf_complex *psi, sch_moment & mom, run_param & tr, wf_real *df)
{
  const int32_t nfft = tr.nmesh_x;   // number of Husimi centres on the x-axis
  const int32_t iy0 = tr.nmesh_y/2 - 1;
  const int32_t iz0 = tr.nmesh_z/2 - 1;

  if ( mom.fft_buf_husimi == nullptr ) {
    mom.fft_buf_husimi =
      static_cast<wf_complex *>(std::aligned_alloc(64, sizeof(wf_complex)*tr.nmesh_p*nfft));

    // initialize FFTW plan (same layout as calc_moment_husimi with nfft = nmesh_x)
    int32_t rank = 3;
    int32_t ndim[3] = {tr.nmesh_x, tr.nmesh_y, tr.nmesh_z};
    int32_t istride = nfft;
    int32_t ostride = nfft;
    int32_t idist = 1;
    int32_t odist = 1;
    const int32_t *inembed = NULL;
    const int32_t *onembed = NULL;

    mom.fft_plan_husimi =
    fft::plan_many_dft(rank, ndim, nfft,
                       (fft::complex_type *)mom.fft_buf_husimi, inembed, istride, idist,
                       (fft::complex_type *)mom.fft_buf_husimi, onembed, ostride, odist,
                       FFTW_FORWARD, FFTW_ESTIMATE
                      );
  }

  wf_complex *fft_data = mom.fft_buf_husimi;

  wf_real delta3_xyz = tr.delta_x * tr.delta_y * tr.delta_z;
  wf_real sigma3_xyz = tr.sigma_x * tr.sigma_y * tr.sigma_z;
  const wf_real coef_fH
    = delta3_xyz / ( std::pow(2.0*MATH_PI, 1.5) * sigma3_xyz * static_cast<wf_real>(tr.nmesh_p) );
  // coef_fH * |FFT|^2 is f_H * (3D momentum cell volume); dividing by dpx leaves f_H integrated over py, pz
  const wf_real dpx = tr.hbar * 2.0 * MATH_PI / ( tr.nmesh_x * tr.delta_x );
  const wf_real coef_df = coef_fH / dpx;

  // Fill the buffer: ifft is the index of the Husimi centre qx
#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ix=0;ix<tr.nmesh_x;ix++) {
    for(int32_t iy=0;iy<tr.nmesh_y;iy++) {
      for(int32_t iz=0;iz<tr.nmesh_z;iz++) {
        int64_t im = iz + tr.nmesh_z*(iy + tr.nmesh_y*ix);

        for(int32_t ifft=0;ifft<nfft;ifft++) {
          const int32_t qx = ifft;
          const int32_t qy = iy0;
          const int32_t qz = iz0;

#ifdef __SCH_PERIODIC__
          const int32_t nx = ( qx - ix + tr.nmesh_x + tr.nmesh_x/2 ) % tr.nmesh_x - tr.nmesh_x/2 ;
          const int32_t ny = ( qy - iy + tr.nmesh_y + tr.nmesh_y/2 ) % tr.nmesh_y - tr.nmesh_y/2 ;
          const int32_t nz = ( qz - iz + tr.nmesh_z + tr.nmesh_z/2 ) % tr.nmesh_z - tr.nmesh_z/2 ;
#else
          const int32_t nx = qx - ix;
          const int32_t ny = qy - iy;
          const int32_t nz = qz - iz;
#endif
          wf_real dx = nx*tr.delta_x;
          wf_real dy = ny*tr.delta_y;
          wf_real dz = nz*tr.delta_z;

          wf_real exp_x = std::exp(-0.25*dx*dx/SQR(tr.sigma_x));
          wf_real exp_y = std::exp(-0.25*dy*dy/SQR(tr.sigma_y));
          wf_real exp_z = std::exp(-0.25*dz*dz/SQR(tr.sigma_z));
          wf_real exp_ = exp_x * exp_y * exp_z;

          fft_data[im*nfft + ifft] = psi[im]*exp_;
        }
      }
    }
  } // end ix iy iz loop

  fft::execute(mom.fft_plan_husimi);

  // DF(x, px): sum |FFT|^2 over (py, pz) only. Stored in ascending order of px.
#pragma omp parallel for schedule(auto) collapse(2)
  for ( int32_t ifft = 0; ifft < nfft; ifft++ ) {
    for ( int32_t j = 0; j < tr.nmesh_x; j++ ) {
      const int32_t ks = j - tr.nmesh_x/2;
      const int32_t ipx = ( ks + tr.nmesh_x ) % tr.nmesh_x;   // FFT index
      wf_real sum = 0.0;
      for ( int32_t iy = 0; iy < tr.nmesh_y; iy++ ) {
        for ( int32_t iz = 0; iz < tr.nmesh_z; iz++ ) {
          int64_t im = iz + tr.nmesh_z * ( iy + tr.nmesh_y * ipx );
          sum += std::norm( fft_data[ im * nfft + ifft ] );
        }
      }
      df[ static_cast<int64_t>(ifft) * tr.nmesh_x + j ] = coef_df * sum;
    }
  }
}

void calc_moment_psi(wf_complex *psi, sch_moment & mom, run_param & tr)
{
  if(mom.dens == nullptr) {
    mom.dens = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    mom.flux_x = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    mom.flux_y = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    mom.flux_z = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
  }

  for(int32_t im=0;im<tr.nmesh_p;im++) {
    mom.dens[im] = std::norm(psi[im]);
  }

  wf_real coeff_eight = static_cast<wf_real>(8.0);
  wf_real coeff_denom_x = static_cast<wf_real>(12.0*tr.delta_x);
  wf_real coeff_denom_y = static_cast<wf_real>(12.0*tr.delta_y);
  wf_real coeff_denom_z = static_cast<wf_real>(12.0*tr.delta_z);

#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ix=0;ix<tr.nmesh_x;ix++) {
    for(int32_t iy=0;iy<tr.nmesh_y;iy++) {
      for(int32_t iz=0;iz<tr.nmesh_z;iz++) {
        int64_t im = iz + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        int32_t imp2, imp1, imm1, imm2;
        wf_complex psi_p2, psi_p1, psi_m1, psi_m2;
        wf_complex d_psi;


#ifdef __SCH_PERIODIC__
        // derivative along x-axis
        int32_t ixp2 = (ix+2)%tr.nmesh_x;
        int32_t ixp1 = (ix+1)%tr.nmesh_x;
        int32_t ixm2 = (ix-2+tr.nmesh_x)%tr.nmesh_x;
        int32_t ixm1 = (ix-1+tr.nmesh_x)%tr.nmesh_x;

        imp2 = iz + tr.nmesh_z*(iy + tr.nmesh_y*ixp2);
        imp1 = iz + tr.nmesh_z*(iy + tr.nmesh_y*ixp1);
        imm1 = iz + tr.nmesh_z*(iy + tr.nmesh_y*ixm1);
        imm2 = iz + tr.nmesh_z*(iy + tr.nmesh_y*ixm2);

        d_psi = (coeff_eight*(psi[imp1]-psi[imm1]) - (psi[imp2] - psi[imm2]))/(coeff_denom_x);
        mom.flux_x[im] = static_cast<wf_real>(tr.hbar)*std::imag(std::conj(psi[im])*d_psi);

        // derivative along y-axis
        int32_t iyp2 = (iy+2)%tr.nmesh_y;
        int32_t iyp1 = (iy+1)%tr.nmesh_y;
        int32_t iym2 = (iy-2+tr.nmesh_y)%tr.nmesh_y;
        int32_t iym1 = (iy-1+tr.nmesh_y)%tr.nmesh_y;

        imp2 = iz + tr.nmesh_z*(iyp2 + tr.nmesh_y*ix);
        imp1 = iz + tr.nmesh_z*(iyp1 + tr.nmesh_y*ix);
        imm1 = iz + tr.nmesh_z*(iym1 + tr.nmesh_y*ix);
        imm2 = iz + tr.nmesh_z*(iym2 + tr.nmesh_y*ix);

        d_psi = (coeff_eight*(psi[imp1]-psi[imm1]) - (psi[imp2] - psi[imm2]))/(coeff_denom_y);
        mom.flux_y[im] = static_cast<wf_real>(tr.hbar)*std::imag(std::conj(psi[im])*d_psi);

        // derivative along y-axis
        int32_t izp2 = (iz+2)%tr.nmesh_z;
        int32_t izp1 = (iz+1)%tr.nmesh_z;
        int32_t izm2 = (iz-2+tr.nmesh_z)%tr.nmesh_z;
        int32_t izm1 = (iz-1+tr.nmesh_z)%tr.nmesh_z;

        imp2 = izp2 + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        imp1 = izp1 + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        imm1 = izm1 + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        imm2 = izm2 + tr.nmesh_z*(iy + tr.nmesh_y*ix);

        d_psi = (coeff_eight*(psi[imp1]-psi[imm1]) - (psi[imp2] - psi[imm2]))/(coeff_denom_z);
        mom.flux_z[im] = static_cast<wf_real>(tr.hbar)*std::imag(std::conj(psi[im])*d_psi);

#elif defined (__SCH_ISOLATED__)
        // derivative along x-axis
        imp2 = iz + tr.nmesh_z*(iy + tr.nmesh_y*(ix+2));
        imp1 = iz + tr.nmesh_z*(iy + tr.nmesh_y*(ix+1));
        imm1 = iz + tr.nmesh_z*(iy + tr.nmesh_y*(ix-1));
        imm2 = iz + tr.nmesh_z*(iy + tr.nmesh_y*(ix-2));
        psi_p2 = ix+2>=tr.nmesh_x ? 0.0 : psi[imp2];
        psi_p1 = ix+1>=tr.nmesh_x ? 0.0 : psi[imp1];
        psi_m1 = ix-1<0 ? 0.0 : psi[imm1];
        psi_m2 = ix-2<0 ? 0.0 : psi[imm2];

        d_psi = (coeff_eight*(psi_p1 - psi_m1) - (psi_p2 - psi_m2))/(coeff_denom_x);
        mom.flux_x[im] = static_cast<wf_real>(tr.hbar)*std::imag(std::conj(psi[im])*d_psi);

        // derivative along y-axis
        imp2 = iz + tr.nmesh_z*((iy+2) + tr.nmesh_y*ix);
        imp1 = iz + tr.nmesh_z*((iy+1) + tr.nmesh_y*ix);
        imm1 = iz + tr.nmesh_z*((iy-1) + tr.nmesh_y*ix);
        imm2 = iz + tr.nmesh_z*((iy-2) + tr.nmesh_y*ix);
        psi_p2 = iy+2>=tr.nmesh_y ? 0.0 : psi[imp2];
        psi_p1 = iy+1>=tr.nmesh_y ? 0.0 : psi[imp1];
        psi_m1 = iy-1<0 ? 0.0 : psi[imm1];
        psi_m2 = iy-2<0 ? 0.0 : psi[imm2];

        d_psi = (coeff_eight*(psi_p1 - psi_m1) - (psi_p2 - psi_m2))/(coeff_denom_y);
        mom.flux_y[im] = static_cast<wf_real>(tr.hbar)*std::imag(std::conj(psi[im])*d_psi);

        // derivative along z-axis
        imp2 = iz+2 + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        imp1 = iz+1 + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        imm1 = iz-1 + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        imm2 = iz-2 + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        psi_p2 = iz+2>=tr.nmesh_z ? 0.0 : psi[imp2];
        psi_p1 = iz+1>=tr.nmesh_z ? 0.0 : psi[imp1];
        psi_m1 = iz-1<0 ? 0.0 : psi[imm1];
        psi_m2 = iz-2<0 ? 0.0 : psi[imm2];

        d_psi = (coeff_eight*(psi_p1 - psi_m1) - (psi_p2 - psi_m2))/(coeff_denom_z);
        mom.flux_z[im] = static_cast<wf_real>(tr.hbar)*std::imag(std::conj(psi[im])*d_psi);
#endif

      }
    }
  }

  // 4 FFTs performed simultaneously
  auto nmesh_pad = tr.nmesh_x*tr.nmesh_y*(tr.nmesh_z + 2);
  auto fft_data = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*nmesh_pad*4));
  fft::complex_type *fft_out = (fft::complex_type *)(fft_data);

  // initialize FFTW plan
  int32_t rank = 3;
  int32_t ndim[3] = {tr.nmesh_x, tr.nmesh_y, tr.nmesh_z};
  int32_t nfft = 4;
  int32_t istride = nfft;
  int32_t ostride = nfft;
  int32_t idist = 1;
  int32_t odist = 1;
  const int32_t *inembed = NULL;
  const int32_t *onembed = NULL;

  // making FFTW plans
  fft::plan_type plan_forward = fft::plan_many_dft_r2c(rank, ndim, nfft, fft_data, inembed, istride, idist, fft_out, onembed, ostride, odist, FFTW_ESTIMATE);
  fft::plan_type plan_backward = fft::plan_many_dft_c2r(rank, ndim, nfft, fft_out, inembed, istride, idist, fft_data, onembed, ostride, odist, FFTW_ESTIMATE);

#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ix=0;ix<tr.nmesh_x;ix++) {
    for(int32_t iy=0;iy<tr.nmesh_y;iy++) {
      for(int32_t iz=0;iz<tr.nmesh_z;iz++) {
        int64_t im = iz + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        int64_t im_pad = iz + (tr.nmesh_z + 2)*(iy + tr.nmesh_y*ix);
        fft_data[4*im_pad + 0] = mom.dens[im];
        fft_data[4*im_pad + 1] = mom.flux_x[im];
        fft_data[4*im_pad + 2] = mom.flux_y[im];
        fft_data[4*im_pad + 3] = mom.flux_z[im];
      }
    }
  }


  fft::execute(plan_forward);

  for(int32_t ikx=0;ikx<tr.nmesh_x;ikx++) {
    for(int32_t iky=0;iky<tr.nmesh_y;iky++) {
      for(int32_t ikz=0;ikz<tr.nmesh_z/2+1;ikz++) {
        int32_t kx_ = (ikx <= tr.nmesh_x/2) ? ikx : tr.nmesh_x-ikx;
        int32_t ky_ = (iky <= tr.nmesh_y/2) ? iky : tr.nmesh_y-iky;
        int32_t kz_ = ikz;

        wf_real kx = 2.0*MATH_PI*static_cast<wf_real>(kx_)/static_cast<wf_real>(tr.nmesh_x);
        wf_real ky = 2.0*MATH_PI*static_cast<wf_real>(ky_)/static_cast<wf_real>(tr.nmesh_y);
        wf_real kz = 2.0*MATH_PI*static_cast<wf_real>(kz_)/static_cast<wf_real>(tr.nmesh_z);

        wf_real wk = std::exp(-0.5*(SQR<wf_real>(tr.sigma_x/tr.delta_x*kx)
                                    +SQR<wf_real>(tr.sigma_y/tr.delta_y*ky)
                                    +SQR<wf_real>(tr.sigma_z/tr.delta_z*kz)));

        int64_t ik = ikz + (tr.nmesh_z/2+1)*(iky + tr.nmesh_y*ikx);

        fft_out[4*ik+0][0] *= wk;
        fft_out[4*ik+0][1] *= wk;
        fft_out[4*ik+1][0] *= wk;
        fft_out[4*ik+1][1] *= wk;
        fft_out[4*ik+2][0] *= wk;
        fft_out[4*ik+2][1] *= wk;
        fft_out[4*ik+3][0] *= wk;
        fft_out[4*ik+3][1] *= wk;
      }
    }
  }

  fft::execute(plan_backward);

  const wf_real inv_nmesh_p = 1.0/static_cast<wf_real>(tr.nmesh_p);
#pragma omp parallel for schedule(auto) collapse(3)
  for(int32_t ix=0;ix<tr.nmesh_x;ix++) {
    for(int32_t iy=0;iy<tr.nmesh_y;iy++) {
      for(int32_t iz=0;iz<tr.nmesh_z;iz++) {
        int64_t im = iz + tr.nmesh_z*(iy + tr.nmesh_y*ix);
        int64_t im_pad = iz + (tr.nmesh_z + 2)*(iy + tr.nmesh_y*ix);
        mom.dens[im]   = fft_data[4*im_pad + 0]*inv_nmesh_p;
        mom.flux_x[im] = fft_data[4*im_pad + 1]*inv_nmesh_p;
        mom.flux_y[im] = fft_data[4*im_pad + 2]*inv_nmesh_p;
        mom.flux_z[im] = fft_data[4*im_pad + 3]*inv_nmesh_p;
      }
    }
  }

  fft::destroy_plan(plan_forward);
  fft::destroy_plan(plan_backward);
  std::free(fft_data);
}

void calc_moment(wf_complex *psi, sch_moment & mom, run_param &tr)
{
  if(mom.is_husimi) {
    calc_moment_husimi(psi, mom, tr);
  } else {
    calc_moment_psi(psi, mom, tr);
  }
}

// kinetic energy (hbar^2/2) <grad psi|grad psi> (mass m = 1), evaluated with the same
// discretization of the Laplacian as the time integrator, so that it includes the
// quantum pressure term and is the kinetic energy conserved by the scheme.
#if defined(__SOLVER_STRANG__)
// K = -(hbar^2/2) <psi|D|psi>, D : finite-difference Laplacian (fd_stencil.h)
static double calc_kinetic_energy(wf_complex *psi, run_param & tr)
{
  using cd = std::complex<double>;
  const int32_t nx = tr.nmesh_x, ny = tr.nmesh_y, nz = tr.nmesh_z;
  const double cx = 1.0/SQR(tr.delta_x);
  const double cy = 1.0/SQR(tr.delta_y);
  const double cz = 1.0/SQR(tr.delta_z);

  // psi at (ix, iy, iz); zero outside the box for the isolated boundary
  auto at = [&](int32_t ix, int32_t iy, int32_t iz) -> cd {
#ifdef __SCH_PERIODIC__
    ix = (ix + nx) % nx;
    iy = (iy + ny) % ny;
    iz = (iz + nz) % nz;
#else
    if(ix < 0 || ix >= nx || iy < 0 || iy >= ny || iz < 0 || iz >= nz) return cd(0.0);
#endif
    return cd(psi[iz + static_cast<int64_t>(nz)*(iy + static_cast<int64_t>(ny)*ix)]);
  };

  double psi_D_psi = 0.0;
#pragma omp parallel for schedule(auto) collapse(3) reduction(+:psi_D_psi)
  for(int32_t ix=0;ix<nx;ix++) {
    for(int32_t iy=0;iy<ny;iy++) {
      for(int32_t iz=0;iz<nz;iz++) {
        const cd p0 = at(ix, iy, iz);
        cd lap = fd::coef[0]*(cx + cy + cz)*p0;
        for(int32_t k=1;k<=fd::P;k++) {
          lap += fd::coef[k]*(cx*(at(ix+k, iy, iz) + at(ix-k, iy, iz))
                              + cy*(at(ix, iy+k, iz) + at(ix, iy-k, iz))
                              + cz*(at(ix, iy, iz+k) + at(ix, iy, iz-k)));
        }
        psi_D_psi += std::real(std::conj(p0)*lap);
      }
    }
  }

  return -0.5*SQR(tr.hbar)*psi_D_psi*tr.delta_x*tr.delta_y*tr.delta_z;
}
#else
// K = (hbar^2/2) sum_k k^2 |psi_k|^2 (spectral)
static double calc_kinetic_energy(wf_complex *psi, run_param & tr)
{
  auto *buf = static_cast<wf_complex *>(std::aligned_alloc(64, sizeof(wf_complex)*tr.nmesh_p));
  fft::plan_type plan = fft::plan_dft_3d(tr.nmesh_x, tr.nmesh_y, tr.nmesh_z,
                                         reinterpret_cast<fft::complex_type *>(psi),
                                         reinterpret_cast<fft::complex_type *>(buf),
                                         FFTW_FORWARD, FFTW_ESTIMATE);
  fft::execute(plan);

  const double Lx = tr.xmax - tr.xmin;
  const double Ly = tr.ymax - tr.ymin;
  const double Lz = tr.zmax - tr.zmin;
  double sum = 0.0;
#pragma omp parallel for schedule(auto) collapse(3) reduction(+:sum)
  for(int32_t ix=0;ix<tr.nmesh_x;ix++) {
    for(int32_t iy=0;iy<tr.nmesh_y;iy++) {
      for(int32_t iz=0;iz<tr.nmesh_z;iz++) {
        const double kx = kfreq(ix, tr.nmesh_x, Lx);
        const double ky = kfreq(iy, tr.nmesh_y, Ly);
        const double kz = kfreq(iz, tr.nmesh_z, Lz);
        const int64_t im = iz + tr.nmesh_z*(iy + static_cast<int64_t>(tr.nmesh_y)*ix);
        sum += (kx*kx + ky*ky + kz*kz)*std::norm(std::complex<double>(buf[im]));
      }
    }
  }

  fft::destroy_plan(plan);
  std::free(buf);

  // Parseval: sum_r |psi|^2 = sum_k |psi_k|^2 / N
  return 0.5*SQR(tr.hbar)*sum/static_cast<double>(tr.nmesh_p)*tr.delta_x*tr.delta_y*tr.delta_z;
}
#endif

// mass, kinetic and potential energy.
// M and W are evaluated with the raw density |psi|^2 (not the smoothed mom.dens).
void calc_energy(wf_complex *psi, sch_moment & mom, run_param & tr)
{
  double M = 0.0;
  double W = 0.0;

#pragma omp parallel for schedule(auto) reduction(+:M, W)
  for ( int64_t im = 0; im < tr.nmesh_p; im++ ) {
    const double rho = std::norm(psi[im]);
    M += rho;
    W += rho * mom.pot[im];
  }

  const double delta_volume = tr.delta_x * tr.delta_y * tr.delta_z;
  tr.mass = M * delta_volume;
  tr.Kene = calc_kinetic_energy(psi, tr);
  tr.Wene = W * delta_volume;

#ifdef __SELF_GRAV__
  tr.Wene = 0.5*tr.Wene;
#endif

}
