#include "sch_3d.h"
#include "prototype.h"
#include <cmath>


void init_gk(sch_poisson & ps, run_param & tr)
{
#if defined(__POISSON_ISOLATED__)
  init_gk_isolated(ps, tr);
#elif defined(__POISSON_PERIODIC__)
  init_gk_periodic(ps, tr);
#else
#error "init_gk : must define either of __POISSON_PERIODIC__ and __POISSON_ISOLATED__"
#endif
}

// periodic Poisson solver
//
// Poisson equation  laplacian(phi) = 4 pi G (rho - rho_mean),  G = 1.
//
// Let rho_hat be the (unnormalized) forward DFT of the density. The Fourier
// coefficient of the density is rho_hat / N_tot and the inverse transform carries
// no factor, thus
//
//     phi_hat = gk * rho_hat,   gk = -4 pi / (N_tot * k^2)   (gk = 0 for k = 0)
//

// allocate the work arrays (a previous allocation is released, so that init_gk can be called again)
static void alloc_poisson_periodic(sch_poisson & ps, run_param & tr)
{
  assert(tr.nmesh_x % 2 == 0 && tr.nmesh_y % 2 == 0 && tr.nmesh_z % 2 == 0);

  if (ps.gk)  { std::free(ps.gk);  ps.gk  = nullptr; }
  if (ps.plan_forward) { fft::destroy_plan(ps.plan_forward); ps.plan_forward = nullptr; }
  if (ps.plan_backward) { fft::destroy_plan(ps.plan_backward); ps.plan_backward = nullptr; }
  if (ps.fft_data) { std::free(ps.fft_data); ps.fft_data = nullptr; }

  const int64_t nzc  = tr.nmesh_z/2 + 1;
  const int64_t nbuf = static_cast<int64_t>(tr.nmesh_x)*tr.nmesh_y*2*nzc;
  const int64_t ngk  = static_cast<int64_t>(tr.nmesh_x)*tr.nmesh_y*nzc;

  // aligned_alloc requires the size to be a multiple of the alignment
  ps.fft_data = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*((nbuf + 15)/16*16)));
  ps.gk  = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*((ngk  + 15)/16*16)));
}

void fill_gk_periodic(sch_poisson & ps, run_param & tr)
{
  const int32_t nzc = tr.nmesh_z/2 + 1;
  const double Lx = tr.xmax - tr.xmin;
  const double Ly = tr.ymax - tr.ymin;
  const double Lz = tr.zmax - tr.zmin;
  const double ntot = static_cast<double>(tr.nmesh_p);

#pragma omp parallel for schedule(auto) collapse(2)
  for(int32_t ix=0;ix<tr.nmesh_x;ix++) {
    for(int32_t iy=0;iy<tr.nmesh_y;iy++) {
      for(int32_t iz=0;iz<nzc;iz++) {

        double k2, kx, ky, kz;
        if ( ps.is_discrete_poisson ) {
          kx = (2.0*tr.nmesh_x/Lx) * std::sin(MATH_PI * ix / tr.nmesh_x );
          ky = (2.0*tr.nmesh_y/Ly) * std::sin(MATH_PI * iy / tr.nmesh_y );
          kz = (2.0*tr.nmesh_z/Lz) * std::sin(MATH_PI * iz / tr.nmesh_z );
        } else {
          kx = kfreq(ix, tr.nmesh_x, Lx);
          ky = kfreq(iy, tr.nmesh_y, Ly);
          kz = kfreq(iz, tr.nmesh_z, Lz);
        }
        k2 = kx * kx + ky * ky + kz * kz;

        const int64_t ik = iz + static_cast<int64_t>(nzc)*(iy + static_cast<int64_t>(tr.nmesh_y)*ix);
        ps.gk[ik] = (k2 > 0.0) ? static_cast<wf_real>(-4.0*MATH_PI/(ntot*k2))
                                : static_cast<wf_real>(0.0);
      }
    }
  }
}


void init_gk_periodic(sch_poisson & ps, run_param & tr)
{
  alloc_poisson_periodic(ps, tr);
  fill_gk_periodic(ps, tr);
}


// isolated Poisson solver (zero-padded convolution; same FFT scheme as tutorial_2009)
//
// The density lives in the lower octant of a (2N)^3 padded mesh (the rest is zero). The potential is the
// convolution of the density with a Green function GK(i) of the (2N)^3 mesh, where the distance index of
// the i-th element is min(i, 2N-i) along each axis:
//
//     phi(i) = sum_j GK(i-j) rho(j),     GK(0) = -dV/r (continuous) or 4 pi * (lattice Green function) (discrete)
//
// where dV = dx dy dz (rho is a density, not a mass, so dV is included in GK). The convolution is done by
// FFT: phi_hat = gk * rho_hat, gk = Re[FFT(GK)] / (2N)^3, i.e. gk includes the inverse FFT normalization
// (same convention as the periodic solver). GK is symmetric, thus its FFT is real.
//
// continuous : GK(r) = -dV / r  (G = 1, GK(0) = 0 as in tutorial_2009)
// discrete   : GK(n) = 4 pi (Delta_d^{-1} delta)(n), Delta_d = 7-point difference Laplacian on the infinite
//              lattice, so that the 7-point equation  Delta_d phi = 4 pi rho  is satisfied on the mesh.
//              With the lattice heat kernel  exp(t Delta_d) delta = prod_a exp(-x_a) I_{n_a}(x_a),
//              x_a = 2t/dx_a^2, it is  -4 pi * int_0^inf dt prod_a exp(-x_a) I_{n_a}(x_a).
//              For t < T it is integrated numerically (exp(-x) I_n(x) = (1/pi) int_0^pi exp(-x(1-cos th)) cos(n th) dth
//              by the trapezoidal rule), for t > T the heat kernel is the Gaussian and the integral is
//              analytic:  -dV erf(r / 2 sqrt(T)) / r.
//

static void alloc_poisson_isolated(sch_poisson & ps, run_param & tr)
{
  if (ps.gk)  { std::free(ps.gk);  ps.gk  = nullptr; }
  if (ps.plan_forward) { fft::destroy_plan(ps.plan_forward); ps.plan_forward = nullptr; }
  if (ps.plan_backward) { fft::destroy_plan(ps.plan_backward); ps.plan_backward = nullptr; }
  if (ps.fft_data) { std::free(ps.fft_data); ps.fft_data = nullptr; }

  const int64_t nx2 = 2*static_cast<int64_t>(tr.nmesh_x);
  const int64_t ny2 = 2*static_cast<int64_t>(tr.nmesh_y);
  const int64_t nz2 = 2*static_cast<int64_t>(tr.nmesh_z);
  const int64_t nzc  = nz2/2 + 1;
  const int64_t nbuf = nx2*ny2*2*nzc;
  const int64_t ngk  = nx2*ny2*nzc;

  ps.fft_data = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*((nbuf + 15)/16*16)));
  ps.gk  = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*((ngk  + 15)/16*16)));
}

// lattice Green function Delta_d^{-1} delta of the 7-point Laplacian times 4 pi, for the distance indices
// 0..nx, 0..ny, 0..nz (the octant). The result is G[iz + (nz+1)*(iy + (ny+1)*ix)].
static void lattice_green_isolated(std::vector<double> & G, run_param & tr)
{
  const int nx = tr.nmesh_x, ny = tr.nmesh_y, nz = tr.nmesh_z;
  const double dx[3] = {tr.delta_x, tr.delta_y, tr.delta_z};
  const int    nn[3] = {nx, ny, nz};
  const double dV = dx[0]*dx[1]*dx[2];
  const double hmin = std::fmin(dx[0], std::fmin(dx[1], dx[2]));

  const double xmax_gauss = 1.0e4;                     // x_a at t = T (Gaussian regime)
  const double T    = 0.5*xmax_gauss*hmin*hmin;
  const double tmin = 1.0e-6*hmin*hmin;
  const double du   = 0.04;
  const int    nt   = static_cast<int>(std::ceil(std::log(T/tmin)/du)) + 1;
  const double du_e = std::log(T/tmin)/(nt - 1);

  // period of the angular grid : the lattice heat kernel (width sqrt(x)) must not wrap around
  int nmax = std::max(nx, std::max(ny, nz));
  const int M = 2*(nmax + static_cast<int>(8.0*std::sqrt(xmax_gauss)) + 1);
  std::vector<double> cs(static_cast<size_t>(M)*(nmax + 1)), omc(M);
  for(int k=0;k<M;k++) {
    omc[k] = 1.0 - std::cos(2.0*MATH_PI*k/M);
    for(int n=0;n<=nmax;n++) cs[static_cast<size_t>(k)*(nmax + 1) + n] = std::cos(2.0*MATH_PI*(static_cast<double>(k)*n)/M);
  }

  // table[a][q][n] = exp(-x) I_n(x) at t_q for the axis a
  std::vector<double> tab[3];
  for(int a=0;a<3;a++) tab[a].assign(static_cast<size_t>(nt)*(nn[a] + 1), 0.0);
  std::vector<double> wq(nt);

  for(int q=0;q<nt;q++) {
    const double t = tmin*std::exp(du_e*q);
    wq[q] = t*du_e*((q == 0 || q == nt-1) ? 0.5 : 1.0);   // dt = t du, trapezoid
    for(int a=0;a<3;a++) {
      const double x = 2.0*t/(dx[a]*dx[a]);
      std::vector<double> w(M);
      for(int k=0;k<M;k++) w[k] = std::exp(-x*omc[k]);
      double *out = &tab[a][static_cast<size_t>(q)*(nn[a] + 1)];
#pragma omp parallel for schedule(static)
      for(int n=0;n<=nn[a];n++) {
        double sum = 0.0;
        for(int k=0;k<M;k++) sum += w[k]*cs[static_cast<size_t>(k)*(nmax + 1) + n];
        out[n] = sum/M;
      }
    }
  }

  G.assign(static_cast<size_t>(nx + 1)*(ny + 1)*(nz + 1), 0.0);
#pragma omp parallel for schedule(auto) collapse(2)
  for(int ix=0;ix<=nx;ix++) {
    for(int iy=0;iy<=ny;iy++) {
      for(int iz=0;iz<=nz;iz++) {
        double sum = 0.0;
        for(int q=0;q<nt;q++) {
          sum += wq[q]*tab[0][static_cast<size_t>(q)*(nx + 1) + ix]
                      *tab[1][static_cast<size_t>(q)*(ny + 1) + iy]
                      *tab[2][static_cast<size_t>(q)*(nz + 1) + iz];
        }
        if(ix == 0 && iy == 0 && iz == 0) sum += tmin;   // int_0^tmin dt (heat kernel = 1 at n = 0)

        const double r = std::sqrt(SQR(ix*dx[0]) + SQR(iy*dx[1]) + SQR(iz*dx[2]));
        const double tail = (r > 0.0) ? std::erf(0.5*r/std::sqrt(T))/r : 1.0/std::sqrt(MATH_PI*T);
        G[iz + static_cast<size_t>(nz + 1)*(iy + static_cast<size_t>(ny + 1)*ix)] = -4.0*MATH_PI*sum - dV*tail;
      }
    }
  }
}

void fill_gk_isolated(sch_poisson & ps, run_param & tr)
{
  const int32_t nx = tr.nmesh_x, ny = tr.nmesh_y, nz = tr.nmesh_z;
  const int32_t nx2 = 2*nx, ny2 = 2*ny, nz2 = 2*nz;
  const int32_t nzc = nz2/2 + 1;
  const int64_t nzp = 2*static_cast<int64_t>(nzc);
  const double dV = tr.delta_x*tr.delta_y*tr.delta_z;
  const double ntot2 = 8.0*static_cast<double>(tr.nmesh_p);   // (2N)^3
  wf_real *fft_data = ps.fft_data;
  auto *fft_out = reinterpret_cast<fft::complex_type *>(fft_data);

  std::vector<double> Gd;
  if ( ps.is_discrete_poisson ) lattice_green_isolated(Gd, tr);

  // Green function GK(i) on the padded mesh (in the work array)
#pragma omp parallel for schedule(auto) collapse(2)
  for(int32_t ix=0;ix<nx2;ix++) {
    for(int32_t iy=0;iy<ny2;iy++) {
      for(int32_t iz=0;iz<nz2;iz++) {
        const int32_t jx = (ix <= nx) ? ix : nx2 - ix;   // distance index
        const int32_t jy = (iy <= ny) ? iy : ny2 - iy;
        const int32_t jz = (iz <= nz) ? iz : nz2 - iz;

        double g;
        if ( ps.is_discrete_poisson ) {
          g = Gd[jz + static_cast<size_t>(nz + 1)*(jy + static_cast<size_t>(ny + 1)*jx)];
        } else if ( jx == 0 && jy == 0 && jz == 0 ) {
          g = 0.0;
        } else {
          const double r = std::sqrt(SQR(jx*tr.delta_x) + SQR(jy*tr.delta_y) + SQR(jz*tr.delta_z));
          g = -dV/r;
        }
        fft_data[iz + nzp*(iy + static_cast<int64_t>(ny2)*ix)] = static_cast<wf_real>(g);
      }
    }
  }

  ps.plan_forward  = fft::plan_dft_r2c_3d(nx2, ny2, nz2, fft_data, fft_out, FFTW_ESTIMATE);
  ps.plan_backward = fft::plan_dft_c2r_3d(nx2, ny2, nz2, fft_out, fft_data, FFTW_ESTIMATE);
  fft::execute(ps.plan_forward);

  // gk = Re[FFT(GK)] / (2N)^3
#pragma omp parallel for schedule(auto) collapse(2)
  for(int32_t ikx=0; ikx<nx2; ikx++) {
    for(int32_t iky=0; iky<ny2; iky++) {
      for(int32_t ikz=0; ikz<nzc; ikz++) {
        const int64_t ik = ikz + static_cast<int64_t>(nzc)*(iky + static_cast<int64_t>(ny2)*ikx);
        ps.gk[ik] = static_cast<wf_real>(fft_out[ik][0]/ntot2);
      }
    }
  }
}

void init_gk_isolated(sch_poisson & ps, run_param & tr)
{
  alloc_poisson_isolated(ps, tr);
  fill_gk_isolated(ps, tr);
}



#if 0
// continuous (spectral) k^2
static inline double k2_spectral(int i, int N, double L)
{
  const double k = kfreq(i, N, L);
  return k * k;
}

// k^2 of the 2nd-order central-difference Laplacian: (2/dx)^2 sin^2(k dx/2).
// sin(pi i/N) is symmetric under i -> N-i, so no wrap of the index is needed.
static inline double k2_discrete(int i, int N, double L)
{
  const double s = (2.0 * N / L) * std::sin(MATH_PI * i / N);
  return s * s;
}

void init_gk_periodic_spectral(sch_poisson & ps, run_param & tr)
{
  fill_gk_periodic(ps, tr, k2_spectral);
}

void init_gk_periodic_discrete(sch_poisson & ps, run_param & tr)
{
  fill_gk_periodic(ps, tr, k2_discrete);
}
#endif
