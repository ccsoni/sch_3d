// Real-space solver of the Schroedinger equation following
//   N. Watanabe and M. Tsukada, Phys. Rev. E 62, 2914 (2000).
//
//   psi(t+dt) = V(dt/2) Kx Ky Kz V(dt/2) psi(t)                       (Eq.16)
//
// This file provides the building blocks drift (Kx Ky Kz) and kick (V) of
// evolve_strang.h, and advance_step, the composition of them into a time step
// (S2 / S4 and the update of the self-gravitating potential; see the end of this file).
//
// Each directional kinetic factor exp(i tau d^2/dx^2), tau = hbar*dt/2, is
// approximated by Cayley's form (Eq.3), which is exactly unitary:
//   (1 - i s D) psi' = (1 + i s D) psi,  s = hbar dt/(4 dx^2),
// where D is the finite-difference 2nd derivative (dx^2 factored out).
//
// Default (banded) implementation:
//   __FD_POINTS__ = 3, 5 or 7 selects the stencil (default 3).
//   The banded system is solved by LAPACK ?gbtrf/?gbtrs (MKL).  For the
//   periodic boundary the corner elements are handled exactly by the
//   Woodbury formula, T = B + U V^T.

#include "sch_3d.h"
#include "prototype.h"
#include "fd_stencil.h"
#include "evolve_strang.h"

namespace {

inline wf_complex cmul(const wf_complex &a, const wf_complex &b)
{
  return wf_complex(a.real()*b.real() - a.imag()*b.imag(),
                    a.real()*b.imag() + a.imag()*b.real());
}


using fd::P;                    // half width of the stencil
constexpr auto &fd_coef = fd::coef;   // 2nd derivative coefficients (fd_stencil.h)

// LAPACK wrappers (Fortran interface, MKL).  Precision dependence is confined here.
extern "C" {
void cgbtrf_(const int*, const int*, const int*, const int*, void*, const int*, int*, int*);
void zgbtrf_(const int*, const int*, const int*, const int*, void*, const int*, int*, int*);
void cgbtrs_(const char*, const int*, const int*, const int*, const int*, const void*, const int*, const int*, void*, const int*, int*);
void zgbtrs_(const char*, const int*, const int*, const int*, const int*, const void*, const int*, const int*, void*, const int*, int*);
void cgetrf_(const int*, const int*, void*, const int*, int*, int*);
void zgetrf_(const int*, const int*, void*, const int*, int*, int*);
void cgetrs_(const char*, const int*, const int*, const void*, const int*, const int*, void*, const int*, int*);
void zgetrs_(const char*, const int*, const int*, const void*, const int*, const int*, void*, const int*, int*);
}

inline void gbtrf(int n, int kl, int ku, std::complex<float> *ab, int ldab, int *ipiv, int *info)
{ cgbtrf_(&n, &n, &kl, &ku, ab, &ldab, ipiv, info); }
inline void gbtrf(int n, int kl, int ku, std::complex<double> *ab, int ldab, int *ipiv, int *info)
{ zgbtrf_(&n, &n, &kl, &ku, ab, &ldab, ipiv, info); }

inline void gbtrs(int n, int kl, int ku, int nrhs, const std::complex<float> *ab, int ldab, const int *ipiv, std::complex<float> *b, int ldb, int *info)
{ cgbtrs_("N", &n, &kl, &ku, &nrhs, ab, &ldab, ipiv, b, &ldb, info); }
inline void gbtrs(int n, int kl, int ku, int nrhs, const std::complex<double> *ab, int ldab, const int *ipiv, std::complex<double> *b, int ldb, int *info)
{ zgbtrs_("N", &n, &kl, &ku, &nrhs, ab, &ldab, ipiv, b, &ldb, info); }

inline void getrf(int n, std::complex<float> *a, int lda, int *ipiv, int *info)
{ cgetrf_(&n, &n, a, &lda, ipiv, info); }
inline void getrf(int n, std::complex<double> *a, int lda, int *ipiv, int *info)
{ zgetrf_(&n, &n, a, &lda, ipiv, info); }

inline void getrs(int n, int nrhs, const std::complex<float> *a, int lda, const int *ipiv, std::complex<float> *b, int ldb, int *info)
{ cgetrs_("N", &n, &nrhs, a, &lda, ipiv, b, &ldb, info); }
inline void getrs(int n, int nrhs, const std::complex<double> *a, int lda, const int *ipiv, std::complex<double> *b, int ldb, int *info)
{ zgetrs_("N", &n, &nrhs, a, &lda, ipiv, b, &ldb, info); }

inline void check_info(int info, const char *name)
{
  if(info != 0) {
    std::fprintf(stderr, "evolve_strang: %s failed (info = %d)\n", name, info);
    std::exit(EXIT_FAILURE);
  }
}

// banded Cayley operators along one direction (lines of n grid points)
//   T psi' = R psi,  T = 1 - i s D,  R = 1 + i s D,  s = hbar dt / (4 dx^2)
struct line_coef {
  static constexpr int32_t NC = 2*P;   // number of rows carrying corner elements (periodic)
  static constexpr int32_t ldab = 3*P + 1;

  struct corner { int32_t col; wf_complex val; };

  int32_t n = 0;
  wf_complex r[P+1];                 // R: r[0] diagonal, r[k] k-th off-diagonal
  std::vector<wf_complex> ab;        // band storage of B (LU factors)
  std::vector<int> ipiv;
#ifdef __SCH_PERIODIC__
  std::vector<wf_complex> z;         // Z = B^{-1} U (n x NC)
  std::vector<wf_complex> kmat;      // LU of K = I + V^T Z (NC x NC)
  std::vector<int> kpiv;
  std::vector<corner> vt[NC];        // sparse rows of V^T
  int32_t vrow[NC];                  // row index of the q-th column of U
#endif

  void setup(int32_t n_, double s)
  {
    using cd = std::complex<double>;
    n = n_;
    assert(n > 2*P);

    const cd I(0.0, 1.0);
    for(int32_t k=0;k<=P;k++) r[k] = static_cast<wf_complex>((k == 0 ? 1.0 : 0.0) + I*s*fd_coef[k]);

    // T (without corners) in band storage
    ab.assign(static_cast<size_t>(ldab)*n, wf_complex(0));
    for(int32_t j=0;j<n;j++) {
      for(int32_t i=std::max(0, j-P);i<=std::min(n-1, j+P);i++) {
        const cd t = (i == j ? 1.0 : 0.0) - I*s*fd_coef[std::abs(i-j)];
        ab[(2*P + i - j) + static_cast<size_t>(j)*ldab] = static_cast<wf_complex>(t);
      }
    }

#ifdef __SCH_PERIODIC__
    for(int32_t q=0;q<NC;q++) {
      vrow[q] = (q < P) ? q : n - NC + q;
      vt[q].clear();
      for(int32_t k=-P;k<=P;k++) {
        int32_t col = vrow[q] + k;
        if(col >= 0 && col < n) continue;
        col = (col < 0) ? col + n : col - n;
        vt[q].push_back({col, static_cast<wf_complex>(-I*s*fd_coef[std::abs(k)])});
      }
    }
#endif

    ipiv.assign(n, 0);
    int info = 0;
    gbtrf(n, P, P, ab.data(), ldab, ipiv.data(), &info);
    check_info(info, "?gbtrf");

#ifdef __SCH_PERIODIC__
    z.assign(static_cast<size_t>(n)*NC, wf_complex(0));
    for(int32_t q=0;q<NC;q++) z[vrow[q] + static_cast<size_t>(q)*n] = wf_complex(1);
    gbtrs(n, P, P, NC, ab.data(), ldab, ipiv.data(), z.data(), n, &info);
    check_info(info, "?gbtrs");

    kmat.assign(static_cast<size_t>(NC)*NC, wf_complex(0));
    for(int32_t q=0;q<NC;q++) {
      for(int32_t p=0;p<NC;p++) {
        cd sum = (q == p) ? 1.0 : 0.0;
        for(const corner &c : vt[q]) sum += cd(c.val)*cd(z[c.col + static_cast<size_t>(p)*n]);
        kmat[q + static_cast<size_t>(p)*NC] = static_cast<wf_complex>(sum);
      }
    }
    kpiv.assign(NC, 0);
    getrf(NC, kmat.data(), NC, kpiv.data(), &info);
    check_info(info, "?getrf");
#endif
  }
};

// array layout psi[(b*n + i)*m + j]: b = outer index, i = index along the sweep, j = inner (contiguous) index
// Each of the nb*m lines is copied to a contiguous buffer, solved, and written back.
void kinetic_sweep(wf_complex *psi, int64_t nb, const line_coef &c, int64_t m)
{
  const int32_t n = c.n;

#pragma omp parallel
  {
    std::vector<wf_complex> pad(n + 2*P);   // line with ghost cells
    std::vector<wf_complex> y(n);           // right-hand side, then the solution
#ifdef __SCH_PERIODIC__
    std::vector<wf_complex> w(line_coef::NC);
#endif

#pragma omp for schedule(static) collapse(2)
    for(int64_t b=0;b<nb;b++) {
      for(int64_t j=0;j<m;j++) {
        wf_complex *p = psi + b*n*m + j;

        // copy the line into the buffer with ghost cells
        wf_complex *pd = pad.data() + P;
        for(int32_t i=0;i<n;i++) pd[i] = p[static_cast<int64_t>(i)*m];
        for(int32_t k=0;k<P;k++) {
#ifdef __SCH_PERIODIC__
          pd[-P+k] = pd[n-P+k];   // psi_{-P+k} = psi_{n-P+k}
          pd[n+k]  = pd[k];       // psi_{n+k}  = psi_k
#else
          pd[-P+k] = wf_complex(0);
          pd[n+k]  = wf_complex(0);
#endif
        }

        // right-hand side R psi
        for(int32_t i=0;i<n;i++) {
          wf_complex sum = cmul(c.r[0], pd[i]);
          for(int32_t k=1;k<=P;k++) sum += cmul(c.r[k], pd[i-k] + pd[i+k]);
          y[i] = sum;
        }

        // solve T psi' = R psi
        int info = 0;
        gbtrs(n, P, P, 1, c.ab.data(), line_coef::ldab, c.ipiv.data(), y.data(), n, &info);

#ifdef __SCH_PERIODIC__
        // Woodbury correction: x = y - Z K^{-1} (V^T y)
        for(int32_t q=0;q<line_coef::NC;q++) {
          wf_complex sum(0);
          for(const auto &cn : c.vt[q]) sum += cmul(cn.val, y[cn.col]);
          w[q] = sum;
        }
        getrs(line_coef::NC, 1, c.kmat.data(), line_coef::NC, c.kpiv.data(), w.data(), line_coef::NC, &info);
        for(int32_t q=0;q<line_coef::NC;q++) {
          const wf_complex *zq = c.z.data() + static_cast<size_t>(q)*n;
          for(int32_t i=0;i<n;i++) y[i] -= cmul(zq[i], w[q]);
        }
#endif

        for(int32_t i=0;i<n;i++) p[static_cast<int64_t>(i)*m] = y[i];
      }
    }
  }
}

// Cayley operators of the three directions for one time step dt
struct drift_coef {
  double dt;
  line_coef cx, cy, cz;
};

// coefficients for dt; a few time steps are cached (S4 alternates between two of them)
const drift_coef & get_drift_coef(double dt, run_param & tr)
{
  constexpr size_t max_cache = 8;
  static std::vector<std::unique_ptr<drift_coef>> cache;

  for(const auto &c : cache) {
    if(c->dt == dt) return *c;
  }

  if(cache.size() >= max_cache) cache.erase(cache.begin());   // drop the oldest

  auto c = std::make_unique<drift_coef>();
  const double dx = (tr.xmax - tr.xmin)/tr.nmesh_x;
  const double dy = (tr.ymax - tr.ymin)/tr.nmesh_y;
  const double dz = (tr.zmax - tr.zmin)/tr.nmesh_z;
  c->dt = dt;
  c->cx.setup(tr.nmesh_x, 0.25*tr.hbar*dt/(dx*dx));
  c->cy.setup(tr.nmesh_y, 0.25*tr.hbar*dt/(dy*dy));
  c->cz.setup(tr.nmesh_z, 0.25*tr.hbar*dt/(dz*dz));
  cache.push_back(std::move(c));
  return *cache.back();
}

} // namespace


// advance kinetic term by dt : exp[i tau (dx^2 + dy^2 + dz^2)] = Kx Ky Kz,  tau = hbar dt/2
void strang::drift(wf_complex *psi, double dt, run_param & tr)
{
  const drift_coef &c = get_drift_coef(dt, tr);
  const int64_t nx = tr.nmesh_x, ny = tr.nmesh_y, nz = tr.nmesh_z;

  kinetic_sweep(psi, 1,     c.cx, ny*nz);
  kinetic_sweep(psi, nx,    c.cy, nz);
  kinetic_sweep(psi, nx*ny, c.cz, 1);
}

// advance potential term by dt
void strang::kick(wf_complex *psi, const wf_real *pot, double dt, run_param & tr)
{
  const wf_real delta_phase = -dt/tr.hbar;
#pragma omp parallel for schedule(auto)
  for(int64_t im=0;im<tr.nmesh_p;im++) {
    double angle = pot[im]*delta_phase;
    wf_complex exp_angle = static_cast<wf_complex>(std::polar(1.0, angle));
    psi[im] *= exp_angle;
  }
}


// one time step of the real-space solver by the kick-drift-kick (KDK) composition
//   (docs/roadmap_strang.md)
//
// S2 (Eq.16 of Watanabe & Tsukada 2000, with the potential updated in the middle):
//   kick(V_i, dt/2) -> drift(dt) -> V_{i+1} = V[psi_{i+1}] -> kick(V_{i+1}, dt/2)
// A kick does not change |psi|^2, so the density after the drift is rho_{i+1} and V_{i+1} is exact.
// The potential term is integrated by the trapezoidal rule; the step is time-reversible.
//
// S4 (Eq.17): the composition of five S2 substeps with the time steps p_k dt,
//   (p_k) = (s, s, 1-4s, s, s),  s = 1/(4 - 4^{1/3}),
// where the adjacent kicks of two substeps (the same V) are merged.
//
// Without __SELF_GRAV__ the potential is static and the step reduces to Eq.(16) / Eq.(17).
//
// On entry mom.pot = V[psi(t)], on exit mom.pot = V[psi(t+dt)].

namespace {

// substep coefficients p_k of the composition
const std::vector<double> & substep_coef(int32_t time_order)
{
  static const double s = 1.0/(4.0 - std::cbrt(4.0));
  static const std::vector<double> s2 = {1.0};
  static const std::vector<double> s4 = {s, s, 1.0 - 4.0*s, s, s};

  if(time_order == 2) return s2;
  if(time_order == 4) return s4;

  std::fprintf(stderr, "advance_step : time_order must be 2 or 4 (%d given).\n", time_order);
  std::exit(EXIT_FAILURE);
}

} // namespace

void advance_step(wf_complex *psi, sch_moment & mom, sch_poisson & poisson, run_param & tr)
{
  const std::vector<double> &p = substep_coef(tr.time_order);
  const size_t n = p.size();

  strang::kick(psi, mom.pot, 0.5*p[0]*tr.dtime, tr);

  for(size_t k=0;k<n;k++) {
    strang::drift(psi, p[k]*tr.dtime, tr);

#ifdef __SELF_GRAV__
    calc_moment(psi, mom, tr);
    calc_pot_poisson(mom, poisson, tr);
#endif

    // the closing kick of the k-th substep merged with the opening kick of the (k+1)-th one
    const double p_next = (k+1 < n) ? p[k+1] : 0.0;
    strang::kick(psi, mom.pot, 0.5*(p[k] + p_next)*tr.dtime, tr);
  }
}
