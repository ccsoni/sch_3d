#include "sch_3d.h"
#include "prototype.h"

int main(int argc, char **argv)
{
  run_param tr;

  // initialization of the FFTW library for multitheading environment
  fft::init_threads();
  fft::init_plan(omp_get_max_threads());

  if(argc != 2) {
    std::printf("# %s <parameter file>\n", argv[0]);
    std::exit(EXIT_FAILURE);
  }
  tr.input_param(argv[1], true);

#if !defined(__SOLVER_STRANG__)
  if(tr.time_order != 2) {
    std::fprintf(stderr, "time_order %d is available only for __SOLVER_STRANG__.\n", tr.time_order);
    std::exit(EXIT_FAILURE);
  }
#endif

  wf_complex *psi;
  psi = static_cast<wf_complex *>(std::aligned_alloc(64, sizeof(wf_complex)*tr.nmesh_p));

  // declaration of moment class
  sch_moment psi_moment{.is_husimi=false};
  sch_moment husimi_moment{.is_husimi=true};

  psi_moment.alloc(tr);

  sch_poisson poisson;
#ifdef __POISSON_DISCRETE__
  poisson.is_discrete_poisson = true;
#endif

  //  input_psi_data(psi, tr.input_prefix, tr);
  setup_IC(psi, tr);

  sigma_t sigma_3d;
  if(tr.adaptive_sigma) {
    sigma_3d.sigma_x = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    sigma_3d.sigma_y = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    sigma_3d.sigma_z = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
  }

#ifdef __SELF_GRAV__
  // the Green function needs the mesh spacings, which are set in setup_IC
  init_gk(poisson, tr);
#endif

  // initial potential
#ifdef __SELF_GRAV__
  calc_moment(psi, psi_moment, tr);
  calc_pot_poisson(psi_moment, poisson, tr);
#else
  // compute potential for the Harmonic oscillator
  //  calc_pot_harmonic(psi_moment, tr);
  calc_pot_plummer(psi_moment, tr);

  // first evaluation of moments and energy
  calc_moment(psi, psi_moment, tr);
#endif

  calc_energy(psi, psi_moment, tr);
  tr.output_to_diag_file();

  const double wall_start = omp_get_wtime();

  while(tr.tnow < tr.tend) {
    const double step_start = omp_get_wtime();

#if defined(__SOLVER_STRANG__)
    // the potential is updated inside the step
    advance_step(psi, psi_moment, poisson, tr);
#else
    evolve_spectral(psi, psi_moment, tr);

#ifdef __SELF_GRAV__
    calc_moment(psi, psi_moment, tr);
    calc_pot_poisson(psi_moment, poisson, tr);
#endif
#endif

    tr.tnow += tr.dtime;
    tr.nstep += 1;

    output_snapshot(psi, sigma_3d, tr);

    tr.time_step = omp_get_wtime() - step_start;
    tr.time_total = omp_get_wtime() - wall_start;

    if(tr.nstep % tr.energy_interval == 0) {
      calc_energy(psi, psi_moment, tr);
      tr.output_to_diag_file();
    }

  }

  free(psi);
  if(tr.adaptive_sigma) {
    free(sigma_3d.sigma_x);
    free(sigma_3d.sigma_y);
    free(sigma_3d.sigma_z);
  }
}
