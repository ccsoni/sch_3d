#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstdbool>
#include <cstring>
#include <cassert>
#include <cmath>
#include <cstdarg>
#include <complex>
#include <iostream>
#include <iomanip>
#include <map>
#include <string>
#include <vector>
#include <memory>
#include <limits>
#include <fftw3.h>
#include <omp.h>

constexpr size_t MODEL_NAME_LENGTH = 128;
constexpr size_t DESCRIPTION_LENGTH = 1024;

constexpr double MATH_PI = 3.141592653589793;

template <typename T>
inline T SQR(T x)  { return (x*x); }

template <typename T>
inline T CUBE(T x) { return (x*x*x); }

template <typename T>
inline T QUAD(T x) { return (x*x*x*x); }

// angular wavenumber of the i-th FFT output (i > N/2 is a negative frequency)
inline double kfreq(int i, int N, double L) {
  return (i <= N/2) ? (2.0*MATH_PI*i/L) : (2.0*MATH_PI*(i-N)/L);
}

using namespace std::complex_literals;


// --- compile-time macro validation ---
#if defined(__SOLVER_SPECTRAL__) && defined(__SOLVER_STRANG__)
#error "Cannot define __SOLVER_SPECTRAL__ and __SOLVER_STRANG__ simultaneously."
#endif
#if defined(__SOLVER_SPECTRAL__) && defined(__SCH_ISOLATED__)
#error "Cannot define __SOLVER_SPECTRAL__ and __SCH_ISOLATED__ simultaneously."
#endif
#if defined(__SCH_ISOLATED__) && defined(__SCH_PERIODIC__)
#error "Cannot define __SCH_PERIODIC__ and __SCH_ISOLATED__ simultaneously."
#endif

#if !defined(__SOLVER_SPECTRAL__) && !defined(__SOLVER_STRANG__)
#error "Must define either of __SOLVER_SPECTRAL__ and __SOLVER_STRANG__"
#endif
#if !defined(__SCH_PERIODIC__) && !defined(__SCH_ISOLATED__)
#error "Must define either of __SCH_PERIODIC__ and __SCH_ISOLATED__"
#endif

#ifdef __SELF_GRAV__
#if !defined(__POISSON_PERIODIC__) && !defined(__POISSON_ISOLATED__)
#error "Must define either of __POISSON_PERIODIC__ and __POISSON_ISOLATED__"
#endif
// the two boundary conditions are exclusive
#if defined(__POISSON_PERIODIC__) && defined(__POISSON_ISOLATED__)
#error "Cannot define __POISSON_PERIODIC__ and __POISSON_ISOLATED__ simultaneously."
#endif
#endif // __SELF_GRAV__

#if defined(__SELF_GRAV__) && defined(__HARMONIC__)
#  error "Cannot define __SELF_GRAV__ and __HARMONIC__ simultaneously."
#endif

// precision of the wave function, related variables and FFTW APIs.
#include "fft_type.h"

#ifdef __WF_DOUBLE__
using wf_real    = double;
using wf_complex = std::complex<double>;
using fft  = sch_fft::traits<double>;
#else
using wf_real    = float;
using wf_complex = std::complex<float>;
using fft  = sch_fft::traits<float>;
#endif

// fft::complex_type* buf  = fft::malloc(n);
// fft::plan_type      plan = fft::plan_dft_3d(nx, ny, nz, buf, buf, FFTW_FORWARD, FFTW_ESTIMATE);
// fft::execute_dft(plan, buf, buf);
// fft::destroy_plan(plan);
// fft::free(buf);


constexpr wf_real ROOT_2PI      = 1.772453851;
constexpr wf_real QUAD_ROOT_2PI = 1.583233487;


struct sigma_t {
  wf_real *sigma_x;
  wf_real *sigma_y;
  wf_real *sigma_z;
};

class run_param {
public:
  std::string model_name;
  std::string input_prefix;
  int32_t ic_mode;  // 0 for setup / 1 for read
  int32_t nstep;

  double Lunit, Tunit, Munit;

  // position space mesh
  double xmax, xmin, ymax, ymin, zmax, zmin;
  double delta_x, delta_y, delta_z;

  // velocity space mesh (set by setup_IC_*)
  double vxmax, vxmin, vymax, vymin, vzmax, vzmin;
  double delta_vx, delta_vy, delta_vz;

  int64_t nmesh_p;                         // nmesh_x * nmesh_y * nmesh_z
  int64_t nmesh_v;                         // nmesh_vx * nmesh_vy * nmesh_vz
  int32_t nmesh_x,  nmesh_y,  nmesh_z;
  int32_t nmesh_vx, nmesh_vy, nmesh_vz;

  double tnow, tend;
  double dtime;

  // output timing
  int32_t noutput;
  int32_t output_indx;
  std::vector<double> output_timing;

  // interval to output dump files
  int32_t dump_interval;

  // step interval to output the mass and energies to the diagnostic file
  int32_t energy_interval;

  // dt / (dx)^2
  double step_ratio;

  // order of the time integration of the real-space solver : 2 (S2, Eq.16) or 4 (S4, Eq.17)
  int32_t time_order;

  // Dirac constant
  double hbar;

  // ratio of Husimi/velocity resolution to the mesh spacings
  double n_res;

  // boundary condition for Schrodinger / Poisson equations.
  bool is_periodic_psi;
  bool is_periodic_phi;


  // parameters for Husimi transformation
  bool adaptive_sigma;
  double sigma_x, sigma_y, sigma_z;  // only for non-adaptive case

  // extent of Husimi integral in units of Gaussian width
  double husimi_sigma_cut;

  // mass, kinetic energy and potential energy
  double mass, Kene, Wene;

  // String which briefly describes the content of the data
  std::string description;

  // wall time [s] of the latest main-loop step and accumulated wall time [s] of the main loop
  double time_step = 0.0, time_total = 0.0;

  // FILE pointer to diagnostic files (nullptr unless opened by input_param(..., true))
  FILE *diag_fp = nullptr, *proc_fp = nullptr;

  // the next output timing
  double next_output_timing() { return output_timing[output_indx]; }

  // default setting of run_param
  void set_default() {
    step_ratio = 1.0;
    husimi_sigma_cut = 4.0;
    dump_interval = 1000;
    energy_interval = 100;
    time_order = 2;
  }

  // method to input a parameter file
  // open_diag_files : if true, <model_name>.diag and <model_name>.out are opened in "w" mode
  //                   (truncated). Otherwise they are left untouched and the output_to_*_file
  //                   methods do nothing.
  void input_param(char *param_file, bool open_diag_files = false) {
    set_default();

    FILE *param_fp = std::fopen(param_file, "r");
    if (param_fp == NULL) {
      fprintf(stderr, "File %s not found.\n", param_file);
      exit(EXIT_FAILURE);
    }

    int32_t buff_size = 1024;
    char *buff, *field, *val;
    buff = (char *)std::malloc(sizeof(char) * buff_size);

    while(std::fgets(buff, buff_size, param_fp) != NULL) {
      if(*buff == '#') continue;
      if(*buff == '\n') continue;

      char *dupbuff = strdup(buff);

      std::strtok(buff, "\n"); // override "\n" to "\0"
      field = std::strtok(buff, " ,"); // space or comma
      val = std::strtok(NULL, " ,");   // first value

      if(std::strcmp(field, "model_name") == 0) {
        model_name = std::string(val);
      } else if(std::strcmp(field, "ic_mode") == 0) {
        if(std::strcmp(val, "setup") == 0) ic_mode = 0;
        if(std::strcmp(val, "read") == 0)  ic_mode = 1;
      } else if(std::strcmp(field, "nmesh_3d") == 0) {
        const char *p = dupbuff;
        while (*p && std::isspace((unsigned char)*p)) ++p;
        // skip the first word
        while (*p && !std::isspace((unsigned char)*p)) ++p;

        char *endp;
        nmesh_x = static_cast<int32_t>(std::strtol(p, &endp, 0));

        p = endp;
        nmesh_y = static_cast<int32_t>(std::strtol(p, &endp, 0));

        p = endp;
        nmesh_z = static_cast<int32_t>(std::strtol(p, &endp, 0));

        nmesh_p = nmesh_x * nmesh_y * nmesh_z;
      }else if(std::strcmp(field, "input_prefix") == 0) {
        input_prefix = std::string(val);
      } else if(std::strcmp(field, "output_timing_list") == 0) {
        const char *p = dupbuff;
        // skip header space
        while (*p && std::isspace((unsigned char)*p)) ++p;
        // skip the first word
        while (*p && !std::isspace((unsigned char)*p)) ++p;

        output_timing = {};
        noutput = 0;

        char *endp;
        for(;;) {
          double v = std::strtod(p, &endp);
          if (endp == p) break;
          output_timing.push_back(v);
          noutput++;
          p = endp;
        }
      } else if(std::strcmp(field, "step_ratio") == 0) {
        step_ratio = std::atof(val);
      } else if(std::strcmp(field, "dmp_interval") == 0) {
        dump_interval = std::atof(val);
      } else if(std::strcmp(field, "time_order") == 0) {
        time_order = std::atoi(val);
      } else if(std::strcmp(field, "energy_interval") == 0) {
        energy_interval = std::atoi(val);
      } else if(std::strcmp(field, "husimi_sigma_cut") == 0) {
        husimi_sigma_cut = std::atof(val);
      } else if(std::strcmp(field, "hbar") == 0) {
        hbar = std::atof(val);
      } else if(std::strcmp(field, "n_res") == 0) {
        n_res = std::atof(val);
      };

      std::free(dupbuff);
    }
    std::free(buff);

    tend = output_timing[noutput-1];
    std::printf("tend = %14.6e\n", tend);

    if(!open_diag_files) return;

    // setup the FILE pointer to the diagnotisc file
    std::string diag_filename = model_name + ".diag";
    diag_fp = std::fopen(diag_filename.c_str(), "w");
    if (diag_fp == NULL) {
      fprintf(stderr, "Cannot open %s.\n", diag_filename.c_str());
      exit(EXIT_FAILURE);
    }
    output_to_diag_file( "#  nstep  tnow                   Mass                   Kene                   Wene                   Etot                   t_step[s]              t_total[s]\n" );

    std::string proc_filename = model_name + ".out";
    proc_fp = std::fopen(proc_filename.c_str(), "w");
    if (proc_fp == NULL) {
      fprintf(stderr, "Cannot open %s.\n", proc_filename.c_str());
      exit(EXIT_FAILURE);
    }

    output_to_proc_file("# model name : %s\n", model_name.c_str());
    output_to_proc_file("# noutput    : %d\n", noutput);
    for(int32_t i=0;i<noutput;i++) {
      output_to_proc_file("# output_timing[i] = %14.6e\n", output_timing[i]);
    }
    output_to_proc_file("# nmesh_x    : %d\n", nmesh_x);
    output_to_proc_file("# nmesh_y    : %d\n", nmesh_y);
    output_to_proc_file("# nmesh_z    : %d\n", nmesh_z);
    output_to_proc_file("# hbar       : %14.6e\n", hbar);
    output_to_proc_file("# n_res      : %14.6e\n", n_res);
    output_to_proc_file("# Δt/Δx^2    : %14.6e\n", step_ratio);
    output_to_proc_file("# time_order : %d\n", time_order);
    output_to_proc_file("# energy_interval : %d\n", energy_interval);
  }

  void output_to_diag_file(const char *str, ...)
  {
    if(diag_fp == nullptr) return;
    va_list args;
    va_start(args, str);
    vfprintf(diag_fp, str, args);
    va_end(args);
    fflush(diag_fp);
  }

  void output_to_diag_file()
  {
    output_to_diag_file("%8d %22.15e %22.15e %22.15e %22.15e %22.15e %22.15e %22.15e\n",
                        nstep, tnow, mass, Kene, Wene, Kene+Wene, time_step, time_total);
  }

  void output_to_proc_file(const char *str, ...)
  {
    if(proc_fp == nullptr) return;
    va_list args;
    va_start(args, str);
    vfprintf(proc_fp, str, args);
    va_end(args);
    fflush(proc_fp);
  }
};

// moments of the distribution function
class sch_moment {
public:
  bool is_husimi;  // true if the moments are computed via Husimi transform.
  wf_real *dens  = nullptr;
  wf_real *flux_x = nullptr;
  wf_real *flux_y = nullptr;
  wf_real *flux_z = nullptr;
  wf_real *pot    = nullptr;

  fft::plan_type fft_plan_husimi = nullptr;
  wf_complex     *fft_buf_husimi = nullptr;

  ~sch_moment()
  {
    if (dens)  { std::free(dens);  dens  = nullptr; }
    if (flux_x) { std::free(flux_x); flux_x = nullptr; }
    if (flux_y) { std::free(flux_y); flux_y = nullptr; }
    if (flux_z) { std::free(flux_z); flux_z = nullptr; }
    if (pot) {std::free(pot); pot = nullptr;}
    if ( fft_plan_husimi ) { fft::destroy_plan(fft_plan_husimi); fft_plan_husimi = nullptr; }
    if ( fft_buf_husimi )  { std::free(fft_buf_husimi); fft_buf_husimi = nullptr; }
  }

  void alloc(run_param & tr)
  {
    dens = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    flux_x = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    flux_y = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    flux_z = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
    pot = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_p));
  }

};


class sch_poisson {
public:
  wf_real *gk = nullptr;
  wf_real *fft_data = nullptr;
  fft::plan_type plan_forward = nullptr;
  fft::plan_type plan_backward = nullptr;

  bool is_discrete_poisson = false;

  ~sch_poisson()
  {
    if ( plan_forward ) { fft::destroy_plan(plan_forward); plan_forward = nullptr; }
    if ( plan_backward ) { fft::destroy_plan(plan_backward); plan_backward = nullptr; }
    if ( gk ) { std::free(gk); gk = nullptr; }
    if ( fft_data ) { std::free(fft_data); fft_data = nullptr; }
  }
};
