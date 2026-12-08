#pragma once

#include "sch_3d.h"

bool input_psi_header(const std::string &, run_param &);
bool input_psi_header(std::FILE *, run_param &);
bool input_psi_data(wf_complex *, const std::string &, run_param &);
bool output_data(wf_complex *, struct sigma_t &, run_param &);
bool output_data(wf_complex *, struct sigma_t &, run_param &, const std::string &);
bool output_psi_header(std::FILE *, run_param &);
bool output_psi_data(wf_complex *, const std::string &, run_param &);
bool output_snapshot(wf_complex *, struct sigma_t &, run_param &);
bool output_moment(sch_moment &, run_param &, const std::string &);
void print_psi_header(const run_param &);
void setup_IC(wf_complex *, run_param &);
void evolve_spectral(wf_complex *, sch_moment &, run_param &);
void advance_step(wf_complex *, sch_moment &, sch_poisson &, run_param &);
void calc_moment(wf_complex *, sch_moment &, run_param &);
void calc_husimi_df_x(wf_complex *, sch_moment &, run_param &, wf_real *);
void calc_energy(wf_complex *, sch_moment &, run_param &);
void calc_pot_harmonic(sch_moment &, run_param &);
void calc_pot_plummer(sch_moment &, run_param &);
void calc_pot_poisson(sch_moment &, sch_poisson &, run_param &);
void calc_pot_poisson_periodic(sch_moment &, sch_poisson &, run_param &);
void calc_pot_poisson_isolated(sch_moment &, sch_poisson &, run_param &);
void init_gk(sch_poisson &, run_param &);
void init_gk_periodic(sch_poisson &, run_param &);
void init_gk_isolated(sch_poisson &, run_param &);
void init_gk_periodic_spectral(sch_poisson &, run_param &);   // continuous k^2
void init_gk_periodic_discrete(sch_poisson &, run_param &);   // 7-point difference Laplacian
