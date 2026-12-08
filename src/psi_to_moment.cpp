#include "sch_3d.h"
#include "prototype.h"

int main(int argc, char **argv)
{
  run_param tr;

  // initialization of the FFTW library for multitheading environment
  fft::init_threads();
  fft::init_plan(omp_get_max_threads());

  if(argc != 4) {
    std::fprintf(stderr, "# Usage :: %s <input psi data> <parameter file> <prefix of moment files>\n", argv[0]);
  }
  tr.input_param(argv[2]);

  wf_complex *psi;
  psi = static_cast<wf_complex *>(std::aligned_alloc(64, sizeof(wf_complex)*tr.nmesh_p));

  // declaration of moment class
  sch_moment psi_moment{.is_husimi=false};
  //sch_moment husimi_moment{.is_husimi=true};

  psi_moment.alloc(tr);

  input_psi_data(psi, std::string(argv[1]), tr);

  calc_moment(psi, psi_moment, tr);

  //output_moment(psi_moment, tr, std::string(argv[3]));

  FILE *fp = std::fopen("moment_x.txt", "w");
  const int32_t iy = tr.nmesh_y/2 - 1;
  const int32_t iz = tr.nmesh_z/2 - 1;
  for ( int ix = 0; ix < tr.nmesh_x; ix++ ) {
    const int64_t im = iz + static_cast<int64_t>(tr.nmesh_z)*(iy + tr.nmesh_y * ix );
    const float x = tr.xmin + ( ix + 0.5 ) * tr.delta_x;
    std::fprintf(fp, "%14.6e %14.6e %14.6e \n", x, psi_moment.dens[im], psi_moment.flux_x[im]);
  }
  std::fclose(fp);

  // Husimi DF f(x, vx) on the x-axis (iy = nmesh_y/2-1, iz = nmesh_z/2-1)
  // sch_moment is used only for the FFT buffer/plan of the Husimi transform.
  wf_real *df_x = static_cast<wf_real *>(std::aligned_alloc(64, sizeof(wf_real)*tr.nmesh_x*tr.nmesh_x));
  calc_husimi_df_x(psi, psi_moment, tr, df_x);

  fp = std::fopen("husimi_x_vx.txt", "w");
  std::fprintf(fp, "# x  vx  f_H(x,vx)\n");
  for ( int ix = 0; ix < tr.nmesh_x; ix++ ) {
    const float x = tr.xmin + ( ix + 0.5 ) * tr.delta_x;
    for ( int j = 0; j < tr.nmesh_x; j++ ) {
      const float vx = tr.hbar * 2.0 * MATH_PI * ( j - tr.nmesh_x/2 ) / ( tr.nmesh_x * tr.delta_x );
      std::fprintf(fp, "%14.6e %14.6e %14.6e\n", x, vx, df_x[static_cast<int64_t>(ix)*tr.nmesh_x + j]);
    }
    std::fprintf(fp, "\n");  // blank line between x for gnuplot pm3d
  }
  std::fclose(fp);
  std::free(df_x);

};
