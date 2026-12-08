#include "sch_3d.h"
#include "vec3d.h"

wf_complex coherent_wavefunc(vec3d<wf_real> pos,
                             vec3d<wf_real> pos_c, vec3d<wf_real> vel_c,
                             wf_real sigma_p, wf_real hbar)
{
  wf_real packet = exp(-0.25*(pos-pos_c)*(pos-pos_c)/SQR(sigma_p));
  wf_complex wf = std::polar(packet, vel_c*(pos-pos_c)/hbar);
  wf_real C = 1.0/CUBE(QUAD_ROOT_2PI*std::sqrt(sigma_p));

  return wf*C;
}

// tr.n_res :: ratio of spatial/velocity resolution to the mesh spacings
void setup_grid(run_param & tr, double Lbox)
{
  tr.xmax = tr.ymax = tr.zmax = 0.5*Lbox;
  tr.xmin = tr.ymin = tr.zmin = -0.5*Lbox;

  tr.delta_x = (tr.xmax - tr.xmin) / tr.nmesh_x;
  tr.delta_y = (tr.ymax - tr.ymin) / tr.nmesh_y;
  tr.delta_z = (tr.zmax - tr.zmin) / tr.nmesh_z;

  tr.sigma_x = tr.n_res * tr.delta_x;
  tr.sigma_y = tr.n_res * tr.delta_y;
  tr.sigma_z = tr.n_res * tr.delta_z;

  double sigma_vx = tr.hbar / (2.0*tr.sigma_x);
  double sigma_vy = tr.hbar / (2.0*tr.sigma_y);
  double sigma_vz = tr.hbar / (2.0*tr.sigma_z);

  tr.vxmax = MATH_PI*tr.hbar/tr.delta_x;
  tr.vymax = MATH_PI*tr.hbar/tr.delta_y;
  tr.vzmax = MATH_PI*tr.hbar/tr.delta_z;

  tr.vxmin = -MATH_PI*tr.hbar/tr.delta_x;
  tr.vymin = -MATH_PI*tr.hbar/tr.delta_y;
  tr.vzmin = -MATH_PI*tr.hbar/tr.delta_z;

  tr.delta_vx = sigma_vx/tr.n_res;
  tr.delta_vy = sigma_vy/tr.n_res;
  tr.delta_vz = sigma_vz/tr.n_res;

  tr.nmesh_vx = static_cast<int32_t>((tr.vxmax - tr.vxmin)/tr.delta_vx);
  tr.nmesh_vy = static_cast<int32_t>((tr.vymax - tr.vymin)/tr.delta_vy);
  tr.nmesh_vz = static_cast<int32_t>((tr.vzmax - tr.vzmin)/tr.delta_vz);

  tr.nmesh_v = tr.nmesh_vx * tr.nmesh_vy * tr.nmesh_vz;
}

void setup_IC(wf_complex *psi, run_param & tr)
{
  tr.Lunit = tr.Tunit = tr.Munit = 1.0;

  tr.tnow = 0.0;
  tr.nstep = 0;
  tr.output_indx = 0;

  double Lbox = 1.0;

  setup_grid(tr, Lbox);

  tr.is_periodic_psi = false;
  tr.is_periodic_phi = false;
  tr.adaptive_sigma = false;

  double delta_phys = fmin(fmin(tr.delta_x, tr.delta_y), tr.delta_z);
  tr.dtime = tr.step_ratio*SQR(delta_phys);

  std::printf("delta_x = %14.6e\n", tr.delta_x);
  std::printf("delta_y = %14.6e\n", tr.delta_y);
  std::printf("delta_z = %14.6e\n", tr.delta_z);
  std::printf("dtime = %14.6e\n", tr.dtime);


  const wf_complex I(0.0, 1.0);
  const wf_real Rcore = 0.25;
  const wf_real vx0 = -0.3;
  const wf_real vy0 = -0.3;
  const wf_real vz0 = -0.3;
  const wf_real rho0 = 3.0 / ( MATH_PI * Rcore * Rcore * Rcore );

  char ic_description[256];
  sprintf(ic_description,
          "Single streamed initial condition with a scaled velocity field."
          "(vx, vy, vz)=(x*vx0, y*vy0, z*vz0)/Rc with (vx0, vy0, vz,0) = (%14.6e %14.6e %14.6e) and Rc = %14.6e.", vx0, vy0, vz0, Rcore);
  tr.description = ic_description;

  if ( Rcore >= 0.5 * Lbox ) {
    std::printf( "Rcore shoulde be smaller than 0.5*Lbox\n" );
    std::exit(EXIT_FAILURE);
  }

  // theta = (1/(2*Rcore)*( x*x*vx0 + y*y*vy0 + z*z*vz0 )
  // velc = grad theta  = (1/Rcore)*( x*vx0, y*vy0, z*vz0)w
#pragma omp parallel for schedule(auto)
  for (int32_t ix = 0; ix < tr.nmesh_x; ix++) {
    for (int32_t iy = 0; iy < tr.nmesh_y; iy++) {
      for (int32_t iz = 0; iz < tr.nmesh_z; iz++) {

        wf_real x = tr.xmin + (static_cast<wf_real>(ix) + 0.5f) * tr.delta_x;
        wf_real y = tr.ymin + (static_cast<wf_real>(iy) + 0.5f) * tr.delta_y;
        wf_real z = tr.zmin + (static_cast<wf_real>(iz) + 0.5f) * tr.delta_z;
        int64_t im = iz + tr.nmesh_z * (iy + tr.nmesh_y * ix);

        wf_real r2 = x*x + y*y + z*z;
        wf_real r = std::sqrt( r2 );
        wf_real theta = 0.5 / Rcore * ( vx0*x*x + vy0*y*y + vz0*z*z );

        if ( r <= Rcore ) {
          wf_real rho = rho0 * ( 1.0 - r / Rcore );
          psi[im] = std::sqrt( rho ) * exp( I * static_cast<wf_real>( theta / tr.hbar ) );
        } else {
          psi[im] = wf_complex(0.0, 0.0);
        }

      }
    }
  }

}
