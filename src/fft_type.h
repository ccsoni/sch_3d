#include <fftw3.h>

namespace sch_fft {

  template <typename T>
  struct traits;  // 未定義（float/double以外は使わせない）

  template <>
  struct traits<float> {
    using complex_type = fftwf_complex;
    using plan_type    = fftwf_plan;
    static constexpr auto init_threads      = fftwf_init_threads;
    static constexpr auto init_plan         = fftwf_plan_with_nthreads;
    static constexpr auto malloc            = fftwf_malloc;
    static constexpr auto free              = fftwf_free;
    static constexpr auto plan_dft_3d       = fftwf_plan_dft_3d;
    static constexpr auto plan_many_dft     = fftwf_plan_many_dft;
    static constexpr auto plan_many_dft_r2c = fftwf_plan_many_dft_r2c;
    static constexpr auto plan_many_dft_c2r = fftwf_plan_many_dft_c2r;
    static constexpr auto plan_dft_r2c_3d   = fftwf_plan_dft_r2c_3d;
    static constexpr auto plan_dft_c2r_3d   = fftwf_plan_dft_c2r_3d;
    static constexpr auto execute_dft       = fftwf_execute_dft;
    static constexpr auto execute           = fftwf_execute;
    static constexpr auto destroy_plan      = fftwf_destroy_plan;
    static constexpr const char* label      = "single(fftwf)";
  };

  template <>
  struct traits<double> {
    using complex_type = fftw_complex;
    using plan_type    = fftw_plan;
    static constexpr auto init_threads      = fftw_init_threads;
    static constexpr auto init_plan         = fftw_plan_with_nthreads;
    static constexpr auto malloc            = fftw_malloc;
    static constexpr auto free              = fftw_free;
    static constexpr auto plan_dft_3d       = fftw_plan_dft_3d;
    static constexpr auto plan_many_dft     = fftw_plan_many_dft;
    static constexpr auto plan_many_dft_r2c = fftw_plan_many_dft_r2c;
    static constexpr auto plan_many_dft_c2r = fftw_plan_many_dft_c2r;
    static constexpr auto plan_dft_r2c_3d   = fftw_plan_dft_r2c_3d;
    static constexpr auto plan_dft_c2r_3d   = fftw_plan_dft_c2r_3d;
    static constexpr auto execute_dft       = fftw_execute_dft;
    static constexpr auto execute           = fftw_execute;
    static constexpr auto destroy_plan      = fftw_destroy_plan;
    static constexpr const char* label      = "double(fftw)";
  };

} // namespace sch_fft
