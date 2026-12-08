#include <cstdio>
#include <cstring>
//#include <format>
#include <sys/stat.h>
#include <sys/types.h>
#include "sch_3d.h"
#include "prototype.h"

int directory_exists(const std::string & dirname)
{
  /* 0: exists, 1: not exists */
  struct stat st;
  if(stat(dirname.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) return 0;
  else return -1;
}

void make_directory(const std::string & dirname)
{
  mode_t mode = S_IRWXU | S_IRGRP | S_IXGRP | S_IROTH | S_IXOTH;
  if(directory_exists(dirname) != 0) {
    mkdir(dirname.c_str(), mode);
  }
}

bool input_psi_header(const std::string & filename, run_param &hdr)
{

  FILE *fp = std::fopen(filename.c_str(), "rb");
  if (!fp) {
    std::fprintf(stderr, "input_psi_header: cannot open %s\n", filename.c_str());
    return false;
  }

  char magic[8];
  if (std::fread(magic, 1, sizeof(magic), fp) != sizeof(magic) ||
      std::memcmp(magic, "SCHIC001", sizeof(magic)) != 0) {
    std::fprintf(stderr, "input_psi_data: %s is not a fille written by output_psi_header. "
                 "(bad/missing magic tag)\n", filename.c_str());
    std::fclose(fp);
    return false;
  }

  static char name_buf[MODEL_NAME_LENGTH];
  if (std::fread(name_buf, 1, sizeof(name_buf), fp) != sizeof(name_buf)) {
    std::fclose(fp);
    return false;
  }
  name_buf[sizeof(name_buf) - 1] = '\0';
  hdr.model_name = name_buf;

  std::fread(&hdr.nstep, sizeof(int32_t), 1, fp);

  std::fread(&hdr.Lunit, sizeof(double), 1, fp);
  std::fread(&hdr.Tunit, sizeof(double), 1, fp);
  std::fread(&hdr.Munit, sizeof(double), 1, fp);

  std::fread(&hdr.xmax, sizeof(double), 1, fp);
  std::fread(&hdr.xmin, sizeof(double), 1, fp);
  std::fread(&hdr.ymax, sizeof(double), 1, fp);
  std::fread(&hdr.ymin, sizeof(double), 1, fp);
  std::fread(&hdr.zmax, sizeof(double), 1, fp);
  std::fread(&hdr.zmin, sizeof(double), 1, fp);

  std::fread(&hdr.delta_x, sizeof(double), 1, fp);
  std::fread(&hdr.delta_y, sizeof(double), 1, fp);
  std::fread(&hdr.delta_z, sizeof(double), 1, fp);

  std::fread(&hdr.vxmax, sizeof(double), 1, fp);
  std::fread(&hdr.vxmin, sizeof(double), 1, fp);
  std::fread(&hdr.vymax, sizeof(double), 1, fp);
  std::fread(&hdr.vymin, sizeof(double), 1, fp);
  std::fread(&hdr.vzmax, sizeof(double), 1, fp);
  std::fread(&hdr.vzmin, sizeof(double), 1, fp);

  std::fread(&hdr.delta_vx, sizeof(double), 1, fp);
  std::fread(&hdr.delta_vy, sizeof(double), 1, fp);
  std::fread(&hdr.delta_vz, sizeof(double), 1, fp);

  std::fread(&hdr.nmesh_p, sizeof(int64_t), 1, fp);
  std::fread(&hdr.nmesh_v, sizeof(int64_t), 1, fp);
  std::fread(&hdr.nmesh_x, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_y, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_z, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_vx, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_vy, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_vz, sizeof(int32_t), 1, fp);

  std::fread(&hdr.tnow, sizeof(double), 1, fp);
  std::fread(&hdr.tend, sizeof(double), 1, fp);
  std::fread(&hdr.dtime, sizeof(double), 1, fp);

  std::fread(&hdr.noutput, sizeof(int32_t), 1, fp);
  std::fread(&hdr.output_indx, sizeof(int32_t), 1, fp);
  hdr.output_timing.resize(hdr.noutput);
  std::fread(hdr.output_timing.data(), sizeof(double), hdr.noutput, fp);

  std::fread(&hdr.step_ratio, sizeof(double), 1, fp);
  std::fread(&hdr.hbar, sizeof(double), 1, fp);

  // boundary condition for Schrodinger / Poisson equations.
  uint32_t is_periodic_i = 0;
  std::fread(&is_periodic_i, sizeof(uint32_t), 1, fp);
  hdr.is_periodic_psi    = (is_periodic_i != 0);
  std::fread(&is_periodic_i, sizeof(uint32_t), 1, fp);
  hdr.is_periodic_phi    = (is_periodic_i != 0);

  uint32_t adaptive_sigma_i = 0;
  std::fread(&adaptive_sigma_i, sizeof(uint32_t), 1, fp);
  hdr.adaptive_sigma = (adaptive_sigma_i != 0);

  std::fread(&hdr.sigma_x, sizeof(double), 1, fp);
  std::fread(&hdr.sigma_y, sizeof(double), 1, fp);
  std::fread(&hdr.sigma_z, sizeof(double), 1, fp);
  std::fread(&hdr.husimi_sigma_cut, sizeof(double), 1, fp);

  std::fread(&hdr.mass, sizeof(double), 1, fp);
  std::fread(&hdr.Kene, sizeof(double), 1, fp);
  std::fread(&hdr.Wene, sizeof(double), 1, fp);

  std::vector<char> desc_buf(DESCRIPTION_LENGTH);
  if (std::fread(desc_buf.data(), 1, desc_buf.size(), fp) != desc_buf.size()) {
    std::fclose(fp);
    return false;
  }
  desc_buf[desc_buf.size() - 1] = '\0';
  hdr.description = desc_buf.data();

  std::fclose(fp);
  return true;
}

bool input_psi_header(FILE *fp, run_param &hdr)
{

  //  FILE *fp = std::fopen(filename.c_str(), "rb");

  char magic[8];
  if (std::fread(magic, 1, sizeof(magic), fp) != sizeof(magic) ||
      std::memcmp(magic, "SCHIC001", sizeof(magic)) != 0) {
    std::fprintf(stderr, "input_psi_data: This is not a fille written by output_psi_header. "
                 "(bad/missing magic tag).\n");
    std::fclose(fp);
    return false;
  }

  static char name_buf[MODEL_NAME_LENGTH];
  if (std::fread(name_buf, 1, sizeof(name_buf), fp) != sizeof(name_buf)) {
    std::fclose(fp);
    return false;
  }
  name_buf[sizeof(name_buf) - 1] = '\0';
  hdr.model_name = name_buf;

  std::fread(&hdr.nstep, sizeof(int32_t), 1, fp);

  std::fread(&hdr.Lunit, sizeof(double), 1, fp);
  std::fread(&hdr.Tunit, sizeof(double), 1, fp);
  std::fread(&hdr.Munit, sizeof(double), 1, fp);

  std::fread(&hdr.xmax, sizeof(double), 1, fp);
  std::fread(&hdr.xmin, sizeof(double), 1, fp);
  std::fread(&hdr.ymax, sizeof(double), 1, fp);
  std::fread(&hdr.ymin, sizeof(double), 1, fp);
  std::fread(&hdr.zmax, sizeof(double), 1, fp);
  std::fread(&hdr.zmin, sizeof(double), 1, fp);

  std::fread(&hdr.delta_x, sizeof(double), 1, fp);
  std::fread(&hdr.delta_y, sizeof(double), 1, fp);
  std::fread(&hdr.delta_z, sizeof(double), 1, fp);

  std::fread(&hdr.vxmax, sizeof(double), 1, fp);
  std::fread(&hdr.vxmin, sizeof(double), 1, fp);
  std::fread(&hdr.vymax, sizeof(double), 1, fp);
  std::fread(&hdr.vymin, sizeof(double), 1, fp);
  std::fread(&hdr.vzmax, sizeof(double), 1, fp);
  std::fread(&hdr.vzmin, sizeof(double), 1, fp);

  std::fread(&hdr.delta_vx, sizeof(double), 1, fp);
  std::fread(&hdr.delta_vy, sizeof(double), 1, fp);
  std::fread(&hdr.delta_vz, sizeof(double), 1, fp);

  std::fread(&hdr.nmesh_p, sizeof(int64_t), 1, fp);
  std::fread(&hdr.nmesh_v, sizeof(int64_t), 1, fp);
  std::fread(&hdr.nmesh_x, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_y, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_z, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_vx, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_vy, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_vz, sizeof(int32_t), 1, fp);

  std::fread(&hdr.tnow, sizeof(double), 1, fp);
  std::fread(&hdr.tend, sizeof(double), 1, fp);
  std::fread(&hdr.dtime, sizeof(double), 1, fp);

  std::fread(&hdr.noutput, sizeof(int32_t), 1, fp);
  std::fread(&hdr.output_indx, sizeof(int32_t), 1, fp);
  hdr.output_timing.resize(hdr.noutput);
  std::fread(hdr.output_timing.data(), sizeof(double), hdr.noutput, fp);

  std::fread(&hdr.step_ratio, sizeof(double), 1, fp);
  std::fread(&hdr.hbar, sizeof(double), 1, fp);

  // boundary condition for Schrodinger / Poisson equations.
  uint32_t is_periodic_i = 0;
  std::fread(&is_periodic_i, sizeof(uint32_t), 1, fp);
  hdr.is_periodic_psi    = (is_periodic_i != 0);
  std::fread(&is_periodic_i, sizeof(uint32_t), 1, fp);
  hdr.is_periodic_phi    = (is_periodic_i != 0);

  uint32_t adaptive_sigma_i = 0;
  std::fread(&adaptive_sigma_i, sizeof(uint32_t), 1, fp);
  hdr.adaptive_sigma = (adaptive_sigma_i != 0);

  std::fread(&hdr.sigma_x, sizeof(double), 1, fp);
  std::fread(&hdr.sigma_y, sizeof(double), 1, fp);
  std::fread(&hdr.sigma_z, sizeof(double), 1, fp);
  std::fread(&hdr.husimi_sigma_cut, sizeof(double), 1, fp);

  std::fread(&hdr.mass, sizeof(double), 1, fp);
  std::fread(&hdr.Kene, sizeof(double), 1, fp);
  std::fread(&hdr.Wene, sizeof(double), 1, fp);

  std::vector<char> desc_buf(DESCRIPTION_LENGTH);
  if (std::fread(desc_buf.data(), 1, desc_buf.size(), fp) != desc_buf.size()) {
    std::fclose(fp);
    return false;
  }
  desc_buf[desc_buf.size() - 1] = '\0';
  hdr.description = desc_buf.data();

  return true;
}

bool input_psi_data(wf_complex *psi, const std::string & filename, run_param &hdr)
{

  FILE *fp = std::fopen(filename.c_str(), "rb");
  if (!fp) {
    std::fprintf(stderr, "input_psi_data: cannot open %s\n", filename.c_str());
    return false;
  }

#if 1
  input_psi_header(fp, hdr);
#else
  char magic[8];
  if (std::fread(magic, 1, sizeof(magic), fp) != sizeof(magic) ||
      std::memcmp(magic, "SCHIC001", sizeof(magic)) != 0) {
    std::fprintf(stderr, "input_psi_data: %s is not a file written by output_psi_data(). "
                 "(bad/missing magic tag)\n", filename.c_str());
    std::fclose(fp);
    return false;
  }

  static char name_buf[MODEL_NAME_LENGTH];
  if (std::fread(name_buf, 1, sizeof(name_buf), fp) != sizeof(name_buf)) {
    std::fclose(fp);
    return false;
  }
  name_buf[sizeof(name_buf) - 1] = '\0';
  hdr.model_name = name_buf;

  std::fread(&hdr.nstep, sizeof(int32_t), 1, fp);

  std::fread(&hdr.Lunit, sizeof(double), 1, fp);
  std::fread(&hdr.Tunit, sizeof(double), 1, fp);
  std::fread(&hdr.Munit, sizeof(double), 1, fp);

  std::fread(&hdr.xmax, sizeof(double), 1, fp);
  std::fread(&hdr.xmin, sizeof(double), 1, fp);
  std::fread(&hdr.ymax, sizeof(double), 1, fp);
  std::fread(&hdr.ymin, sizeof(double), 1, fp);
  std::fread(&hdr.zmax, sizeof(double), 1, fp);
  std::fread(&hdr.zmin, sizeof(double), 1, fp);

  std::fread(&hdr.delta_x, sizeof(double), 1, fp);
  std::fread(&hdr.delta_y, sizeof(double), 1, fp);
  std::fread(&hdr.delta_z, sizeof(double), 1, fp);

  std::fread(&hdr.vxmax, sizeof(double), 1, fp);
  std::fread(&hdr.vxmin, sizeof(double), 1, fp);
  std::fread(&hdr.vymax, sizeof(double), 1, fp);
  std::fread(&hdr.vymin, sizeof(double), 1, fp);
  std::fread(&hdr.vzmax, sizeof(double), 1, fp);
  std::fread(&hdr.vzmin, sizeof(double), 1, fp);

  std::fread(&hdr.delta_vx, sizeof(double), 1, fp);
  std::fread(&hdr.delta_vy, sizeof(double), 1, fp);
  std::fread(&hdr.delta_vz, sizeof(double), 1, fp);

  std::fread(&hdr.nmesh_p, sizeof(int64_t), 1, fp);
  std::fread(&hdr.nmesh_v, sizeof(int64_t), 1, fp);
  std::fread(&hdr.nmesh_x, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_y, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_z, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_vx, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_vy, sizeof(int32_t), 1, fp);
  std::fread(&hdr.nmesh_vz, sizeof(int32_t), 1, fp);

  std::fread(&hdr.tnow, sizeof(double), 1, fp);
  std::fread(&hdr.tend, sizeof(double), 1, fp);
  std::fread(&hdr.dtime, sizeof(double), 1, fp);

  std::fread(&hdr.noutput, sizeof(int32_t), 1, fp);
  std::fread(&hdr.output_indx, sizeof(int32_t), 1, fp);
  hdr.output_timing.resize(hdr.noutput);
  std::fread(hdr.output_timing.data(), sizeof(double), hdr.noutput, fp);

  std::fread(&hdr.step_ratio, sizeof(double), 1, fp);
  std::fread(&hdr.hbar, sizeof(double), 1, fp);

  // boundary condition for Schrodinger / Poisson equations.
  uint32_t is_periodic_i = 0;
  std::fread(&is_periodic_i, sizeof(uint32_t), 1, fp);
  hdr.is_periodic_psi    = (is_periodic_i != 0);
  std::fread(&is_periodic_i, sizeof(uint32_t), 1, fp);
  hdr.is_periodic_phi    = (is_periodic_i != 0);

  uint32_t adaptive_sigma_i = 0;
  std::fread(&adaptive_sigma_i, sizeof(uint32_t), 1, fp);
  hdr.adaptive_sigma = (adaptive_sigma_i != 0);

  std::fread(&hdr.sigma_x, sizeof(double), 1, fp);
  std::fread(&hdr.sigma_y, sizeof(double), 1, fp);
  std::fread(&hdr.sigma_z, sizeof(double), 1, fp);
  std::fread(&hdr.husimi_sigma_cut, sizeof(double), 1, fp);

  std::fread(&hdr.mass, sizeof(double), 1, fp);
  std::fread(&hdr.Kene, sizeof(double), 1, fp);
  std::fread(&hdr.Wene, sizeof(double), 1, fp);

  std::vector<char> desc_buf(DESCRIPTION_LENGTH);
  if (std::fread(desc_buf.data(), 1, desc_buf.size(), fp) != desc_buf.size()) {
    std::fclose(fp);
    return false;
  }
  desc_buf[desc_buf.size() - 1] = '\0';
  hdr.description = desc_buf.data();
#endif

  std::fread(psi, sizeof(wf_complex), hdr.nmesh_p, fp);

  std::fclose(fp);

  return true;
}

bool output_snapshot(wf_complex *psi, struct sigma_t & sigma_3d, run_param &tr)
{
  if(tr.output_indx >= tr.noutput) return false;

  // tnow is accumulated by dtime, so the last epoch (= tend) is reached only up to rounding error
  if(tr.tnow >= tr.output_timing[tr.output_indx] - 1.0e-6*std::fabs(tr.dtime)){
    std::ostringstream output_dir_stream;
    output_dir_stream << tr.model_name << "-" << std::setw(3) << std::setfill('0') << tr.output_indx;
    make_directory(output_dir_stream.str());

    output_data(psi, sigma_3d, tr, output_dir_stream.str());
    tr.output_indx++;
  }

  return true;
}

bool output_data(wf_complex *psi, struct sigma_t & sigma_3d, run_param & tr, const std::string & output_dir)
{
#if 0
  std::string psi_filename = std::format("{}/{}-{:03d}.psi", output_dir, tr.model_name, tr.output_indx);
  std::string sig_filename = std::format("{}/{}-{:03d}.sig", output_dir, tr.model_name, tr.output_indx);
#else
  std::ostringstream psi_str;
  psi_str << output_dir << "/" << tr.model_name << "-" << std::setw(3) << std::setfill('0') << tr.output_indx << ".psi";
  std::string psi_filename = psi_str.str();

  std::ostringstream sig_str;
  sig_str << output_dir << "/" << tr.model_name << "-" << std::setw(3) << std::setfill('0') << tr.output_indx << ".sig";
  std::string sig_filename = sig_str.str();

  //  std::string psi_filename = tr.model_name + "_" + std::to_string(tr.output_indx) + ".psi";
  //  std::string sig_filename = tr.model_name + "_" + std::to_string(tr.output_indx) + ".sig";
#endif

  output_psi_data(psi, psi_filename, tr);
  //  output_sig_data(sigma_3d, sig_filename, tr);

  return true;

}

bool output_data(wf_complex *psi, struct sigma_t & sigma_3d, run_param & tr)
{
#if 0
  std::string psi_filename = std::format("{}-{:03d}.psi", tr.model_name, tr.output_indx);
  std::string sig_filename = std::format("{}-{:03d}.sig", tr.model_name, tr.output_indx);
#else
  std::ostringstream psi_str;
  psi_str << tr.model_name << "-" << std::setw(3) << std::setfill('0') << tr.output_indx << ".psi";
  std::string psi_filename = psi_str.str();

  std::ostringstream sig_str;
  sig_str << tr.model_name << "-" << std::setw(3) << std::setfill('0') << tr.output_indx << ".sig";
  std::string sig_filename = sig_str.str();

  //  std::string psi_filename = tr.model_name + "_" + std::to_string(tr.output_indx) + ".psi";
  //  std::string sig_filename = tr.model_name + "_" + std::to_string(tr.output_indx) + ".sig";
#endif

  output_psi_data(psi, psi_filename, tr);
  //  output_sig_data(sigma_3d, sig_filename, tr);

  return true;
}

bool output_psi_header(FILE *fp, run_param &tr)
{
  std::string magic = "SCHIC001";
  std::fwrite(magic.c_str(), 1, 8, fp);

  static char model_name_buf[MODEL_NAME_LENGTH];
  std::memset(model_name_buf, 0, sizeof(model_name_buf));
  std::snprintf(model_name_buf, sizeof(model_name_buf), "%s", tr.model_name.c_str());
  std::fwrite(model_name_buf, 1, MODEL_NAME_LENGTH, fp);

  std::fwrite(&tr.nstep, sizeof(int32_t), 1, fp);

  std::fwrite(&tr.Lunit, sizeof(double), 1, fp);
  std::fwrite(&tr.Tunit, sizeof(double), 1, fp);
  std::fwrite(&tr.Munit, sizeof(double), 1, fp);

  std::fwrite(&tr.xmax, sizeof(double), 1, fp);
  std::fwrite(&tr.xmin, sizeof(double), 1, fp);
  std::fwrite(&tr.ymax, sizeof(double), 1, fp);
  std::fwrite(&tr.ymin, sizeof(double), 1, fp);
  std::fwrite(&tr.zmax, sizeof(double), 1, fp);
  std::fwrite(&tr.zmin, sizeof(double), 1, fp);

  std::fwrite(&tr.delta_x, sizeof(double), 1, fp);
  std::fwrite(&tr.delta_y, sizeof(double), 1, fp);
  std::fwrite(&tr.delta_z, sizeof(double), 1, fp);

  std::fwrite(&tr.vxmax, sizeof(double), 1, fp);
  std::fwrite(&tr.vxmin, sizeof(double), 1, fp);
  std::fwrite(&tr.vymax, sizeof(double), 1, fp);
  std::fwrite(&tr.vymin, sizeof(double), 1, fp);
  std::fwrite(&tr.vzmax, sizeof(double), 1, fp);
  std::fwrite(&tr.vzmin, sizeof(double), 1, fp);

  std::fwrite(&tr.delta_vx, sizeof(double), 1, fp);
  std::fwrite(&tr.delta_vy, sizeof(double), 1, fp);
  std::fwrite(&tr.delta_vz, sizeof(double), 1, fp);

  std::fwrite(&tr.nmesh_p, sizeof(int64_t), 1, fp);
  std::fwrite(&tr.nmesh_v, sizeof(int64_t), 1, fp);
  std::fwrite(&tr.nmesh_x, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.nmesh_y, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.nmesh_z, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.nmesh_vx, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.nmesh_vy, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.nmesh_vz, sizeof(int32_t), 1, fp);

  std::fwrite(&tr.tnow, sizeof(double), 1, fp);
  std::fwrite(&tr.tend, sizeof(double), 1, fp);
  std::fwrite(&tr.dtime, sizeof(double), 1, fp);

  std::fwrite(&tr.noutput, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.output_indx, sizeof(int32_t), 1, fp);
  std::fwrite(tr.output_timing.data(), sizeof(double), tr.noutput, fp);

  std::fwrite(&tr.step_ratio, sizeof(double), 1, fp);
  std::fwrite(&tr.hbar, sizeof(double), 1, fp);

  uint32_t is_periodic_i;
  is_periodic_i = tr.is_periodic_psi ? 1 : 0;
  std::fwrite(&is_periodic_i, sizeof(uint32_t), 1, fp);
  is_periodic_i = tr.is_periodic_phi ? 1 : 0;
  std::fwrite(&is_periodic_i, sizeof(uint32_t), 1, fp);

  uint32_t adaptive_sigma_i = tr.adaptive_sigma ? 1 : 0;
  std::fwrite(&adaptive_sigma_i, sizeof(uint32_t), 1, fp);

  std::fwrite(&tr.sigma_x, sizeof(double), 1, fp);
  std::fwrite(&tr.sigma_y, sizeof(double), 1, fp);
  std::fwrite(&tr.sigma_z, sizeof(double), 1, fp);
  std::fwrite(&tr.husimi_sigma_cut, sizeof(double), 1, fp);

  std::fwrite(&tr.mass, sizeof(double), 1, fp);
  std::fwrite(&tr.Kene, sizeof(double), 1, fp);
  std::fwrite(&tr.Wene, sizeof(double), 1, fp);

  static char description_buf[DESCRIPTION_LENGTH];
  std::memset(description_buf, 0, DESCRIPTION_LENGTH);
  std::snprintf(description_buf, DESCRIPTION_LENGTH, "%s", tr.description.c_str());
  std::fwrite(description_buf, 1, DESCRIPTION_LENGTH, fp);

  return true;
}

bool output_psi_data(wf_complex *psi, const std::string & filename, run_param &tr)
{
  FILE *fp = std::fopen(filename.c_str(), "wb");

#if 1
  output_psi_header(fp, tr);
#else
  std::string magic = "SCHIC001";
  std::fwrite(magic.c_str(), 1, 8, fp);

  static char model_name_buf[MODEL_NAME_LENGTH];
  std::memset(model_name_buf, 0, sizeof(model_name_buf));
  std::snprintf(model_name_buf, sizeof(model_name_buf), "%s", tr.model_name.c_str());
  std::fwrite(model_name_buf, 1, MODEL_NAME_LENGTH, fp);

  std::fwrite(&tr.nstep, sizeof(int32_t), 1, fp);

  std::fwrite(&tr.Lunit, sizeof(double), 1, fp);
  std::fwrite(&tr.Tunit, sizeof(double), 1, fp);
  std::fwrite(&tr.Munit, sizeof(double), 1, fp);

  std::fwrite(&tr.xmax, sizeof(double), 1, fp);
  std::fwrite(&tr.xmin, sizeof(double), 1, fp);
  std::fwrite(&tr.ymax, sizeof(double), 1, fp);
  std::fwrite(&tr.ymin, sizeof(double), 1, fp);
  std::fwrite(&tr.zmax, sizeof(double), 1, fp);
  std::fwrite(&tr.zmin, sizeof(double), 1, fp);

  std::fwrite(&tr.delta_x, sizeof(double), 1, fp);
  std::fwrite(&tr.delta_y, sizeof(double), 1, fp);
  std::fwrite(&tr.delta_z, sizeof(double), 1, fp);

  std::fwrite(&tr.vxmax, sizeof(double), 1, fp);
  std::fwrite(&tr.vxmin, sizeof(double), 1, fp);
  std::fwrite(&tr.vymax, sizeof(double), 1, fp);
  std::fwrite(&tr.vymin, sizeof(double), 1, fp);
  std::fwrite(&tr.vzmax, sizeof(double), 1, fp);
  std::fwrite(&tr.vzmin, sizeof(double), 1, fp);

  std::fwrite(&tr.delta_vx, sizeof(double), 1, fp);
  std::fwrite(&tr.delta_vy, sizeof(double), 1, fp);
  std::fwrite(&tr.delta_vz, sizeof(double), 1, fp);

  std::fwrite(&tr.nmesh_p, sizeof(int64_t), 1, fp);
  std::fwrite(&tr.nmesh_v, sizeof(int64_t), 1, fp);
  std::fwrite(&tr.nmesh_x, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.nmesh_y, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.nmesh_z, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.nmesh_vx, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.nmesh_vy, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.nmesh_vz, sizeof(int32_t), 1, fp);

  std::fwrite(&tr.tnow, sizeof(double), 1, fp);
  std::fwrite(&tr.tend, sizeof(double), 1, fp);
  std::fwrite(&tr.dtime, sizeof(double), 1, fp);

  std::fwrite(&tr.noutput, sizeof(int32_t), 1, fp);
  std::fwrite(&tr.output_indx, sizeof(int32_t), 1, fp);
  std::fwrite(tr.output_timing.data(), sizeof(double), tr.noutput, fp);

  std::fwrite(&tr.step_ratio, sizeof(double), 1, fp);
  std::fwrite(&tr.hbar, sizeof(double), 1, fp);

  uint32_t is_periodic_i;
  is_periodic_i = tr.is_periodic_psi ? 1 : 0;
  std::fwrite(&is_periodic_i, sizeof(uint32_t), 1, fp);
  is_periodic_i = tr.is_periodic_phi ? 1 : 0;
  std::fwrite(&is_periodic_i, sizeof(uint32_t), 1, fp);

  uint32_t adaptive_sigma_i = tr.adaptive_sigma ? 1 : 0;
  std::fwrite(&adaptive_sigma_i, sizeof(uint32_t), 1, fp);

  std::fwrite(&tr.sigma_x, sizeof(double), 1, fp);
  std::fwrite(&tr.sigma_y, sizeof(double), 1, fp);
  std::fwrite(&tr.sigma_z, sizeof(double), 1, fp);
  std::fwrite(&tr.husimi_sigma_cut, sizeof(double), 1, fp);

  std::fwrite(&tr.mass, sizeof(double), 1, fp);
  std::fwrite(&tr.Kene, sizeof(double), 1, fp);
  std::fwrite(&tr.Wene, sizeof(double), 1, fp);

  static char description_buf[DESCRIPTION_LENGTH];
  std::memset(description_buf, 0, DESCRIPTION_LENGTH);
  std::snprintf(description_buf, DESCRIPTION_LENGTH, "%s", tr.description.c_str());
  std::fwrite(description_buf, 1, DESCRIPTION_LENGTH, fp);
#endif

  std::fwrite(psi, sizeof(wf_complex), tr.nmesh_p, fp);

  std::fclose(fp);

  return true;
}

bool output_moment(sch_moment & mom, run_param & tr, const std::string & prefix)
{
  std::string dens_filename = prefix+".dens";
  std::string flux_filename = prefix+".flux";

  FILE *fp_dens = std::fopen(dens_filename.c_str(), "wb");
  output_psi_header(fp_dens, tr);

  std::fwrite(mom.dens, sizeof(wf_real), tr.nmesh_p, fp_dens);

  fclose(fp_dens);

  FILE *fp_flux = std::fopen(flux_filename.c_str(), "wb");
  output_psi_header(fp_flux, tr);

  std::fwrite(mom.flux_x, sizeof(wf_real), tr.nmesh_p, fp_flux);
  std::fwrite(mom.flux_y, sizeof(wf_real), tr.nmesh_p, fp_flux);
  std::fwrite(mom.flux_z, sizeof(wf_real), tr.nmesh_p, fp_flux);

  fclose(fp_flux);

  return true;
}

void print_psi_header(const run_param &hdr)
{
  std::printf("model_name        = %s\n", hdr.model_name.c_str());
  std::printf("nstep             = %d\n", hdr.nstep);
  std::printf("Lunit             = %.15e\n", hdr.Lunit);
  std::printf("Tunit             = %.15e\n", hdr.Tunit);
  std::printf("Munit             = %.15e\n", hdr.Munit);
  std::printf("xmin, xmax        = %.15e, %.15e\n", hdr.xmin, hdr.xmax);
  std::printf("ymin, ymax        = %.15e, %.15e\n", hdr.ymin, hdr.ymax);
  std::printf("zmin, zmax        = %.15e, %.15e\n", hdr.zmin, hdr.zmax);
  std::printf("delta_x,y,z       = %.15e, %.15e, %.15e\n", hdr.delta_x, hdr.delta_y, hdr.delta_z);
  std::printf("vxmin, vxmax      = %.15e, %.15e\n", hdr.vxmin, hdr.vxmax);
  std::printf("vymin, vymax      = %.15e, %.15e\n", hdr.vymin, hdr.vymax);
  std::printf("vzmin, vzmax      = %.15e, %.15e\n", hdr.vzmin, hdr.vzmax);
  std::printf("delta_vx,y,z      = %.15e, %.15e, %.15e\n", hdr.delta_vx, hdr.delta_vy, hdr.delta_vz);
  std::printf("nmesh_p           = %lld\n", (long long)hdr.nmesh_p);
  std::printf("nmesh_v           = %lld\n", (long long)hdr.nmesh_v);
  std::printf("nmesh_x,y,z       = %d, %d, %d\n", hdr.nmesh_x, hdr.nmesh_y, hdr.nmesh_z);
  std::printf("nmesh_vx,vy,vz    = %d, %d, %d\n", hdr.nmesh_vx, hdr.nmesh_vy, hdr.nmesh_vz);
  std::printf("tnow              = %.15e\n", hdr.tnow);
  std::printf("tend              = %.15e\n", hdr.tend);
  std::printf("dtime             = %.15e\n", hdr.dtime);
  std::printf("noutput           = %d\n", hdr.noutput);
  std::printf("output_indx       = %d\n", hdr.output_indx);
  std::printf("output_timing     = [");
  for (size_t i = 0; i < hdr.output_timing.size(); i++)
    std::printf("%s%.6e", (i == 0 ? "" : ", "), hdr.output_timing[i]);
  std::printf("]\n");
  std::printf("step_ratio        = %.15e\n", hdr.step_ratio);
  std::printf("hbar              = %.15e\n", hdr.hbar);
  std::printf("is_periodic_psi   = %s\n", hdr.is_periodic_psi ? "true" : "false");
  std::printf("is_periodic_phi   = %s\n", hdr.is_periodic_phi ? "true" : "false");
  std::printf("adaptive_sigma    = %s\n", hdr.adaptive_sigma ? "true" : "false");
  std::printf("sigma_x, y, z     = %.15e, %.15e, %.15e\n", hdr.sigma_x, hdr.sigma_y, hdr.sigma_z);
  std::printf("husimi_sigma_cut  = %.15e\n", hdr.husimi_sigma_cut);
  std::printf("mass              = %.15e\n", hdr.mass);
  std::printf("Kene              = %.15e\n", hdr.Kene);
  std::printf("Wene              = %.15e\n", hdr.Wene);
  std::printf("description       = %s\n", hdr.description.c_str());
}
