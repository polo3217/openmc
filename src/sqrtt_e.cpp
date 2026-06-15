//============================================================================
// sqrtt_e.cpp
//
// Continuous-temperature per-nuclide majorant cross section using Windowed
// Multipole (WMP) data + precomputed (a, b) coefficients loaded from HDF5.
//
// All WMP accessors here mirror what src/wmp.cpp uses:
//   wmp.window_info_[i].index_start / .index_end / .broaden_poly
//   wmp.data_(i_pole, MP_EA/MP_RS/MP_RA/MP_RF)
//   wmp.curvefit_(i_window, i_poly, FIT_S/FIT_A/FIT_F)
//   wmp.sqrt_awr_  wmp.inv_spacing_  wmp.E_min_  wmp.E_max_  wmp.fit_order_
//   wmp.fissionable_
//
// We deliberately call the existing public `broaden_wmp_polynomials()` and
// `faddeeva()` (both in openmc/math_functions.h) to inherit the proven
// math from wmp.cpp.  Re-deriving either would be a maintenance liability.
//============================================================================

#include "openmc/sqrtt_e.h"

#include <algorithm>
#include <atomic>
#include <array>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <stdexcept>
#include <string>

#include <fmt/core.h>

#include "openmc/constants.h"        // K_BOLTZMANN, SQRT_PI
#include "openmc/error.h"            // fatal_error, warning, write_message
#include "openmc/hdf5_interface.h"   // file_open, read_attribute, read_dataset
#include "openmc/math_functions.h"   // faddeeva
#include "openmc/nuclide.h"          // Nuclide, data::nuclides
#include "openmc/wmp.h"              // WindowedMultipole, MP_*, FIT_*,
                                     // broaden_wmp_polynomials

namespace openmc {

//============================================================================
// Configuration defaults
//============================================================================

namespace sqrtt_e_config {

bool        enabled       = false;   // OFF by default — opt-in
std::string library_path  =
  "/home/paule/open_mc_projects/MC-1D_DT/structured_code/src/hdf5_data";
double      T_min         = 293.0;
double      T_max         = 3000.0;
double      safety_factor_sqrtte = 0.0;

} // namespace sqrtt_e_config

//============================================================================
// Global table storage
//============================================================================

namespace data {
std::unordered_map<std::string, NuclideCoeffTable> sqrtt_e_tables;
} // namespace data


// Indicators

namespace stats {
std::atomic<std::uint64_t> n_sqrtt_e_success {0};
std::atomic<std::uint64_t> n_pole_evaluations {0};

// Split fallback reasons:
std::atomic<std::uint64_t> n_fb_disabled    {0};   // sqrtt_e_config::enabled == false
std::atomic<std::uint64_t> n_fb_no_wmp      {0};   // nuc.multipole_ == nullptr
std::atomic<std::uint64_t> n_fb_out_of_range{0};   // E outside [E_min, E_max]
std::atomic<std::uint64_t> n_fb_no_table    {0};   // no <NUCLIDE>.h5 loaded
}// namespace stats


//============================================================================
// NuclideCoeffTable::find  —  O(log N) pole lookup
//============================================================================

const double*
NuclideCoeffTable::find(int32_t i_pole, int& n_pairs) const
{
  auto it = std::lower_bound(pole_idx.begin(), pole_idx.end(), i_pole);
  if (it == pole_idx.end() || *it != i_pole) {
    n_pairs = 0;
    return nullptr;
  }
  int i = static_cast<int>(it - pole_idx.begin());
  n_pairs = offsets[i + 1] - offsets[i];
  return ab_data.data() + 2 * offsets[i];
}

//============================================================================
// HDF5 loader
//============================================================================

namespace {

void load_one_file(const std::filesystem::path& path)
{
  hid_t file_id = file_open(path.string(), 'r');

  // Major version must match. Minor version is informational.
  std::array<int, 2> version {};
  read_attribute(file_id, "version", version);
  constexpr int EXPECTED_MAJOR = 1;
  if (version[0] != EXPECTED_MAJOR) {
    file_close(file_id);
    fatal_error(fmt::format(
      "sqrtT_E file {} uses incompatible major version {}.{} "
      "(expected {}.x). Regenerate with csv_to_hdf5.py.",
      path.string(), version[0], version[1], EXPECTED_MAJOR));
  }

  std::string nuclide_name;
  read_attribute(file_id, "nuclide", nuclide_name);

  hid_t group = open_group(file_id, "coefficients");

  NuclideCoeffTable table;
  read_dataset(group, "pole_idx", table.pole_idx);
  read_dataset(group, "offsets",  table.offsets);

  // ab_data has HDF5 shape (M, 2). Read into a 2-D tensor (same pattern as
  // wmp.cpp uses for data_ and windows) then flatten into the CSR buffer.
  tensor::Tensor<double> ab2d;
  read_dataset(group, "ab_data", ab2d);
  const std::size_t M = ab2d.shape(0);
  table.ab_data.reserve(2 * M);
  for (std::size_t i = 0; i < M; ++i) {
    table.ab_data.push_back(ab2d(i, 0));
    table.ab_data.push_back(ab2d(i, 1));
  }

  close_group(group);
  file_close(file_id);

  // Cheap CSR-invariant check to catch malformed files at load time.
  if (table.offsets.empty() ||
      table.offsets.front() != 0 ||
      static_cast<size_t>(table.offsets.back()) * 2 != table.ab_data.size() ||
      table.offsets.size() != table.pole_idx.size() + 1) {
    fatal_error(fmt::format(
      "sqrtT_E file {} has inconsistent CSR layout.", path.string()));
  }

  data::sqrtt_e_tables[nuclide_name] = std::move(table);
}

} // anonymous namespace

void load_sqrtt_e_tables(const std::string& dir)
{
  namespace fs = std::filesystem;

  data::sqrtt_e_tables.clear();

  if (!fs::is_directory(dir)) {
    warning(fmt::format(
      "sqrtT_E library directory not found: {}. "
      "All evaluations will fall back to the legacy method.", dir));
    return;
  }

  int n_loaded = 0, n_failed = 0;
  for (const auto& entry : fs::directory_iterator(dir)) {
    if (entry.path().extension() != ".h5") continue;
    try {
      load_one_file(entry.path());
      ++n_loaded;
    } catch (const std::exception& e) {
      warning(fmt::format(
        "Failed to load sqrtT_E file {}: {}", entry.path().string(), e.what()));
      ++n_failed;
    }
  }

  write_message(5, "Loaded {} sqrtT_E coefficient tables from {} ({} failed).",
                n_loaded, dir, n_failed);
}

void free_sqrtt_e_tables()
{
  data::sqrtt_e_tables.clear();
}

//============================================================================
// Math helpers
//============================================================================

namespace {

// Per-pole total at (E, T). Mirrors wmp.cpp line ~157 — same formula:
//   w_val = faddeeva(z) * dopp * invE * SQRT_PI
//
// The user's data convention has fission folded into MP_RA, so we return
// sig_s + sig_a only. Standard WMP would additionally add MP_RF here when
// wmp.fissionable_ is true — see the wmp.cpp evaluate() function. If your
// (a,b) coefficients were trained against a total that excludes fission,
// uncomment the MP_RF block below.
double evaluate_one_pole_total(
  const WindowedMultipole& wmp, double E, double T, int i_pole)
{
  const double sqrtkT = std::sqrt(K_BOLTZMANN * T);
  const double sqrtE  = std::sqrt(E);
  const double invE   = 1.0 / E;
  const double dopp   = wmp.sqrt_awr_ / sqrtkT;

  const std::complex<double> z =
    (sqrtE - wmp.data_(i_pole, MP_EA)) * dopp;
  const std::complex<double> w_val =
    faddeeva(z) * dopp * invE * SQRT_PI;

  const double sig_s = (wmp.data_(i_pole, MP_RS) * w_val).real();
  const double sig_a = (wmp.data_(i_pole, MP_RA) * w_val).real();
  // const double sig_f = wmp.fissionable_
  //   ? (wmp.data_(i_pole, MP_RF) * w_val).real() : 0.0;

  return sig_s + sig_a;
}

// Curvefit contribution at temperature T for the window containing E.
// Calls the same public broaden_wmp_polynomials() that wmp.cpp uses, so
// any future correction to that broadening propagates automatically.
double evaluate_curve_fit_contribution(
  const WindowedMultipole& wmp, double E, double T, int i_window)
{
  const double sqrtkT = std::sqrt(K_BOLTZMANN * T);
  const double sqrtE  = std::sqrt(E);
  const double invE   = 1.0 / E;

  const auto& window = wmp.window_info_[i_window];
  const int n_terms  = wmp.fit_order_ + 1;

  double cf_s = 0.0, cf_a = 0.0;

  if (sqrtkT > 0.0 && window.broaden_poly) {
    const double dopp = wmp.sqrt_awr_ / sqrtkT;
    // n_terms is small (typically <= 16); heap alloc is negligible at
    // build time and avoids depending on MAX_POLY_COEFFICIENTS scoping.
    std::vector<double> poly(n_terms, 0.0);
    broaden_wmp_polynomials(E, dopp, n_terms, poly.data());

    for (int p = 0; p < n_terms; ++p) {
      cf_s += wmp.curvefit_(i_window, p, FIT_S) * poly[p];
      cf_a += wmp.curvefit_(i_window, p, FIT_A) * poly[p];
    }
  } else {
    // Unbroadened: polynomial in sqrtE starting at 1/E.
    double term = invE;
    for (int p = 0; p < n_terms; ++p) {
      cf_s += wmp.curvefit_(i_window, p, FIT_S) * term;
      cf_a += wmp.curvefit_(i_window, p, FIT_A) * term;
      term *= sqrtE;
    }
  }

  return cf_s + cf_a;
}

// Candidate temperatures for the per-pole max.  We always include T_min and
// T_max, plus any T = (a*E + b)^2 that lies strictly inside the bounds.
void collect_candidate_temperatures(
  const double* ab, int n_pairs, double E,
  double T_min, double T_max,
  std::vector<double>& T_out)
{
  const double sqrt_T_min = std::sqrt(T_min);
  const double sqrt_T_max = std::sqrt(T_max);

  T_out.clear();
  T_out.push_back(T_min);
  T_out.push_back(T_max);

  for (int k = 0; k < n_pairs; ++k) {
    const double a = ab[2 * k];
    const double b = ab[2 * k + 1];
    const double sqrt_T = a * E + b;
    if (sqrt_T > sqrt_T_min && sqrt_T < sqrt_T_max) {
      T_out.push_back(sqrt_T * sqrt_T);
    }
  }
}

// Window index for energy E — bit-for-bit match with wmp.cpp evaluate().
inline std::size_t window_index_for(const WindowedMultipole& wmp, double E)
{
  const double sqrtE = std::sqrt(E);
  return std::min(
    wmp.window_info_.size() - 1,
    static_cast<std::size_t>(
      (sqrtE - std::sqrt(wmp.E_min_)) * wmp.inv_spacing_));
}

} // anonymous namespace

//============================================================================
// Public evaluator
//============================================================================

bool evaluate_sqrtt_e_nuclide(
  const Nuclide& nuc, double E,
  double T_min, double T_max,
  double safety_factor_sqrtte,
  double& xs_out)
  {
  // ----- applicability checks -------------------------------------------
  if (!sqrtt_e_config::enabled)          { ++stats::n_fb_disabled;     return false; }
  if (!nuc.multipole_)                   { ++stats::n_fb_no_wmp;       return false; }

  const WindowedMultipole& wmp = *nuc.multipole_;
  if (E < wmp.E_min_ || E > wmp.E_max_)  { ++stats::n_fb_out_of_range; return false; }

  auto it = data::sqrtt_e_tables.find(nuc.name_);
  if (it == data::sqrtt_e_tables.end())  { ++stats::n_fb_no_table;     return false; }
  const NuclideCoeffTable& table = it->second;


  // ----- locate window and its pole range -------------------------------
  const std::size_t i_window = window_index_for(wmp, E);
  const auto& window         = wmp.window_info_[i_window];

  // ----- per-pole majorant ----------------------------------------------
  std::vector<double> T_candidates;
  T_candidates.reserve(8);

  double maj_xs = 0.0;
  for (int i_pole = window.index_start;
           i_pole <= window.index_end; ++i_pole) {
    int n_pairs = 0;
    const double* ab = table.find(i_pole, n_pairs);
    
    

    collect_candidate_temperatures(ab, n_pairs, E, T_min, T_max, T_candidates);

    //double pole_max = 0.0;// change to  minus infinity to handle negative pole contributions VERY IMPORTANT
    double pole_max = -std::numeric_limits<double>::infinity();
    for (double T : T_candidates) {
      ++stats::n_pole_evaluations;          
      const double v = evaluate_one_pole_total(wmp, E, T, i_pole);
      if (v > pole_max) pole_max = v;
      }
      maj_xs += pole_max;

  } // end for (i_pole)

  // ----- curvefit envelope ----------------------------------------------
  const double cf_lo =
    evaluate_curve_fit_contribution(wmp, E, T_min, static_cast<int>(i_window));
  const double cf_hi =
    evaluate_curve_fit_contribution(wmp, E, T_max, static_cast<int>(i_window));
  maj_xs += std::max(cf_lo, cf_hi);

  // ----- safety factor --------------------------------------------------

  ++stats::n_sqrtt_e_success;
  xs_out = maj_xs * (1.0 + safety_factor_sqrtte);
  return true;
}


} // namespace openmc