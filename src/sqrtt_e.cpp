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
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include <fmt/core.h>

#include "openmc/constants.h"        // K_BOLTZMANN, SQRT_PI
#include "openmc/error.h"            // fatal_error, warning, write_message
#include "openmc/hdf5_interface.h"   // file_open, read_attribute, read_dataset
#include "openmc/majorant.h"
#include "openmc/math_functions.h"   // faddeeva
#include "openmc/nuclide.h"          // Nuclide, data::nuclides
#include "openmc/sqrtt_e.h"
#include "openmc/wmp.h"              // WindowedMultipole, MP_*, FIT_*,
                                     // broaden_wmp_polynomials

namespace openmc {

//============================================================================
// Configuration defaults
//============================================================================

namespace sqrtt_e_config {

bool        enabled       = false;   // OFF by default — opt-in
std::string library_path  =
  "/home/pevraert/library_generation/hdf5_files/majorant_wmp";
double      T_min         = 293.0;
double      T_max         = 3000.0;
double temp_margin = 30.0;
double      safety_factor_sqrtte = 0.0;

double reconr_err_max = 0.001;
double reconr_err_lim = 0.0001;
double reconr_err_int = reconr_err_lim / 20000.0;  // same as prototype reconr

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

//==============================================================================
// RECONR reconstruction (ported from the prototype reconr algorithm)
//==============================================================================
//! This is a serial port of the prototype reconr algorithm. The reconstruction
//! refines an initial sqrt(E)-equispaced grid (taken from the windowed
//! multipole window structure) using two passes:
//!   - Pass 1: coarse refinement against err_max
//!   - Pass 2: fine refinement against err_lim with an area (integral) threshold
//!
//! All interpolation is performed in sqrt(E) space: the trial point is the
//! sqrt(E)-midpoint of the interval, and the interpolated value it is tested
//! against is the sqrt(E)-linear interpolant (which, at the sqrt(E)-midpoint,
//! is the average of the endpoints). The runtime majorant lookup in
//! NeutronMajorant::calculate_neutron_xs() interpolates in the same space so
//! the reconstruction's error bound holds.
//!
//! The cross section evaluator is NeutronMajorant::calculate_max_smooth_xs(),
//! which already majorizes over the nuclide's temperature grid (WMP/sqrtT_E
//! fast path with ACE fallback) - the C++ analog of the prototype's
//! calculate_nuclide_majorant_xs().


bool NeutronMajorant::reconr_truncate_midpoint(
  double e_last, double e_next, double & e_half) const
{
  // Mirror the prototype's float(f"{x:.Ne}") behavior: print with N digits
  // after the decimal point (== N+1 significant digits) and re-parse.
  auto trunc = [](double x, int prec) -> double {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*e", prec, x);
    return std::strtod(buf, nullptr);
  };

  // [RECONR CHANGE] Midpoint taken in sqrt(E) space (was the arithmetic mean
  // in E): u_half = (sqrt(e_last) + sqrt(e_next)) / 2, then mapped back to
  // energy. This is what makes the convergence test a sqrt(E)-linear test.
  const double u_half = 0.5 * (std::sqrt(e_last) + std::sqrt(e_next));
  const double mid = u_half * u_half;

  double e_h = trunc(mid, 7);
  double e_l = trunc(e_last, 7);
  double e_n = trunc(e_next, 7);

  if (e_h == e_l || e_h == e_n) {
    e_h = trunc(mid, 9);
    e_l = trunc(e_last, 9);
    e_n = trunc(e_next, 9);
    if (e_h == e_l || e_h == e_n) {
      e_half = e_h;
      return true; // converged — cannot refine this interval any further
    }
  }

  e_half = e_h;
  return false;
}

std::vector<double> NeutronMajorant::reconstruct_nuclide_smooth_grid(
  const Nuclide & nuc, double E_lo, double E_hi) const
{
  // ---------------------------------------------------------------------------
  // Initial sqrt(E)-equispaced point grid taken from the WMP window structure
  // (start at sqrt(E_lo), step by the window spacing in sqrt(eV)).
  // ---------------------------------------------------------------------------
  std::vector<double> point_grid;
  const double spacing = 1.0 / nuc.multipole_->inv_spacing_;
  const double sqrt_lo = std::sqrt(E_lo);
  if (spacing > 0.0) {
    for (int i = 0;; ++i) {
      const double s = sqrt_lo + i * spacing;
      const double e = s * s;
      if (e >= E_hi) {
        break;
      }
      point_grid.push_back(e);
    }
  }
  if (point_grid.empty() || point_grid.front() > E_lo) {
    point_grid.insert(point_grid.begin(), E_lo);
  }
  if (point_grid.back() < E_hi) {
    point_grid.push_back(E_hi);
  }

  // ---------------------------------------------------------------------------
  // [RECONR CHANGE] Seed the grid with resonance peak locations from the WMP
  // poles. Each pole is stored in sqrt(E) space; its real part is sqrt(E_peak),
  // so E_peak = Re(pole)^2. Seeding these guarantees a grid point on every
  // resonance, so the adaptive bisection refines AROUND a known peak instead
  // of potentially stepping over a thin resonance between sqrt(E)-equispaced
  // samples (the failure mode for thin high-energy resonances).
  // ---------------------------------------------------------------------------
  {
    const auto& wmp = *nuc.multipole_;
    const int n_poles = static_cast<int>(wmp.data_.shape(0));
    for (int i_pole = 0; i_pole < n_poles; ++i_pole) {
      const std::complex<double> pole = wmp.data_(i_pole, MP_EA);
      const double u_peak = pole.real();        // sqrt(E) at the resonance
      const double e_peak = u_peak * u_peak;    // resonance energy
      if (e_peak > E_lo && e_peak < E_hi) {
        point_grid.push_back(e_peak);
      }
    }
  }

  // Merge the seeded peaks with the sqrt(E)-equispaced background: sort
  // ascending and drop exact duplicates. E_lo and E_hi remain the endpoints
  // because the seeds are filtered to the open interval (E_lo, E_hi).
  std::sort(point_grid.begin(), point_grid.end());
  point_grid.erase(std::unique(point_grid.begin(), point_grid.end()),
                   point_grid.end());

  // Cache repeated (expensive) cross section evaluations.
  std::unordered_map<double, double> cache;
  auto eval = [&](double e) -> double {
    auto it = cache.find(e);
    if (it != cache.end()) {
      return it->second;
    }
    const double xs = calculate_max_smooth_xs(e, nuc);
    cache.emplace(e, xs);
    return xs;
  };

  // [RECONR CHANGE] sqrt(E)-linear interpolant of (s_last, s_next) at e_mid
  // (was the plain endpoint average / linear-in-E interpolation). Used by both
  // refinement passes below.
  auto interp_sqrtE = [](double e_last, double e_next, double s_last,
                        double s_next, double e_mid) -> double {
    const double u0 = std::sqrt(e_last);
    const double u1 = std::sqrt(e_next);
    const double f = (std::sqrt(e_mid) - u0) / (u1 - u0);
    return (1.0 - f) * s_last + f * s_next;
  };

  // ---------------------------------------------------------------------------
  // Pass 1: coarse refinement against err_max.
  // ---------------------------------------------------------------------------
  std::vector<double> energy_grid;
  std::vector<double> xs_grid;
  {
    const double last_e = point_grid.back();
    std::size_t i = 0;
    while (i + 1 < point_grid.size()) {
      const double e_last = point_grid[i];
      const double e_next = point_grid[i + 1];
      if (e_last >= last_e) {
        break;
      }

      const double s_last = eval(e_last);
      const double s_next = eval(e_next);

      double e_half;
      const bool converged = reconr_truncate_midpoint(e_last, e_next, e_half);
      const double s_half = eval(e_half);
      const double s_interp = interp_sqrtE(e_last, e_next, s_last, s_next, e_half);
      const double err =
        (s_half != 0.0) ? std::abs(s_half - s_interp) / s_half : 0.0;

      if (err > sqrtt_e_config::reconr_err_max && !converged) {
        point_grid.insert(point_grid.begin() + (i + 1), e_half);
      } else {
        energy_grid.push_back(e_last);
        xs_grid.push_back(s_last);
        ++i;
      }
    }
    energy_grid.push_back(point_grid.back());
    xs_grid.push_back(eval(point_grid.back()));
  }

  // ---------------------------------------------------------------------------
  // Pass 2: fine refinement against err_lim with an area (integral) threshold.
  // The relative-error test uses sqrt(E)-linear interpolation, but the area is
  // kept in physical E-space (it represents a contribution to the integral of
  // sigma over E and matches the err_int calibration).
  // ---------------------------------------------------------------------------
  {
    const double last_e = energy_grid.back();
    std::size_t i = 0;
    while (i + 1 < energy_grid.size()) {
      const double e = energy_grid[i];
      const double e_next = energy_grid[i + 1];
      if (e >= last_e) {
        break;
      }

      const double s = xs_grid[i];
      const double s_next = xs_grid[i + 1];

      double e_half;
      const bool converged = reconr_truncate_midpoint(e, e_next, e_half);
      const double s_half = eval(e_half);
      const double s_interp = interp_sqrtE(e, e_next, s, s_next, e_half);
      const double err =
        (s_half != 0.0) ? std::abs(s_half - s_interp) / s_half : 0.0;
      const double area = 0.5 * std::abs(s_half - s_interp) * (e_next - e);

      if (err > sqrtt_e_config::reconr_err_lim && area > sqrtt_e_config::reconr_err_int && !converged) {
        energy_grid.insert(energy_grid.begin() + (i + 1), e_half);
        xs_grid.insert(xs_grid.begin() + (i + 1), s_half);
      } else {
        ++i;
      }
    }
  }


  // ---------------------------------------------------

  // Only the reconstructed energy support is needed: the macroscopic majorant
  // XS is rebuilt by fill_material_maj_xs() over the unionized grid, and the
  // (1 + err_max) conservativeness margin is applied there.
  return energy_grid;
}


} // namespace openmc