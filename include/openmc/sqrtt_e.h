#ifndef OPENMC_SQRTT_E_H
#define OPENMC_SQRTT_E_H
//============================================================================
// sqrtt_e.h
//
// Continuous-temperature per-nuclide majorant cross section using the
// "sqrt(T)-E" method on Windowed Multipole (WMP) data.
//
// For each pole, precomputed (a, b) coefficients give the temperature that
// maximizes that pole's contribution at energy E:
//     sqrt(T_maj) = a * E + b
// The majorant XS for a nuclide is then the sum, over poles in the window
// containing E, of the pole's contribution evaluated at its maj-temperature
// (clipped to [T_min, T_max]), plus the curvefit contribution, plus a
// safety factor.
//
// In-memory layout (per nuclide): CSR-packed coefficient table.
//   pole_idx[i]           : sorted ascending; pole indices that HAVE coeffs
//   offsets [i]           : start of (a,b) pairs in ab_data for pole i
//   ab_data [2*offsets[i] .. 2*offsets[i+1]): the (a,b) pairs for that pole
//
// O(log N) pole lookup via std::lower_bound on pole_idx (N is small because
// only poles with coefficients are stored; absent poles are skipped).
//
// Companion Python writer: csv_to_hdf5.py (produces matching HDF5 layout).
//============================================================================

#include <atomic>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>


namespace openmc {

// Forward declarations
class Nuclide;

//============================================================================
// Coefficient table for one nuclide (CSR layout).
//============================================================================

struct NuclideCoeffTable {
  std::vector<int32_t> pole_idx;  // size N, sorted ascending
  std::vector<int32_t> offsets;   // size N+1, monotonically non-decreasing
  std::vector<double>  ab_data;   // size 2 * offsets.back(), flat (a, b) pairs

  // Locate the (a, b) pairs for a given pole index.
  //
  // Returns
  //   nullptr  if i_pole is absent from this table; sets n_pairs = 0.
  //            Caller should treat this as "skip this pole".
  //   non-null pointer to the first (a, b) pair; sets n_pairs to the number
  //            of pairs (>= 1).  The pairs occupy 2*n_pairs consecutive
  //            doubles: a0, b0, a1, b1, ...
  const double* find(int32_t i_pole, int& n_pairs) const;
};

//============================================================================
// Configuration (lightweight settings without touching settings.h yet)
//
// All settable from C++ (or later, from Python / settings.xml).  Defaults are
// reasonable for a development run on the user's tree.
//============================================================================

namespace sqrtt_e_config {

// Master switch.  Default OFF — legacy discrete-T majorant behavior is
// preserved unless explicitly enabled.  When false, every call to
// evaluate_sqrtt_e_nuclide() returns false immediately and the caller
// falls back to its legacy path.
extern bool enabled;

// Where to find <NUCLIDE>.h5 coefficient files.
extern std::string library_path;

// Global temperature search bounds for the per-pole majorant T solve [K].
extern double T_min;
extern double T_max;

extern double temp_margin;   //!< ± K widening on per-nuclide temperature bounds

// Multiplicative safety factor applied to each per-nuclide majorant.
// Final returned XS = (1 + safety_factor) * raw_majorant
extern double safety_factor_sqrtte;

// RECONR reconstruction tolerances (only used when enabled == true).
extern double reconr_err_max;   //!< Coarse (pass 1) relative tolerance
extern double reconr_err_lim;   //!< Fine (pass 2) relative tolerance
extern double reconr_err_int;   //!< Area (integral) threshold, pass 2

} // namespace sqrtt_e_config

//============================================================================
// Global storage (populated by load_sqrtt_e_tables)
//============================================================================

namespace data {
extern std::unordered_map<std::string, NuclideCoeffTable> sqrtt_e_tables;
} // namespace data

//============================================================================
// Internal majorant (not part of the public API)
//============================================================================

namespace stats {
extern std::atomic<std::uint64_t> n_sqrtt_e_success;
extern std::atomic<std::uint64_t> n_pole_evaluations;
extern std::atomic<std::uint64_t> n_fb_disabled;
extern std::atomic<std::uint64_t> n_fb_no_wmp;
extern std::atomic<std::uint64_t> n_fb_out_of_range;
extern std::atomic<std::uint64_t> n_fb_no_table;
} // namespace stats // namespace stats

//============================================================================
// API
//============================================================================

// Load every *.h5 file in `dir` into data::sqrtt_e_tables. Replaces any
// previously loaded entries. Safe if the directory does not exist (logs a
// warning and leaves the table empty -> all evaluations will fall back).
void load_sqrtt_e_tables(const std::string& dir);

// Free all loaded tables.
void free_sqrtt_e_tables();

// Evaluate the per-nuclide majorant cross section at energy E over the
// temperature range [T_min, T_max] using the sqrtT_E method.
//
// On success: xs_out is set to the per-nuclide majorant (microscopic, barns).
// Returns true on success, false if the method is not applicable for this
// (nuclide, energy) pair. Falsy cases (caller must fall back):
//   - sqrtt_e_config::enabled is false
//   - nuclide has no WMP data
//   - energy < wmp.E_min_ or energy > wmp.E_max_
//   - no coefficient table loaded for this nuclide
//
// The safety_factor is applied internally before returning.
bool evaluate_sqrtt_e_nuclide(
  const Nuclide& nuc, double E,
  double T_min, double T_max,
  double safety_factor,
  double& xs_out);

} // namespace openmc

#endif // OPENMC_SQRTT_E_H