// [RECONR CHANGE] Added <algorithm> and <cmath> for std::sqrt/std::max used by
// the sqrt(E) lookup and the resolved-region bounds logic below. (The reconr
// reconstruction itself, and its <cstdio>/<cstdlib>/<unordered_map> includes,
// now live in majorant_reconr.cpp.)
#include <algorithm>
#include <cmath>
#include <fstream>


#include <fmt/core.h>

#include "openmc/capi.h"
#include "openmc/constants.h"
#include "openmc/geometry.h"
#include "openmc/majorant.h"
#include "openmc/material.h"
#include "openmc/nuclide.h"
#include "openmc/search.h"
#include "openmc/simulation.h"
#include "openmc/settings.h"
#include "openmc/sqrtt_e.h"
#include "openmc/thermal.h"
#include "openmc/universe.h"

namespace openmc {

//==============================================================================
// Global variables
//==============================================================================

namespace data {
std::unique_ptr<NeutronMajorant> n_majorant;
std::unique_ptr<PhotonMajorant> p_majorant;

} // namespace data

//==============================================================================
// Majorant implementation
//==============================================================================

Majorant::Majorant(int i_universe)
  : maj_universe_(i_universe)
{
  // Find all materials contained in the majorant's universe. This also obtains
  // the maximum density multiplier applied to that material.
  std::set<int> unique_materials;
  if (maj_universe_ == C_NONE || maj_universe_ >= model::universes.size()) {
    fatal_error( fmt::format("Invalid majorant universe: {}", maj_universe_));
  }

  const auto & maj_uni = model::universes[maj_universe_];
  for (int i_cell : maj_uni->cells_) {
    const auto & cell = model::cells[i_cell];

    // If the cell is filled with a material, it won't have any sub-cells.
    if (cell->type_ == Fill::MATERIAL) {
      // Loop over instances. TODO: confirm if this is unecessary and use 0 instead?
      for (int instance = 0; instance < cell->n_instances(); ++instance) {
        int i_material = cell->material(instance);
        if (i_material == C_NONE) continue;  // skip void cells

        // Check to see if we've found the contained material yet. If not, add to the set
        // of materials discovered and add to the map of density multipliers.
        if (unique_materials.count(i_material) == 0) {
          unique_materials.emplace(i_material);
          max_density_mult_[i_material] = cell->density_mult(instance);
        } else {
          // We've found this material already. Need to take the maximum density multiplier.
          max_density_mult_.at(i_material) =
            std::max(max_density_mult_.at(i_material),
                     cell->density_mult(instance));
        }
      }
    } else {
      // This cell is filled with a universe or lattice. Need to get the list of cells and
      // cell instances.
      const auto contained_cells = cell->get_contained_cells();
      for (const auto & [i_con_cell, contained_instances] : contained_cells) {
        const auto & contained_cell = model::cells[i_con_cell];

        // Loop over contained cell instances.
        for (auto instance : contained_instances) {
          // Check to see if we've found the contained material instance yet. If not, add
          // to the set of materials discovered and add to the map of density multipliers.
          int i_material = contained_cell->material(instance);
          if (i_material == C_NONE) continue;  // skip void cells
          if (unique_materials.count(i_material) == 0) {
            unique_materials.emplace(i_material);
            max_density_mult_[i_material] = cell->density_mult(instance);
          } else {
            // We've found this material already. Need to take the maximum density multiplier
            // for the contained instance.
            max_density_mult_.at(i_material) =
              std::max(max_density_mult_.at(i_material), cell->density_mult(instance));
          }
        }
      }
    }
  }

  // Clear the contained materials vector and insert the elements from the set.
  contained_materials_.clear();
  for (auto i_mat : unique_materials) {
    contained_materials_.push_back(i_mat);
  }
}

void NeutronMajorant::build_nuclide_temp_bounds()
{
  nuclide_temp_bounds_.clear();
  if (!sqrtt_e_config::enabled) return;

  auto record = [&](int i_material, double T) {
    if (i_material == C_NONE || i_material == MATERIAL_VOID || T <= 0.0) return;
    const auto & mat = model::materials[i_material];
    for (int i_nuc : mat->nuclide_) {
      const std::string & name = data::nuclides[i_nuc]->name_;
      auto it = nuclide_temp_bounds_.find(name);
      if (it == nuclide_temp_bounds_.end()) {
        nuclide_temp_bounds_[name] = {T, T};
      } else {
        it->second.first  = std::min(it->second.first, T);
        it->second.second = std::max(it->second.second, T);
      }
    }
  };

  auto safe_temp = [](const Cell & c, int instance) -> double {
    try { return c.temperature(instance); }
    catch (...) { return -1.0; }   // temperature never set -> skipped
  };

  const auto & maj_uni = model::universes[maj_universe_];
  for (int i_cell : maj_uni->cells_) {
    const auto & cell = model::cells[i_cell];
    if (cell->type_ == Fill::MATERIAL) {
      for (int instance = 0; instance < cell->n_instances(); ++instance) {
        record(cell->material(instance), safe_temp(*cell, instance));
      }
    } else {
      const auto contained_cells = cell->get_contained_cells();
      for (const auto & [i_con_cell, instances] : contained_cells) {
        const auto & con_cell = model::cells[i_con_cell];
        for (auto instance : instances) {
          record(con_cell->material(instance), safe_temp(*con_cell, instance));
        }
      }
    }
  }

  const double margin = sqrtt_e_config::temp_margin;
  for (auto & [name, b] : nuclide_temp_bounds_) {
    b.first  = std::max(1.0, b.first - margin);
    b.second = b.second + margin;
  }

  write_message(fmt::format(
    "sqrtT_E per-nuclide temperature bounds built for {} nuclide(s) "
    "(±{:g} K margin).", nuclide_temp_bounds_.size(), margin), 6);
}

void Majorant::compute_majorant()
{
  // Fill with zeros.
  xs_.resize(grid_.energy.size(), 0.0);

  std::vector<double> material_maj_xs;
  material_maj_xs.resize(grid_.energy.size(), 0.0);
  for (int i_material : contained_materials_) {
    // Populate the per-material majorant cross section.
    fill_material_maj_xs(*model::materials[i_material], max_density_mult_.at(i_material),
      grid_.energy, material_maj_xs);

    // Compute the full majorant by taking the max over each material cross section.
    for (int i_energy = 0; i_energy < xs_.size(); ++i_energy) {
      xs_[i_energy] = std::max(xs_[i_energy], material_maj_xs[i_energy]);
    }
    std::fill(material_maj_xs.begin(), material_maj_xs.end(), 0.0);
  }
  // RR/URR boundary fixup: at each resolved->URR handoff, lift the last
  // resolved point and the first URR point to their shared maximum, so the
  // majorant does not step *down* across the boundary. Only the two boundary
  // points are touched; the region between them keeps its own values.
  for (const auto& [e_last_rr, e_first_urr] : flat_intervals_) {
    // Locate the two boundary grid points.
    auto it_lo = std::lower_bound(grid_.energy.begin(), grid_.energy.end(),
                                  e_last_rr);
    auto it_hi = std::lower_bound(grid_.energy.begin(), grid_.energy.end(),
                                  e_first_urr);
    if (it_lo == grid_.energy.end() || it_hi == grid_.energy.end()) continue;

    const int i_lo = static_cast<int>(it_lo - grid_.energy.begin());
    const int i_hi = static_cast<int>(it_hi - grid_.energy.begin());

    const double m = std::max(xs_[i_lo], xs_[i_hi]);
    xs_[i_lo] = m;
    xs_[i_hi] = m;
  }
}

void Majorant::write_ascii(const std::string& filename) const
{
  std::ofstream of(filename);
  for (int i = 0; i < xs_.size(); i++) {
    of << grid_.energy[i] << "," << xs_[i] << "\n";
  }
  of.close();
}

//==============================================================================
// NeutronMajorant implementation
//==============================================================================

// [RECONR CHANGE] The RECONR/WMP resolved-range path applies to a nuclide only
// when sqrtT_E is enabled AND the nuclide has windowed-multipole data AND a
// sqrtT_E (a,b) coefficient table is loaded for it. Only under these conditions
// does calculate_max_smooth_xs() route through evaluate_sqrtt_e_nuclide() with
// no ACE fallback, so this is exactly the per-nuclide condition under which the
// "no ACE in the resolved range" guarantee holds.
namespace {


//! Majorant thinning tolerance. A removed point may sit at most this far
//! below the chord that replaces it — negligible against the (1 + err_max)
//! conservativeness margin already applied in fill_material_maj_xs.
constexpr double THIN_TOL = 1.0e-3;

//! Cap on how many points one chord may replace. Bounds the inner re-check,
//! which would otherwise go quadratic on flattened RR/URR plateaus.
constexpr int THIN_MAX_SPAN = 3000;


bool resolved_reconr_applies(const Nuclide & nuc)
{
  return sqrtt_e_config::enabled && static_cast<bool>(nuc.multipole_) &&
         data::sqrtt_e_tables.count(nuc.name_) > 0;
}
} // namespace

NeutronMajorant::NeutronMajorant(int i_universe)
  : Majorant(i_universe)
{ }

double NeutronMajorant::calculate_neutron_xs(double energy) const
{
  // Clamp to grid bounds — below the minimum, use the first grid value.
  if (energy <= grid_.energy.front()) return xs_.front();
  if (energy >= grid_.energy.back())  return xs_.back();
  const int i_grid = get_i_grid(energy, grid_);

  // ---- DIAGNOSTIC: verify grid index and interpolated value ----
  // Check that get_i_grid returned an index actually bracketing `energy`.
  // If this fires, get_i_grid is handing back an index whose interval does
  // NOT contain the energy, so interpolate_lin_1D extrapolates below.
  if (!(grid_.energy[i_grid] <= energy && energy <= grid_.energy[i_grid + 1])) {
    fatal_error(fmt::format(
      "Majorant grid index out of bracket: energy={:.9e} not in "
      "[{:.9e}, {:.9e}] (i_grid={}, grid_size={})",
      energy, grid_.energy[i_grid], grid_.energy[i_grid + 1],
      i_grid, grid_.energy.size()));
  }
  // ---- end diagnostic ----

  double result;
  if (NeutronMajorant::reconr_active_) {
    result = interpolate_lin_1D(std::sqrt(grid_.energy[i_grid]),
      std::sqrt(grid_.energy[i_grid + 1]), xs_[i_grid], xs_[i_grid + 1],
      std::sqrt(energy));
  } else {
    result = interpolate_lin_1D(grid_.energy[i_grid], grid_.energy[i_grid + 1],
      xs_[i_grid], xs_[i_grid + 1], energy);
  }

  // ---- DIAGNOSTIC: verify the returned majorant is usable ----
  // A non-finite or non-positive majorant produces a negative or
  // astronomically large collision distance -> lost particle.
  if (!std::isfinite(result) || result <= 0.0) {
    fatal_error(fmt::format(
      "Invalid majorant xs={:.9e} at energy={:.9e} "
      "(i_grid={}, xs[i]={:.9e}, xs[i+1]={:.9e})",
      result, energy, i_grid, xs_[i_grid], xs_[i_grid + 1]));
  }
  // ---- end diagnostic ----

  return result;
}

void NeutronMajorant::compute_unionized_grid()
{
  // In the event the majorant needs to be re-generated (e.g. in-memory for
  // multiphysics), we need to reset the unionized grid.
  grid_.energy.clear();

  // [RECONR CHANGE] The RECONR/WMP resolved-range path is active iff sqrtT_E is
  // enabled. When inactive, every branch below reduces to the original
  // ACE-based unionization.
  NeutronMajorant::reconr_active_ = sqrtt_e_config::enabled;

  // Per-nuclide temperature bounds from the geometry, used by
  // calculate_max_smooth_xs() during both reconstruction and material fill.
  // No-op when sqrtT_E is disabled (map stays empty -> global fallback).
  build_nuclide_temp_bounds();

  // [RECONR CHANGE] Track WMP nuclides that fall back to ACE because no sqrtT_E
  // (a,b) table is loaded, so we can warn that the "no ACE in resolved range"
  // guarantee does not hold for them.
  std::set<std::string> wmp_without_table;

  // This function generates a unionized cross section grid between smooth cross
  // sections and URR probability table grids.
  std::set<int> processed_nuclides;
  for (int i_mat : contained_materials_) {
    const auto & mat = model::materials[i_mat];
    for (auto i_nuclide : mat->nuclide_) {
      // Only unionize nuclides we haven't checked yet.
      if (processed_nuclides.count(i_nuclide) > 0) {
        continue;
      }

      const auto & nuclide = data::nuclides[i_nuclide];

      // ======================================================================
      // [RECONR CHANGE] Per-nuclide grid handling, gated on sqrtT_E.
      //
      // sqrtT_E DISABLED (reconr_active_ == false):
      //   Original behavior - insert URR grids, then every ACE smooth-grid
      //   energy point for the nuclide.
      //
      // sqrtT_E ENABLED (reconr_active_ == true):
      //   - URR grids inserted as before (and the URR onset recorded).
      //   - For a nuclide with WMP data AND a loaded (a,b) table, the resolved
      //     region [max(E_min, wmp.E_min_), URR onset] uses a RECONR grid built
      //     from the WMP/sqrtT_E majorant (no ACE), and ACE points are kept
      //     only below the WMP range (thermal, needed for S(a,b)).
      //   - Any other nuclide (non-WMP, or WMP missing its table) falls back to
      //     the original ACE smooth union; the latter case is recorded for a
      //     warning since the guarantee does not hold there.
      // ======================================================================

      // ----------------------------------------------------------------------
      // Unionizing the URR energy grids. (Unchanged method; added urr_onset.)
      double urr_onset = INFTY;
      if (nuclide->urr_present_ && settings::urr_ptables_on) {
        for (const auto & nuc_urr : nuclide->urr_data_) {
          grid_.energy.insert(grid_.energy.end(), nuc_urr.energy_.begin(), nuc_urr.energy_.end());
          if (!nuc_urr.energy_.empty()) {
            urr_onset = std::min(urr_onset, nuc_urr.energy_.front());
          }
        }
      }

      if (NeutronMajorant::reconr_active_ && resolved_reconr_applies(*nuclide)) {
        // --------------------------------------------------------------------
        // RECONR/WMP resolved-range path (guaranteed ACE-free in [E_lo, E_hi]).
        const auto & mp = *nuclide->multipole_;

        // Resolved region bounds: [max(E_min, wmp.E_min_), URR onset].
        const double E_lo = std::max(data::energy_min[i_neutron_], mp.E_min_);
        double E_hi = std::min(mp.E_max_, data::energy_max[i_neutron_]);
        if (urr_onset < E_hi) {
          E_hi = urr_onset; // hand the URR region over to the ptable method
        }

        // Keep the ACE grid points below the WMP range (the thermal region) and above the WMP range,
        // so S(a,b) handling retains its native resolution there.
        for (const auto & nuc_grid : nuclide->grid_) {
          for (double e : nuc_grid.energy) {
            if (e < E_lo || e > E_hi) {
              grid_.energy.push_back(e);
            }
          }
        }

        // Insert the RECONR-reconstructed grid over the resolved region.
        if (E_hi > E_lo) {
          auto reconr_grid = reconstruct_nuclide_smooth_grid(*nuclide, E_lo, E_hi);
          grid_.energy.insert(
          grid_.energy.end(), reconr_grid.begin(), reconr_grid.end());
            
          if (!reconr_grid.empty() && urr_onset < INFTY) {
                    double gap_lo = reconr_grid.back();   // top of reconstructed resolved range
                    double gap_hi = urr_onset;            // first URR point
                    if (gap_hi > gap_lo) {
                      flat_intervals_.emplace_back(gap_lo, gap_hi);
                    }
                  }
       }
      } else {
        // --------------------------------------------------------------------
        // Original ACE smooth union (sqrtT_E disabled, non-WMP nuclide, or WMP
        // nuclide missing its (a,b) table). Record the last case for a warning.
        if (NeutronMajorant::reconr_active_ && nuclide->multipole_) {
          wmp_without_table.insert(nuclide->name_);
        }
        for (const auto & nuc_grid : nuclide->grid_) {
          grid_.energy.insert(grid_.energy.end(), nuc_grid.energy.begin(), nuc_grid.energy.end());
        }
      }

      processed_nuclides.insert(i_nuclide);
    }
  }

  // [RECONR CHANGE] If sqrtT_E is enabled but some WMP nuclides had no loaded
  // (a,b) table, they used ACE in the resolved range. Warn so the user knows
  // the "no ACE in the resolved range" guarantee is incomplete for these.
  if (NeutronMajorant::reconr_active_ && !wmp_without_table.empty()) {
    std::string names;
    for (const auto & n : wmp_without_table) {
      if (!names.empty()) names += ", ";
      names += n;
    }
    warning(fmt::format(
      "sqrtT_E majorant: {} WMP nuclide(s) have no sqrtT_E (a,b) table loaded "
      "and fell back to ACE in the resolved range: {}. Generate their tables "
      "to make the resolved range fully ACE-free.",
      wmp_without_table.size(), names));
  }

  // Sort and remove exact duplicates from the assembled grid.
  std::sort(grid_.energy.begin(), grid_.energy.end());
  auto unique_end = std::unique(grid_.energy.begin(), grid_.energy.end());
  grid_.energy.resize(std::distance(grid_.energy.begin(), unique_end));

  // --------------------------------------------------------------------------
  // [EDGE FIX] Clamp the grid to [E_min, E_max] without creating a degenerate
  // (zero-width) interval at either end.
  //
  // The previous erase/insert logic could leave two identical points at the
  // low edge (e.g. [1e-5, 1e-5, ...]) when the grid already contained a point
  // exactly equal to E_min. A zero-width first interval makes
  // interpolate_lin_1D divide by zero -> NaN/Inf majorant -> lost particle.
  //
  // std::lower_bound / std::upper_bound handle the "boundary already present"
  // case cleanly, and the explicit front()/back() checks guarantee the exact
  // bound is present exactly once.
  // --------------------------------------------------------------------------
  const double E_min = data::energy_min[i_neutron_];
  const double E_max = data::energy_max[i_neutron_];

  // Drop everything strictly below E_min, then ensure E_min is present once.
  {
    auto lo = std::lower_bound(grid_.energy.begin(), grid_.energy.end(), E_min);
    grid_.energy.erase(grid_.energy.begin(), lo);
    if (grid_.energy.empty() || grid_.energy.front() != E_min) {
      grid_.energy.insert(grid_.energy.begin(), E_min);
    }
  }

  // Drop everything strictly above E_max, then ensure E_max is present once.
  {
    auto hi = std::upper_bound(grid_.energy.begin(), grid_.energy.end(), E_max);
    grid_.energy.erase(hi, grid_.energy.end());
    if (grid_.energy.empty() || grid_.energy.back() != E_max) {
      grid_.energy.push_back(E_max);
    }
  }

  // [EDGE FIX] Defensive: after clamping, guarantee no zero-width intervals
  // survive anywhere (protects the interpolation from any duplicate that a
  // reconstructed sub-grid might have introduced, not just at the edges).
  {
    auto dup_end = std::unique(grid_.energy.begin(), grid_.energy.end());
    grid_.energy.resize(std::distance(grid_.energy.begin(), dup_end));
  }

  // Initialize the grid for fast lookups.
  grid_.init();
}

void NeutronMajorant::thin_grid(double tol, int max_span)
{
  const int N = static_cast<int>(grid_.energy.size());
  if (N < 3 || tol <= 0.0) return;

  // Originals — the widening chord is always tested against these, never
  // against the thinned polyline, so error cannot compound along a run.
  const std::vector<double> E = grid_.energy;
  const std::vector<double> S = xs_;

  // Interpolation variable. MUST match calculate_neutron_xs().
  std::vector<double> u(N);
  if (NeutronMajorant::reconr_active_) {
    for (int i = 0; i < N; ++i) u[i] = std::sqrt(E[i]);
  } else {
    u = E;
  }

  // Greedy thinning with a SYMMETRIC tolerance: a point is removable when the
  // chord of its surviving neighbours is within tol of it on either side.
  // Deficits up to tol are permitted here and reabsorbed by the global lift
  // applied afterwards. The symmetric test is what rejects a chord diving
  // under a resonance peak — do not weaken it to one-sided.
  std::vector<int> keep;
  keep.reserve(N);
  keep.push_back(0);

  int a = 0, c = 2;
  while (c < N) {
    bool ok = (c - a) <= max_span;
    const double du = u[c] - u[a];
    if (ok && du > 0.0) {
      for (int k = a + 1; k < c; ++k) {
        const double f = (u[k] - u[a]) / du;
        const double chord = S[a] + f * (S[c] - S[a]);
        if (S[k] > 0.0 && std::abs(chord - S[k]) > tol * S[k]) {
          ok = false; break;
        }
      }
    } else {
      ok = false;
    }

    if (ok) {
      ++c;
    } else {
      keep.push_back(c - 1);
      a = c - 1;
      c = a + 2;
    }
  }
  keep.push_back(N - 1);

  // Compact both arrays onto the kept indices.
  const int M = static_cast<int>(keep.size());
  std::vector<double> E_thin, S_thin, u_thin;
  E_thin.reserve(M); S_thin.reserve(M); u_thin.reserve(M);
  for (int i : keep) {
    E_thin.push_back(E[i]);
    S_thin.push_back(S[i]);
    u_thin.push_back(u[i]);
  }

  // Lift the whole thinned grid to reabsorb the symmetric-thinning deficit,
  // restoring a strict majorant everywhere. 1/(1-tol) strictly covers a tol
  // deficit; (1+tol) covers it only to O(tol^2).
  const double lift = 1.0 / (1.0 - tol);
  for (auto& v : S_thin) v *= lift;

  // Verification on the FINAL grid: interpolate the lifted, compacted polyline
  // back onto every original energy and confirm it never dips below the
  // original majorant. Interpolates in the compacted arrays with compacted
  // indices, in the same space as calculate_neutron_xs().
  {
    int n_viol = 0;
    double worst = 1.0;
    int seg = 0;                      // current thinned segment [seg, seg+1]
    for (int i = 0; i < N; ++i) {
      // Advance to the segment of the thinned grid containing u[i].
      while (seg + 1 < M && u_thin[seg + 1] < u[i]) ++seg;
      const double du_v = u_thin[seg + 1] - u_thin[seg];
      double recon;
      if (du_v <= 0.0) {
        recon = std::max(S_thin[seg], S_thin[seg + 1]);
      } else {
        const double f = (u[i] - u_thin[seg]) / du_v;
        recon = S_thin[seg] + f * (S_thin[seg + 1] - S_thin[seg]);
      }
      if (S[i] > 0.0 && recon < S[i]) {
        const double ratio = recon / S[i];
        if (ratio < worst) {
          worst = ratio;
          if (n_viol < 5) {
            write_message(fmt::format(
              "  thin viol: E={:.6e} recon={:.6e} true={:.6e} ratio={:.4f} "
              "reconr_active={}",
              E[i], recon, S[i], ratio,
              NeutronMajorant::reconr_active_), 5);
          }
        }
        ++n_viol;
      }
    }
    if (n_viol > 0) {
      fatal_error(fmt::format(
        "Majorant thinning broke the bound at {} of {} original energies "
        "after the 1/(1-tol) lift (worst ratio {:.6f}, tol={:g}). Check that "
        "thin_grid and calculate_neutron_xs use the same interpolation space "
        "(reconr_active_={}).",
        n_viol, N, worst, tol, NeutronMajorant::reconr_active_));
    }
  }

  // Commit.
  grid_.energy = std::move(E_thin);
  xs_ = std::move(S_thin);

  // get_i_grid() reads grid_.grid_index — stale after compaction.
  grid_.init();

  write_message(fmt::format(
    "Majorant thinning: {} -> {} points ({:.1f}% removed, tol={:g}, "
    "space={}).", N, M,
    100.0 * static_cast<double>(N - M) / N, tol,
    NeutronMajorant::reconr_active_ ? "sqrt(E)" : "E"), 6);
}

void NeutronMajorant::fill_material_maj_xs(const Material & mat, double max_density_mult,
  const std::vector<double> & to_grid, std::vector<double> & mat_maj)
{
  for (int i_energy = 0; i_energy < to_grid.size(); ++i_energy) {
    mat_maj[i_energy] = 0.0;
    const double union_energy = to_grid[i_energy];

    int mat_sab_table_idx = 0;
    bool check_sab = (mat.thermal_tables_.size() > 0);

    for (int i = 0; i < mat.nuclide_.size(); ++i) {
      const auto & nuclide = data::nuclides[mat.nuclide_[i]];
      // ======================================================================
      // CHECK FOR S(A,B) TABLE
      int i_sab = C_NONE;
      double sab_frac = 0.0;

      // Check if this nuclide matches one of the S(a,b) tables specified.
      // This relies on thermal_tables_ being sorted by .index_nuclide
      if (check_sab) {
        const auto& sab {mat.thermal_tables_[mat_sab_table_idx]};
        if (i == sab.index_nuclide) {
          // Get index in sab_tables
          i_sab = sab.index_table;
          sab_frac = sab.fraction;

          // If particle energy is greater than the highest energy for the
          // S(a,b) table, then don't use the S(a,b) table
          if ((union_energy - 1e-6) > data::thermal_scatt[i_sab]->energy_max_) {
            i_sab = C_NONE;
          }

          // Increment position in thermal_tables_
          ++mat_sab_table_idx;

          // Don't check for S(a,b) tables if there are no more left
          if (mat_sab_table_idx == mat.thermal_tables_.size()) {
            check_sab = false;
          }
        }
      }

      // ======================================================================
      // Compute the maximum smooth total cross section. This is either the
      // free gas cross section at energies larger than the Bragg edge, or
      // the bound cross section in the thermal scattering region.
      double micro_smooth_tot_xs = 0.0;
      if (i_sab >= 0) {
        // Thermal scattering cross sections using S(a,b) tables. (Unchanged.)
        micro_smooth_tot_xs = calculate_max_sab_tot_xs(union_energy, i_sab, sab_frac, *nuclide);
      } else {
        // [RECONR CHANGE] Free gas smooth cross section. calculate_max_smooth_xs
        // routes through evaluate_sqrtt_e_nuclide() (WMP, no ACE) when sqrtT_E is
        // enabled and applicable for this nuclide/energy, and through the ACE
        // discrete-temperature max otherwise. When the RECONR/WMP path is active
        // we inflate by the conservativeness margin (safety_factor_ ==
        // 1 + reconr_err_max_) so the piecewise-linear sqrt(E) transport lookup
        // bounds the true cross section between reconstructed grid points. When
        // inactive, behavior is the original (no inflation). The S(a,b) branch
        // above is intentionally left untouched in both cases.
        micro_smooth_tot_xs = calculate_max_smooth_xs(union_energy, *nuclide);
        if (NeutronMajorant::reconr_active_) {
          micro_smooth_tot_xs *= safety_factor_;
        }
      }

      // ======================================================================
      // Compute the URR cross section. This shouldn't intersect with the
      // S(a,b) cross section.
      double micro_urr_xs = calculate_max_urr_xs(union_energy, *nuclide, micro_smooth_tot_xs);

      // ======================================================================
      // Accumulate the macroscopic cross section.
      mat_maj[i_energy] += std::max(micro_smooth_tot_xs, micro_urr_xs) * mat.atom_density(i, max_density_mult);
    }
  }
}

double NeutronMajorant::calculate_max_smooth_xs(double energy, const Nuclide & nuc) const
{
  // ------------------------------------------------------------------
  // sqrtT_E fast path: continuous-temperature majorant from WMP data.
  // Returns true and fills xs_sqrtt_e when applicable; otherwise we
  // fall through to the legacy discrete-T scan below.
  //
  // Fall-through cases (handled inside evaluate_sqrtt_e_nuclide):
  //   - sqrtt_e_config::enabled is false (default)
  //   - nuclide has no WMP data
  //   - energy is outside [wmp.E_min_, wmp.E_max_]
  //   - no coefficient table loaded for this nuclide
  //
  // S(α,β) energies never reach this function — they are dispatched
  // to calculate_max_sab_tot_xs() by fill_material_maj_xs().
  // ------------------------------------------------------------------
  {
    // Per-nuclide temperature bounds from the geometry (±margin), falling
    // back to the global config range when this nuclide has no entry
    // (sqrtT_E disabled, or nuclide absent from the majorant's universe).
    double T_lo = sqrtt_e_config::T_min;
    double T_hi = sqrtt_e_config::T_max;
    auto it_tb = nuclide_temp_bounds_.find(nuc.name_);
    if (it_tb != nuclide_temp_bounds_.end()) {
      T_lo = it_tb->second.first;
      T_hi = it_tb->second.second;
    }

    double xs_sqrtt_e;
    if (evaluate_sqrtt_e_nuclide(
          nuc, energy,
          T_lo, T_hi,
          sqrtt_e_config::safety_factor_sqrtte,
          xs_sqrtt_e)) {
      return xs_sqrtt_e;
    }
  }

  // ------------------------------------------------------------------
  // Legacy method (unchanged): discrete max over the nuclide's already
  // loaded temperature grid.
  // ------------------------------------------------------------------
  double max_smooth_tot_xs = 0.0;
  for (int i_temp = 0; i_temp < nuc.kTs_.size(); ++i_temp) {
    const auto & nuc_grid = nuc.grid_[i_temp];
    int i_grid = get_i_grid(energy, nuc_grid);
    auto total = nuc.xs_[i_temp].slice(openmc::tensor::all, 0);
    double xs = interpolate_lin_1D(nuc_grid.energy[i_grid], nuc_grid.energy[i_grid + 1], total[i_grid], total[i_grid + 1], energy);
    max_smooth_tot_xs = std::max(max_smooth_tot_xs, xs);
  }
  return max_smooth_tot_xs;
}

double NeutronMajorant::calculate_max_urr_xs(double energy, const Nuclide & nuc, double smooth_xs) const
{
  if (!nuc.urr_present_) {
    return 0.0;
  }

  double max_urr_xs = 0.0;
  for (const auto & urr : nuc.urr_data_) {
    if (!(urr.energy_in_bounds(energy - 1e-6) || urr.energy_in_bounds(energy + 1e-6))) {
      continue;
    }

    int i_energy = lower_bound_index(&urr.energy_.front(), &urr.energy_.back(), energy);

    // Find the maximum URR cross sections for the two bounding energy points.
    double max_urr_xs_E0 = 0.0;
    double max_urr_xs_E1 = 0.0;
    for (int i_cdf = 0; i_cdf < urr.n_cdf(); ++i_cdf) {
      max_urr_xs_E0 = std::max(max_urr_xs_E0, urr.xs_values_(i_energy, i_cdf).total);
      max_urr_xs_E1 = std::max(max_urr_xs_E1, urr.xs_values_(i_energy + 1, i_cdf).total);
    }

    // Interpolate the bounding energy points.
    double interp_urr_xs = 0.0;
    if (urr.interp_ == Interpolation::lin_lin) {
      interp_urr_xs =
        interpolate_lin_1D(urr.energy_[i_energy], urr.energy_[i_energy + 1], max_urr_xs_E0, max_urr_xs_E1, energy);
    } else if (urr.interp_ == Interpolation::log_log) {
      interp_urr_xs =
        interpolate_log_1D(urr.energy_[i_energy], urr.energy_[i_energy + 1], max_urr_xs_E0, max_urr_xs_E1, energy);
    }

    // Multiply by the smooth cross section (after interpolation) if required.
    if (urr.multiply_smooth_) {
      interp_urr_xs *= smooth_xs;
    }

    max_urr_xs = std::max(max_urr_xs, interp_urr_xs);
  }

  return max_urr_xs;
}

double NeutronMajorant::calculate_max_sab_tot_xs(double energy, int i_sab, double sab_frac, const Nuclide & nuc) const
{
  const auto & thermal = data::thermal_scatt[i_sab];

  // Loop over the nuclide's temperature grid to ensure we're consistent.
  double max_sab_total = 0.0;
  for (int i_nuc_temp = 0; i_nuc_temp < nuc.kTs_.size(); ++i_nuc_temp) {
    double nuc_kT = nuc.kTs_[i_nuc_temp] * nuc.kTs_[i_nuc_temp];

    // Compute the elastic and inelastic scattering cross sections. The S(a,b)
    // cross sections are interpolated to match the nuclide temperature point.
    double thermal_elastic;
    double thermal_inelastic;
    const auto & tkTs = thermal->kTs_;
    if (tkTs.size() > 1) {
      if (nuc_kT < tkTs.front()) {
        thermal->data_.front().calculate_xs(energy, &thermal_elastic, &thermal_inelastic);
      } else if (nuc_kT > tkTs.back()) {
        thermal->data_.back().calculate_xs(energy, &thermal_elastic, &thermal_inelastic);
      } else {
        // Find temperatures that bound the actual temperature
        int i_sab_temp = 0;
        while (tkTs[i_sab_temp + 1] < nuc_kT && i_sab_temp + 1 < tkTs.size() - 1) {
          ++i_sab_temp;
        }
        // Interpolate the scattering cross sections to the nuclide temperature grid point.
        double T0_elastic, T1_elastic, T0_inelastic, T1_inelastic;
        thermal->data_[i_sab_temp].calculate_xs(energy, &T0_elastic, &T0_inelastic);
        thermal->data_[i_sab_temp + 1].calculate_xs(energy, &T1_elastic, &T1_inelastic);
        thermal_elastic = interpolate_lin_1D(tkTs[i_sab_temp], tkTs[i_sab_temp + 1], T0_elastic, T1_elastic, nuc_kT);
        thermal_inelastic = interpolate_lin_1D(tkTs[i_sab_temp], tkTs[i_sab_temp + 1], T0_inelastic, T1_inelastic, nuc_kT);
      }
    } else {
      thermal->data_[0].calculate_xs(energy, &thermal_elastic, &thermal_inelastic);
    }

    // Compute the free gas total and elastic cross sections interpolated on the majorant grid.
    const auto & nuc_grid = nuc.grid_[i_nuc_temp];
    int i_grid = get_i_grid(energy, nuc_grid);
    const auto & free_tot = nuc.xs_[i_nuc_temp].slice(openmc::tensor::all, 0);
    const auto & free_ela = nuc.reactions_[0]->xs_[i_nuc_temp].value;
    double tot_xs = interpolate_lin_1D(nuc_grid.energy[i_grid], nuc_grid.energy[i_grid + 1], free_tot[i_grid], free_tot[i_grid + 1], energy);
    double ela_xs = interpolate_lin_1D(nuc_grid.energy[i_grid], nuc_grid.energy[i_grid + 1], free_ela[i_grid], free_ela[i_grid + 1], energy);

    double thermal_xs = sab_frac * (thermal_elastic + thermal_inelastic);
    double sab_corrected_total = tot_xs + thermal_xs - sab_frac * ela_xs;
    max_sab_total = std::max(sab_corrected_total, max_sab_total);
  }

  return max_sab_total;
}

int NeutronMajorant::get_i_grid(double energy, const Nuclide::EnergyGrid & grid) const
{
  // Find energy index on energy grid
  int i_log_union = std::log(energy / data::energy_min[i_neutron_]) / simulation::log_spacing;
  
  i_log_union = std::max(0, std::min(i_log_union, 
                       static_cast<int>(grid.grid_index.size()) - 2));

  int i_grid;
  if (energy < grid.energy.front()) {
    i_grid = 0;
  } else if (energy >= grid.energy.back()) {
    i_grid = grid.energy.size() - 2;
  } else {
    // Determine bounding indices based on which equal log-spaced
    // interval the energy is in
    int i_low = grid.grid_index[i_log_union];
    int i_high = grid.grid_index[i_log_union + 1] + 1;

    // Perform binary search over reduced range
    i_grid = i_low + lower_bound_index(
                        &grid.energy[i_low], &grid.energy[i_high], energy);
  }

  // check for rare case where two energy points are the same
  if (grid.energy[i_grid] == grid.energy[i_grid + 1])
    ++i_grid;

  return i_grid;
}

//==============================================================================
// PhotonMajorant implementation
//==============================================================================

PhotonMajorant::PhotonMajorant(int i_universe)
  : Majorant(i_universe)
{ }

void PhotonMajorant::compute_unionized_grid()
{
  // In the event the majorant needs to be re-generated (e.g. in-memory for
  // multiphysics), we need to reset the unionized grid.
  grid_.energy.clear();

  // This function generates a unionized cross section grid for all elements.
  std::set<int> processed_elements;
  for (int i_mat : contained_materials_) {
    const auto & mat = model::materials[i_mat];
    for (int i = 0; i < mat->nuclide_.size(); ++i) {
      // Only unionize elements we haven't checked yet.
      if (processed_elements.count(mat->element_[i]) > 0) {
        continue;
      }

      const auto & element  = data::elements[mat->element_[i]];
      grid_.energy.insert(grid_.energy.end(), element->energy_.begin(), element->energy_.end());

      processed_elements.insert(mat->element_[i]);
    }
  }
  std::sort(grid_.energy.begin(), grid_.energy.end());
  auto unique_end = std::unique(grid_.energy.begin(), grid_.energy.end());
  grid_.energy.resize(std::distance(grid_.energy.begin(), unique_end));

  // remove all values below the minimum photon energy
  auto min_it = grid_.energy.begin();
  while (*min_it < std::log(data::energy_min[i_photon_])) { min_it++; }
  grid_.energy.erase(grid_.energy.begin(), min_it + 1);
  // insert the minimum photon energy at the beginning
  grid_.energy.insert(grid_.energy.begin(), std::log(data::energy_min[i_photon_]));

  // remove all values above the maximum photon energy
  auto max_it = --grid_.energy.end();
  while (*max_it > std::log(data::energy_max[i_photon_])) { max_it--; }
  grid_.energy.erase(max_it - 1, grid_.energy.end());
  // insert the maximum photon energy at the end
  grid_.energy.insert(grid_.energy.end(), std::log(data::energy_max[i_photon_]));
}

double PhotonMajorant::calculate_photon_xs(double energy) const
{
  double log_energy = std::log(energy);
  int i_grid = get_i_grid(log_energy, grid_.energy);

  // calculate interpolation factor
  double f =
    (log_energy - grid_.energy[i_grid]) / (grid_.energy[i_grid + 1] - grid_.energy[i_grid]);

  // interpolate the total cross section
  return std::exp(xs_[i_grid] + f * (xs_[i_grid + 1] - xs_[i_grid]));
}

void PhotonMajorant::fill_material_maj_xs(const Material & mat, double max_density_mult,
  const std::vector<double> & to_grid, std::vector<double> & mat_maj)
{
  for (int i_energy = 0; i_energy < to_grid.size(); ++i_energy) {
    mat_maj[i_energy] = 0.0;
    const double union_log_energy = to_grid[i_energy];

    for (int i = 0; i < mat.nuclide_.size(); ++i) {
      const int i_element = mat.element_[i];

      mat_maj[i_energy] += calculate_elem_tot_xs(union_log_energy, *data::elements[i_element]) * mat.atom_density(i, max_density_mult);
    }
    mat_maj[i_energy] = std::log(mat_maj[i_energy]);
  }
}

double PhotonMajorant::calculate_elem_tot_xs(double log_energy, const PhotonInteraction & elem) const
{
  int i_grid = get_i_grid(log_energy, elem.energy_);

  // calculate interpolation factor
  double f =
    (log_energy - elem.energy_(i_grid)) / (elem.energy_(i_grid + 1) - elem.energy_(i_grid));

  // Calculate microscopic coherent cross section
  double coherent = std::exp(
    elem.coherent_(i_grid) + f * (elem.coherent_(i_grid + 1) - elem.coherent_(i_grid)));

  // Calculate microscopic incoherent cross section
  double incoherent = std::exp(
    elem.incoherent_(i_grid) + f * (elem.incoherent_(i_grid + 1) - elem.incoherent_(i_grid)));

  // Calculate microscopic photoelectric cross section
  double photoelectric = 0.0;
  tensor::View<const double> xs_lower = elem.cross_sections_.slice(i_grid);
  tensor::View<const double> xs_upper = elem.cross_sections_.slice(i_grid + 1);

  for (int i = 0; i < xs_upper.size(); ++i)
    if (xs_lower(i) != 0)
      photoelectric +=
        std::exp(xs_lower(i) + f * (xs_upper(i) - xs_lower(i)));

  // Calculate microscopic pair production cross section
  double pair_production = std::exp(
    elem.pair_production_total_(i_grid) +
    f * (elem.pair_production_total_(i_grid + 1) - elem.pair_production_total_(i_grid)));

  // Calculate microscopic total cross section
  double total =
    coherent + incoherent + photoelectric + pair_production;
  return total;
}

int PhotonMajorant::get_i_grid(double log_energy, const std::vector<double> & energy_grid) const
{
  int n_grid = energy_grid.size();
  int i_grid;
  if (log_energy <= energy_grid[0]) {
    i_grid = 0;
  } else if (log_energy > energy_grid[n_grid - 1]) {
    i_grid = n_grid - 2;
  } else {
    // We use upper_bound_index here because sometimes photons are created with
    // energies that exactly match a grid point
    i_grid = upper_bound_index(energy_grid.cbegin(), energy_grid.cend(), log_energy);
  }

  // check for case where two energy points are the same
  if (energy_grid[i_grid] == energy_grid[i_grid + 1])
    ++i_grid;

  return i_grid;
}

int PhotonMajorant::get_i_grid(double log_energy, const tensor::Tensor<double> & energy_grid) const
{
  int n_grid = energy_grid.size();
  int i_grid;
  if (log_energy <= energy_grid[0]) {
    i_grid = 0;
  } else if (log_energy > energy_grid(n_grid - 1)) {
    i_grid = n_grid - 2;
  } else {
    // We use upper_bound_index here because sometimes photons are created with
    // energies that exactly match a grid point
    i_grid = upper_bound_index(energy_grid.cbegin(), energy_grid.cend(), log_energy);
  }

  // check for case where two energy points are the same
  if (energy_grid(i_grid) == energy_grid(i_grid + 1))
    ++i_grid;

  return i_grid;
}

//! Create/load a majorant cross section for photons or neutrons. Errors if they
//  exist already.
void create_majorants()

{
  // Load sqrtT_E coefficient tables only if the feature is enabled.
  // Flip openmc::sqrtt_e_config::enabled = true before calling this
  // to activate the sqrtT_E path.
  if (sqrtt_e_config::enabled) {
    load_sqrtt_e_tables(sqrtt_e_config::library_path);
  }

  write_message("Creating a neutron majorant cross section");
  data::n_majorant = std::make_unique<NeutronMajorant>(model::root_universe);
  data::n_majorant->compute_unionized_grid();
  data::n_majorant->compute_majorant();
  data::n_majorant->thin_grid(THIN_TOL, THIN_MAX_SPAN);
  data::n_majorant->write_ascii("neutron_majorant.txt");

  if (settings::photon_transport) {
    write_message("Creating a photon majorant cross section");
    data::p_majorant = std::make_unique<PhotonMajorant>(model::root_universe);
    data::p_majorant->compute_unionized_grid();
    data::p_majorant->compute_majorant();
    data::p_majorant->write_ascii("photon_majorant.txt");
  }

  if (sqrtt_e_config::enabled) {
    write_message(fmt::format(
  "sqrtT_E stats: success={}  pole_evals={}  "
  "fallback[disabled={} no_wmp={} out_of_range={} no_table={}]",
  stats::n_sqrtt_e_success.load(),
  stats::n_pole_evaluations.load(),
  stats::n_fb_disabled.load(),
  stats::n_fb_no_wmp.load(),
  stats::n_fb_out_of_range.load(),
  stats::n_fb_no_table.load()), 5);


  }

 }

//! Reset the photon and neutron majorant cross sections.
void reset_majorants()
{
  openmc::data::n_majorant.reset(nullptr);
  openmc::data::p_majorant.reset(nullptr);
}
} // namespace openmc