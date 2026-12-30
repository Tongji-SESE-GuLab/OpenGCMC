#ifndef POREMC_HOST_GRID_H
#define POREMC_HOST_GRID_H

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "short_range_cuda.h"

namespace poremc {

// A deterministic reference potential for delayed-acceptance CBMC. The
// exact target Hamiltonian is evaluated separately by the sampler.
// Row lattice vectors, Cartesian positions in Angstrom, energies U/k_B in K.
struct HostGridConfig {
  std::array<double,9> cell{};
  std::array<int,3> mesh{{32,32,32}};
  double steep_limit=1e6;
  // Positive: finite capped reference, with trilinear interpolation in
  // steep cells. Zero: uncapped grid, falling back to exact host evaluation.
  // This is NEVER an upper bound on the target physical energy.
  double surrogate_cap=1e5;
  // Steep cells: 0=linear energy; 1=linear Boltzmann weight. The latter
  // prevents a high capped corner from spreading a repulsive barrier across
  // a coarse cell. Temperature affects interpolation, never cached fields.
  int steep_interpolation=0;
  double temperature=300.;
  int threads=1;
  std::string cache_path, cache_key;
  std::string lj_prefix, electrostatic_path;
  // A positive tolerance selects the periodic octree reference. The mesh
  // denotes the coarse root counts, with dyadic subdivisions per level.
  double adaptive_tolerance_K=0.;
  int adaptive_max_depth=0;
  double adaptive_repulsion_kBT=10.;
  bool adaptive_hybrid=false;
  bool adaptive_symmetry=true;
};

struct HostGridStats {
  std::uint64_t builds=0, cache_loads=0, cache_writes=0;
  std::uint64_t lookups=0, cubic_lookups=0, linear_lookups=0, boltzmann_lookups=0, exact_fallbacks=0;
  std::uint64_t mesh_points=0, lj_fields=0, site_types=0, bytes=0, steep_cells=0;
  std::uint64_t raw_field_builds=0, raw_field_loads=0;
  std::uint64_t real_space_full_nodes=0, real_space_evaluated_nodes=0;
  // Probes count unique extra coordinates beyond the coarse lattice.
  // Terminal cells are leaves at the depth limit, where no probes are taken.
  std::uint64_t adaptive_leaves=0, adaptive_refined_cells=0, adaptive_depth_reached=0;
  std::uint64_t adaptive_probes=0, adaptive_terminal_cells=0;
  std::uint64_t hybrid_base_lookups=0, hybrid_fine_lookups=0, hybrid_symmetry_reuses=0;
  double real_space_query_seconds=0, real_space_field_seconds=0;
};

struct HostGridDifferential {
  double energy;
  std::array<double,3> gradient;
  double laplacian;
  bool interior;
};

// Fractional positions and actual pair parameters of the bound immutable host.
struct HostGridSites {
  std::size_t count;
  double cutoff;
  const double *x,*y,*z,*sigma,*sqrt_epsilon,*charge;
};
HostGridSites host_grid_sites(void* environment);
struct HostGridOrbits;
using HostGridOrbitPlan=std::shared_ptr<const HostGridOrbits>;
using HostGridOrbitBuilder=std::function<HostGridOrbitPlan()>;
HostGridOrbitPlan host_grid_orbits(const std::array<double,9>& cell,
                                   const std::array<int,3>& mesh, HostGridSites sites);
using HostReciprocalGridBuilder=std::function<std::vector<double>()>;
using HostReciprocalEnergy=std::function<double(std::size_t,const double*,const double*)>;

class HostGrid {
 public:
  // host_environment is borrowed. Builder returns the host-only reciprocal
  // potential for a UNIT charge at grid nodes, C-order (ix*My+iy)*Mz+iz.
  // Adaptive construction requests the full finest lattice for this
  // temporary FFT field, and copies values only at its sampled coordinates.
  // reciprocal_exact also returns host-guest cross energy only, with no
  // guest self interaction or net-charge background.
  HostGrid(const HostGridConfig&,void* host_environment,std::size_t atoms,
           const double* sigma,const double* epsilon,const double* charge,
           HostReciprocalGridBuilder reciprocal_grid_builder={},
           HostReciprocalEnergy reciprocal_exact={},HostGridOrbitBuilder orbits={});
  ~HostGrid();
  HostGrid(const HostGrid&)=delete;
  HostGrid& operator=(const HostGrid&)=delete;

  // Every trial contains atoms contiguous molecular sites from first_site.
  // Typical calls: a full molecule with first_site=0, or one CBMC site i.
  void batch_energy(std::size_t batches,std::size_t atoms,const double* xyz,
                    std::size_t first_site,double* output) const;
  double site_energy(std::size_t site,const double* xyz) const;
  // The gradient and Laplacian refer to the reference energy in Cartesian
  // coordinates (K/Angstrom and K/Angstrom squared). At cell boundaries,
  // interior is false and the selected cell's one-sided derivatives may
  // be returned. An uncapped exact fallback has unavailable derivatives.
  HostGridDifferential site_differential(std::size_t site,const double* xyz) const;
  bool cuda_view(PoreMCCudaHostGrid&,std::vector<PoreMCCudaGridField>&) const;
  HostGridStats stats() const;
  const HostGridConfig& config() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> p_;
};
}
#endif
