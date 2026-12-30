#ifndef POREMC_HOST_GRID_MASK_H
#define POREMC_HOST_GRID_MASK_H

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

namespace poremc {
namespace grid_detail {
struct EnergyRange {
  double low, high;
};

inline EnergyRange enclosing(EnergyRange a, EnergyRange b) {
  return {std::min(a.low, b.low), std::max(a.high, b.high)};
}

// The cubic interpolation stencil is the Cartesian product of three
// four-node intervals. Its minimum and maximum can be reduced one axis at
// a time, sharing intermediate values between adjacent cells.
template<class NodeEnergy>
void periodic_stencil_mask(const std::array<int,3>& mesh, double limit,
                           int threads, NodeEnergy energy,
                           std::vector<std::uint8_t>& mask) {
  const int nx = mesh[0], ny = mesh[1], nz = mesh[2];
  const std::size_t area = std::size_t(ny) * nz;
  mask.resize(std::size_t(nx) * area);
  const int block_size = (nx - 1) / std::max(1, threads) + 1;
  const int blocks = (nx - 1) / block_size + 1;
  const double infinity = std::numeric_limits<double>::infinity();
  #pragma omp parallel for schedule(static) num_threads(threads) if(blocks > 1)
  for (int block = 0; block < blocks; ++block) {
    const int first = block * block_size, end = std::min(nx, first + block_size);
    std::vector<EnergyRange> row(std::size_t(nz) + 3), z_ranges(area), planes(4 * area);
    for (int step = 0; step < end - first + 3; ++step) {
      const int x = (first + step + nx - 1) % nx;
      for (int y = 0; y < ny; ++y) {
        const std::size_t base = (std::size_t(x) * ny + y) * nz;
        for (int z = 0; z < nz; ++z) {
          const double u = energy(base + z);
          row[z+1] = std::isfinite(u) ? EnergyRange{u,u} : EnergyRange{-infinity,infinity};
        }
        row[0] = row[nz]; row[nz+1] = row[1]; row[nz+2] = row[2];
        for (int z = 0; z < nz; ++z)
          z_ranges[std::size_t(y)*nz + z] =
              enclosing(enclosing(row[z],row[z+1]),enclosing(row[z+2],row[z+3]));
      }
      auto* plane = planes.data() + (step % 4) * area;
      for (int y = 0; y < ny; ++y) {
        const auto* a = z_ranges.data() + std::size_t((y+ny-1)%ny)*nz;
        const auto* b = z_ranges.data() + std::size_t(y)*nz;
        const auto* c = z_ranges.data() + std::size_t((y+1)%ny)*nz;
        const auto* d = z_ranges.data() + std::size_t((y+2)%ny)*nz;
        for (int z = 0; z < nz; ++z)
          plane[std::size_t(y)*nz+z] = enclosing(enclosing(a[z],b[z]), enclosing(c[z],d[z]));
      }
      if (step < 3) continue;
      auto* destination = mask.data() + std::size_t(first + step - 3)*area;
      for (std::size_t i = 0; i < area; ++i) {
        const auto r = enclosing(enclosing(planes[i],planes[i+area]),
                                 enclosing(planes[i+2*area],planes[i+3*area]));
        destination[i] = r.low < -limit || r.high > limit || r.high-r.low > limit;
      }
    }
  }
}
}
}
#endif
