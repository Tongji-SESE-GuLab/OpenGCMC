#ifndef POREMC_HYBRID_HOST_GRID_H
#define POREMC_HYBRID_HOST_GRID_H

#include "host_grid.h"
#include "host_grid_differential.h"
#include "host_grid_interp.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace poremc::grid_detail {

class HybridField {
  using Index = std::uint32_t;
  using Coordinate = std::array<int,3>;
  using Point = std::array<double,3>;
  static constexpr Index base_cell = std::numeric_limits<Index>::max();
  static constexpr Index leaf_cell = Index(1) << 31;
  static constexpr Index steep_cell = Index(1) << 30;

  // A compact directory addresses 4x4x4 pages. Neighbouring 4^3 cubic
  // stencils refer to the same lattice nodes instead of storing copies.
  class Nodes {
   public:
    explicit Nodes(const Coordinate& size)
        : blocks_y_((size[1]+3)/4), blocks_z_((size[2]+3)/4),
          pages_(std::size_t((size[0]+3)/4)*blocks_y_*blocks_z_, base_cell) {}

    std::size_t insert_offset(const Coordinate& xyz) {
      auto& index = pages_[page_index(xyz)];
      if(index==base_cell) {
        index = Index(values_.size()/64);
        values_.resize(values_.size()+64);
      }
      return std::size_t(index)*64 + local_index(xyz);
    }

    std::size_t offset(const Coordinate& xyz) const {
      return std::size_t(pages_[page_index(xyz)])*64 + local_index(xyz);
    }

    double operator[](const Coordinate& xyz) const { return values_[offset(xyz)]; }
    double& at_offset(std::size_t offset) { return values_[offset]; }

    void compact() {
      values_.shrink_to_fit();
    }
    std::size_t bytes() const {
      return pages_.capacity()*sizeof(Index) + values_.capacity()*sizeof(double);
    }

   private:
    std::size_t page_index(const Coordinate& xyz) const {
      return (std::size_t(xyz[0] >> 2)*blocks_y_ + (xyz[1] >> 2))*blocks_z_ + (xyz[2] >> 2);
    }

    static std::size_t local_index(const Coordinate& xyz) {
      return std::size_t((xyz[0] & 3)*16 + (xyz[1] & 3)*4 + (xyz[2] & 3));
    }

    int blocks_y_, blocks_z_;
    std::vector<Index> pages_;
    std::vector<double> values_;
  };

  struct Cell {
    Coordinate origin;
    Index link;
  };
  struct Location {
    Coordinate origin{};
    Point t{};
    Index link=base_cell;
    int edge=0;
  };

 public:
  using Base = std::function<double(const Point&)>;
  using Evaluate = std::function<void(const std::vector<Index>&,std::vector<double>&)>;

  HybridField(const HostGridConfig& cfg, const Coordinate& finest, const Base& base,
              const Evaluate& evaluate, HostGridStats& stats)
      : root_(cfg.mesh), fine_(finest), scale_(1 << cfg.adaptive_max_depth),
        temperature_(cfg.temperature), boltzmann_(cfg.steep_interpolation==1),
        nodes_(finest) {
    const double cap = cfg.surrogate_cap;
    const double active_limit = std::min(cap, cfg.adaptive_repulsion_kBT*temperature_);
    const double steep_limit = std::min(cfg.steep_limit, .1*cap);
    const std::size_t root_cells = std::size_t(root_[0])*root_[1]*root_[2];
    links_.resize(root_cells, base_cell);
    std::vector<Cell> frontier;
    frontier.reserve(root_cells);
    for(int x=0;x<root_[0];++x)for(int y=0;y<root_[1];++y)for(int z=0;z<root_[2];++z)
      frontier.push_back({{x*scale_, y*scale_, z*scale_}, Index(frontier.size())});

    Nodes sampled(finest);
    std::vector<std::uint64_t> requested_pages;
    std::vector<Index> keys;
    std::vector<std::size_t> offsets;
    std::vector<double> energies;
    auto request = [&](const Coordinate& xyz) {
      const auto offset = sampled.insert_offset(xyz);
      const auto page = offset/64;
      if(page>=requested_pages.size())requested_pages.resize(page+1);
      const auto mask = std::uint64_t(1) << (offset%64);
      if(requested_pages[page]&mask)return;
      requested_pages[page] |= mask;
      keys.push_back(key(xyz));
      offsets.push_back(offset);
    };

    // Process the entire level before interpolating so all direct energies
    // can be evaluated in blocks and shared by touching cells and halos.
    for(int depth=0;!frontier.empty();++depth) {
      const int edge = scale_ >> depth;
      const int half = edge/2;
      stats.adaptive_depth_reached = std::max(stats.adaptive_depth_reached, std::uint64_t(depth));
      for(const auto& cell:frontier) {
        if(depth>0) {
          const auto halo = stencil_coordinates(cell.origin, edge);
          for(int x:halo[0])for(int y:halo[1])for(int z:halo[2])request({x,y,z});
        }
        if(half) {
          for(int x=0;x<3;++x)for(int y=0;y<3;++y)for(int z=0;z<3;++z)
            if(x==1||y==1||z==1)request(point(cell.origin, half, x,y,z));
        }
      }
      if(!keys.empty()) {
        evaluate(keys, energies);
        if(energies.size()!=keys.size())throw std::runtime_error("hybrid host grid callback size mismatch");
        for(std::size_t i=0;i<keys.size();++i)sampled.at_offset(offsets[i])=energies[i];
        stats.adaptive_probes += keys.size();
        keys.clear();
        offsets.clear();
      }

      std::vector<Cell> next;
      for(const auto& cell:frontier) {
        std::array<double,64> stencil;
        bool steep = false;
        if(depth>0) {
          const auto xyz = stencil_coordinates(cell.origin, edge);
          double low = std::numeric_limits<double>::infinity(), high = -low;
          std::size_t i=0;
          for(int x:xyz[0])for(int y:xyz[1])for(int z:xyz[2]) {
            const double raw = sampled[{x,y,z}];
            if(!std::isfinite(raw))steep = true;
            low = std::min(low,raw);
            high = std::max(high,raw);
            stencil[i++] = bounded(raw,cap);
          }
          steep = steep || low < -steep_limit || high > steep_limit || high-low > steep_limit;
        }
        bool refine = false;
        if(half) {
          for(int x=0;x<3&&!refine;++x)for(int y=0;y<3&&!refine;++y)for(int z=0;z<3&&!refine;++z) {
            if(x!=1 && y!=1 && z!=1)continue;
            const auto xyz = point(cell.origin,half,x,y,z);
            const double exact = bounded(sampled[xyz],cap);
            const Point t{.5*x,.5*y,.5*z};
            const double estimate = depth==0 ? base(fractional(xyz))
                : packed_grid_value(stencil.data(),nullptr,4,4,t.data(),steep,boltzmann_,temperature_);
            refine = std::min(exact,estimate) < active_limit
                  && std::abs(estimate-exact) > cfg.adaptive_tolerance_K;
          }
        }
        if(refine) {
          if(links_.size() > steep_cell-8)throw std::length_error("hybrid host grid cell index overflow");
          const auto first = Index(links_.size());
          links_[cell.link] = first;
          links_.resize(first+8, base_cell);
          for(Index child=0;child<8;++child)
            next.push_back({{cell.origin[0] + half*int(child>>2),
                             cell.origin[1] + half*int((child>>1)&1),
                             cell.origin[2] + half*int(child&1)},first+child});
          ++stats.adaptive_refined_cells;
        } else {
          if(depth>0) {
            links_[cell.link] = leaf_cell | (steep ? steep_cell : 0);
            const auto xyz = stencil_coordinates(cell.origin, edge);
            const int lo = steep ? 1 : 0, hi = steep ? 3 : 4;
            for(int a=lo;a<hi;++a)for(int b=lo;b<hi;++b)for(int c=lo;c<hi;++c) {
              const auto q = Coordinate{xyz[0][a],xyz[1][b],xyz[2][c]};
              nodes_.at_offset(nodes_.insert_offset(q)) = stencil[(a*4+b)*4+c];
            }
            stats.steep_cells += steep;
          }
          ++stats.adaptive_leaves;
          stats.adaptive_terminal_cells += half==0;
        }
      }
      frontier = std::move(next);
    }
    nodes_.compact();
    links_.shrink_to_fit();
    stats.bytes += nodes_.bytes() + links_.capacity()*sizeof(Index);
  }

  bool evaluate_if_refined(const Point& frac, double& value, HostGridStats& stats) const {
    const auto here=locate(frac);
    if(here.link==base_cell)return false;
    const bool steep=here.link&steep_cell;
    std::array<double,64> stencil;
    get_stencil(here,stencil);
    if(!steep)++stats.cubic_lookups;
    else if(boltzmann_)++stats.boltzmann_lookups;
    else ++stats.linear_lookups;
    value=packed_grid_value(stencil.data(),nullptr,4,4,here.t.data(),steep,boltzmann_,temperature_);
    return true;
  }

  bool differential_if_refined(const Point& frac,const std::array<double,9>& inverse,
      HostGridDifferential& output) const {
    const auto here=locate(frac);
    if(here.link==base_cell)return false;
    const bool steep=here.link&steep_cell;
    std::array<double,64> stencil;
    get_stencil(here,stencil);
    const double energy=packed_grid_value(stencil.data(),nullptr,4,4,here.t.data(),steep,boltzmann_,temperature_);
    const int start=steep?1:0;
    output=stencil_differential(energy,here.t,
        {double(fine_[0])/here.edge,double(fine_[1])/here.edge,double(fine_[2])/here.edge},
        inverse,!steep,steep&&boltzmann_,temperature_,[&](std::size_t a,std::size_t b,std::size_t c){
          return stencil[((a+start)*4+b+start)*4+c+start];
        });
    return true;
  }

 private:
  Location locate(const Point& frac) const {
    Coordinate root_cell{},origin{};
    Point lattice{};
    for(int d=0;d<3;++d) {
      const double end = fine_[d];
      double value_on_axis = frac[d]*end;
      const double boundary = std::round(value_on_axis);
      if(std::abs(value_on_axis-boundary) <= 32*std::numeric_limits<double>::epsilon()*end)
        value_on_axis = boundary==end ? 0. : boundary;
      root_cell[d]=std::min(root_[d]-1,int(value_on_axis/scale_));
      origin[d]=root_cell[d]*scale_;
      lattice[d]=value_on_axis;
    }
    Index link = links_[(std::size_t(root_cell[0])*root_[1]+root_cell[1])*root_[2]+root_cell[2]];
    if(link==base_cell)return {};
    int edge = scale_;
    while(!(link&leaf_cell)) {
      const int half = edge/2;
      Index child=0;
      for(int d=0;d<3;++d) {
        const bool upper = lattice[d]>=origin[d]+half;
        child=(child<<1)|upper;
        if(upper)origin[d]+=half;
      }
      link=links_[link+child];
      edge=half;
    }
    const Point t{(lattice[0]-origin[0])/edge, (lattice[1]-origin[1])/edge, (lattice[2]-origin[2])/edge};
    return {origin,t,link,edge};
  }

  void get_stencil(const Location& here,std::array<double,64>& stencil) const {
    const bool steep=here.link&steep_cell;
    const auto xyz=stencil_coordinates(here.origin,here.edge);
    if(steep) {
      for(int a=1;a<3;++a)for(int b=1;b<3;++b)for(int c=1;c<3;++c)
        stencil[(a*4+b)*4+c]=nodes_[{xyz[0][a],xyz[1][b],xyz[2][c]}];
    } else {
      std::size_t i=0;
      for(int x:xyz[0])for(int y:xyz[1])for(int z:xyz[2])stencil[i++]=nodes_[{x,y,z}];
    }
  }

  int periodic(int x, int axis) const {
    const int n = fine_[axis];
    return x<0 ? x+n : (x>=n ? x-n : x);
  }

  Coordinate point(const Coordinate& origin, int step, int x, int y, int z) const {
    return {periodic(origin[0]+step*x,0), periodic(origin[1]+step*y,1), periodic(origin[2]+step*z,2)};
  }

  Index key(const Coordinate& xyz) const {
    return (Index(xyz[0])*fine_[1]+xyz[1])*fine_[2]+xyz[2];
  }

  Point fractional(const Coordinate& xyz) const {
    return {double(xyz[0])/fine_[0],double(xyz[1])/fine_[1],double(xyz[2])/fine_[2]};
  }

  std::array<std::array<int,4>,3> stencil_coordinates(const Coordinate& origin, int edge) const {
    std::array<std::array<int,4>,3> coordinates{};
    for(int d=0;d<3;++d)for(int i=0;i<4;++i)
      coordinates[d][i]=periodic(origin[d]+(i-1)*edge,d);
    return coordinates;
  }

  static double bounded(double energy, double cap) {
    return std::isfinite(energy) ? std::clamp(energy,-cap,cap) : cap;
  }

  Coordinate root_, fine_;
  int scale_;
  double temperature_;
  bool boltzmann_;
  Nodes nodes_;
  std::vector<Index> links_;
};

}
#endif
