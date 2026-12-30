#ifndef POREMC_ADAPTIVE_HOST_GRID_H
#define POREMC_ADAPTIVE_HOST_GRID_H

#include "host_grid.h"
#include "host_grid_differential.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <unordered_map>

namespace poremc::grid_detail {

class AdaptiveField {
  using Index = std::uint32_t;
  using Coordinate = std::array<Index,3>;
  using Corners = std::array<Index,8>;
  using Clock = std::chrono::steady_clock;
  static constexpr Index leaf_flag=Index(1)<<31;
  static constexpr Index thermal_flag=Index(1)<<30;
  static constexpr Index index_mask=thermal_flag-1;
  static constexpr Index unset=std::numeric_limits<Index>::max();

  struct Cell { Coordinate origin; Index link; };
  struct Sample { Index key; double value; Index retained=unset; };

 public:
  using Evaluate = std::function<void(std::size_t,const double*,double*)>;

  static std::array<int,3> finest_mesh(const HostGridConfig& cfg) {
    if(cfg.adaptive_max_depth<1 || cfg.adaptive_max_depth>6)
      throw std::invalid_argument("adaptive host grid depth must be in [1,6]");
    const int multiplier=1<<cfg.adaptive_max_depth;
    constexpr std::size_t point_limit=16777216;
    std::size_t points=1;
    std::array<int,3> mesh{};
    for(std::size_t d=0;d<3;++d){
      if(cfg.mesh[d]<4 || cfg.mesh[d]>std::numeric_limits<int>::max()/multiplier)
        throw std::invalid_argument("invalid adaptive host root grid");
      mesh[d]=cfg.mesh[d]*multiplier;
      if(points>point_limit/std::size_t(mesh[d]))
        throw std::invalid_argument("adaptive host finest lattice exceeds 16777216 points");
      points*=std::size_t(mesh[d]);
    }
    return mesh;
  }

  AdaptiveField(const HostGridConfig& cfg,const std::array<int,3>& fine,double charge,
                const std::vector<double>& reciprocal,const Evaluate& evaluate,HostGridStats& stats)
      :base_(cfg.mesh),subdivision_(1<<cfg.adaptive_max_depth),temperature_(cfg.temperature) {
    const auto started=Clock::now();
    const auto count=[](const std::array<int,3>& shape){
      return std::size_t(shape[0])*shape[1]*shape[2];
    };
    const std::size_t fine_points=count(fine),root_points=count(base_);
    if(!reciprocal.empty() && reciprocal.size()!=fine_points)
      throw std::invalid_argument("adaptive host reciprocal lattice shape mismatch");
    // Unique samples, including certification probes, are shared only while
    // building this site type. The retained representation uses compact indices.
    std::unordered_map<Index,Index> indices;
    indices.reserve(root_points);
    std::vector<Sample> samples;
    samples.reserve(root_points);
    std::vector<Cell> cells;
    cells.reserve(root_points);
    links_.resize(root_points);
    const Index base_edge=Index(subdivision_);
    for(Index x=0;x<Index(base_[0]);++x)
      for(Index y=0;y<Index(base_[1]);++y)
        for(Index z=0;z<Index(base_[2]);++z)
          cells.push_back({{x*base_edge,y*base_edge,z*base_edge},Index(cells.size())});
    const auto key=[&](const Coordinate& p,Index edge,Index x,Index y,Index z){
      const auto periodic_end=[](Index i,Index limit){return i==limit?Index(0):i;};
      const Index px=periodic_end(p[0]+edge*x,Index(fine[0]));
      const Index py=periodic_end(p[1]+edge*y,Index(fine[1]));
      const Index pz=periodic_end(p[2]+edge*z,Index(fine[2]));
      return (px*Index(fine[1])+py)*Index(fine[2])+pz;
    };
    const auto add=[&](Index point){
      if(indices.emplace(point,Index(samples.size())).second)
        samples.push_back({point,0.});
    };
    for(const Cell& cell:cells)add(key(cell.origin,0,0,0,0));
    const double active_limit=std::min(cfg.surrogate_cap,cfg.adaptive_repulsion_kBT*temperature_);
    constexpr std::size_t chunk=4096;
    std::vector<double> xyz(3*chunk),energy(chunk);
    std::size_t evaluated=0;
    for(int depth=0;!cells.empty();++depth){
      const Index edge=base_edge>>depth;
      const Index half=edge/2;
      stats.adaptive_depth_reached=std::max(stats.adaptive_depth_reached,std::uint64_t(depth));
      if(half){
        for(const Cell& cell:cells)
          for(Index x=0;x<3;++x)for(Index y=0;y<3;++y)for(Index z=0;z<3;++z)
            if(x==1 || y==1 || z==1)add(key(cell.origin,half,x,y,z));
      }
      while(evaluated<samples.size()){
        const std::size_t n=std::min(chunk,samples.size()-evaluated);
        for(std::size_t i=0;i<n;++i){
          const Index point=samples[evaluated+i].key;
          const double fx=double(point/Index(fine[2])/Index(fine[1]))/fine[0];
          const double fy=double(point/Index(fine[2])%Index(fine[1]))/fine[1];
          const double fz=double(point%Index(fine[2]))/fine[2];
          for(std::size_t d=0;d<3;++d)
            xyz[3*i+d]=fx*cfg.cell[d]+fy*cfg.cell[3+d]+fz*cfg.cell[6+d];
        }
        const auto tick=Clock::now();
        evaluate(n,xyz.data(),energy.data());
        stats.real_space_query_seconds+=std::chrono::duration<double>(Clock::now()-tick).count();
        for(std::size_t i=0;i<n;++i){
          Sample& sample=samples[evaluated+i];
          double u=energy[i];
          if(charge!=0. && !reciprocal.empty())u+=charge*reciprocal[sample.key];
          sample.value=std::isfinite(u)?std::clamp(u,-cfg.surrogate_cap,cfg.surrogate_cap)
                                       :cfg.surrogate_cap;
        }
        evaluated+=n;
      }
      std::vector<Cell> next;
      for(const Cell& cell:cells){
        Corners samples_at_corners{};
        std::array<double,8> corners{};
        bool thermal=false;
        for(Index corner=0;corner<8;++corner){
          const Index point=key(cell.origin,edge,corner>>2,(corner>>1)&1,corner&1);
          const Index id=indices.at(point);
          samples_at_corners[corner]=id;
          corners[corner]=samples[id].value;
          thermal=thermal || (cfg.steep_interpolation==1 && corners[corner]>=active_limit);
        }
        bool refine=false;
        if(half){
          // Test the parent's actual interpolant at all edge/face midpoints
          // and the center. Either a real or predicted low-energy site matters.
          for(Index x=0;x<3 && !refine;++x)
            for(Index y=0;y<3 && !refine;++y)
              for(Index z=0;z<3 && !refine;++z){
                if(x!=1 && y!=1 && z!=1)continue;
                const double truth=samples[indices.at(key(cell.origin,half,x,y,z))].value;
                const double estimate=interpolate(corners,{.5*x,.5*y,.5*z},thermal,temperature_);
                refine=std::min(truth,estimate)<active_limit &&
                       std::abs(truth-estimate)>cfg.adaptive_tolerance_K;
              }
        }
        if(refine){
          if(links_.size()>index_mask-7)throw std::length_error("adaptive host grid cell index overflow");
          const Index children=Index(links_.size());
          links_[cell.link]=children;
          links_.resize(children+8);
          for(Index child=0;child<8;++child)
            next.push_back({{cell.origin[0]+half*(child>>2),
                             cell.origin[1]+half*((child>>1)&1),
                             cell.origin[2]+half*(child&1)},children+child});
          ++stats.adaptive_refined_cells;
        }else{
          if(leaves_.size()>index_mask)throw std::length_error("adaptive host grid leaf index overflow");
          links_[cell.link]=Index(leaves_.size())|leaf_flag|(thermal?thermal_flag:0);
          for(Index& id:samples_at_corners){
            Sample& sample=samples[id];
            if(sample.retained==unset){
              sample.retained=Index(values_.size());
              values_.push_back(sample.value);
            }
            id=sample.retained;
          }
          leaves_.push_back(samples_at_corners);
          stats.steep_cells+=thermal;
          ++stats.adaptive_leaves;
          stats.adaptive_terminal_cells+=half==0;
        }
      }
      cells=std::move(next);
    }
    values_.shrink_to_fit();
    leaves_.shrink_to_fit();
    links_.shrink_to_fit();
    stats.bytes+=values_.capacity()*sizeof(double)+leaves_.capacity()*sizeof(Corners)
                 +links_.capacity()*sizeof(Index);
    stats.real_space_full_nodes+=fine_points;
    stats.real_space_evaluated_nodes+=evaluated;
    stats.adaptive_probes+=evaluated-root_points;
    stats.real_space_field_seconds+=std::chrono::duration<double>(Clock::now()-started).count();
  }

  double value(std::array<double,3> fractional,HostGridStats& stats) const {
    int depth=0;
    const Index link=locate(fractional,depth);
    const auto corners=leaf_values(link);
    const bool thermal=link&thermal_flag;
    if(thermal)++stats.boltzmann_lookups;
    else ++stats.linear_lookups;
    return interpolate(corners,fractional,thermal,temperature_);
  }

  HostGridDifferential differential(std::array<double,3> fractional,
      const std::array<double,9>& inverse) const {
    int depth=0;
    const Index link=locate(fractional,depth);
    const auto corners=leaf_values(link);
    const bool thermal=link&thermal_flag;
    const auto energy=interpolate(corners,fractional,thermal,temperature_);
    const double factor=1<<depth;
    return stencil_differential(energy,fractional,
        {base_[0]*factor,base_[1]*factor,base_[2]*factor},inverse,false,thermal,temperature_,
        [&](std::size_t a,std::size_t b,std::size_t c){return corners[(a*2+b)*2+c];});
  }

 private:
  Index locate(std::array<double,3>& fractional,int& depth) const {
    Coordinate root{};
    for(std::size_t d=0;d<3;++d){
      double i=fractional[d]*base_[d];
      // Locate either representation of a periodic or dyadic boundary on
      // the same face despite inverse-cell roundoff in a triclinic cell.
      const double lattice=i*subdivision_;
      const double nearest=std::round(lattice);
      const double end=double(base_[d])*subdivision_;
      if(std::abs(lattice-nearest)<=32*std::numeric_limits<double>::epsilon()*end)
        i=nearest==end?0.:nearest/subdivision_;
      root[d]=std::min(Index(base_[d]-1),Index(i));
      fractional[d]=i-root[d];
    }
    Index link=links_[(std::size_t(root[0])*base_[1]+root[1])*base_[2]+root[2]];
    while(!(link&leaf_flag)){
      Index child=0;
      for(double& coordinate:fractional){
        const Index right=coordinate>=.5;
        child=(child<<1)|right;
        coordinate=2*coordinate-right;
      }
      link=links_[link+child];
      ++depth;
    }
    return link;
  }

  std::array<double,8> leaf_values(Index link) const {
    const auto& leaf=leaves_[link&index_mask];
    std::array<double,8> corners{};
    for(std::size_t i=0;i<corners.size();++i)corners[i]=values_[leaf[i]];
    return corners;
  }

  static double interpolate(const std::array<double,8>& corners,const std::array<double,3>& t,
                            bool thermal,double temperature) {
    if(!thermal){
      const auto blend=[](double a,double b,double w){return (1-w)*a+w*b;};
      const double low=blend(blend(corners[0],corners[1],t[2]),blend(corners[2],corners[3],t[2]),t[1]);
      const double high=blend(blend(corners[4],corners[5],t[2]),blend(corners[6],corners[7],t[2]),t[1]);
      return blend(low,high,t[0]);
    }
    std::array<double,8> weights{};
    double minimum=std::numeric_limits<double>::infinity();
    for(std::size_t i=0;i<corners.size();++i){
      weights[i]=(i&4?t[0]:1-t[0])*(i&2?t[1]:1-t[1])*(i&1?t[2]:1-t[2]);
      if(weights[i]>0.)minimum=std::min(minimum,corners[i]);
    }
    double total=0.;
    for(std::size_t i=0;i<corners.size();++i)
      if(weights[i]>0.)total+=weights[i]*std::exp(-(corners[i]-minimum)/temperature);
    return minimum-temperature*std::log(total);
  }

  std::array<int,3> base_;
  int subdivision_;
  double temperature_;
  std::vector<Index> links_;
  std::vector<Corners> leaves_;
  std::vector<double> values_;
};

}
#endif
