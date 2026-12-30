#ifndef POREMC_HOST_GRID_DIFFERENTIAL_H
#define POREMC_HOST_GRID_DIFFERENTIAL_H

#include "host_grid.h"
#include "host_grid_interp.h"
#include <algorithm>
#include <cmath>
#include <limits>

namespace poremc::grid_detail {

inline HostGridDifferential unavailable_differential(double energy) {
  const double nan=std::numeric_limits<double>::quiet_NaN();
  return {energy,{nan,nan,nan},nan,false};
}

// Compute the differential of one fixed tensor-product stencil. For thermal
// interpolation, accumulate the differential of Z and apply -T log Z.
// Reader indexes a contiguous logical cubic or two-corner linear stencil.
template<class Reader>
HostGridDifferential stencil_differential(double energy, const std::array<double,3>& t,
    const std::array<double,3>& level_mesh, const std::array<double,9>& inverse,
    bool cubic, bool thermal, double temperature, Reader node) {
  if(!std::isfinite(energy))return unavailable_differential(energy);
  std::array<std::array<double,4>,3> weights{}, first{}, second{};
  for(std::size_t d=0;d<3;++d){
    const double x=t[d],x2=x*x;
    if(cubic){
      cubic_weights(x,weights[d].data());
      first[d]={-.5+2*x-1.5*x2, -5*x+4.5*x2, .5+4*x-4.5*x2, -x+1.5*x2};
      second[d]={2-3*x, -5+9*x, 4-9*x, -1+3*x};
    }else{
      weights[d]={1-x,x};
      first[d]={-1.,1.};
    }
  }
  const std::size_t width=cubic?4:2;
  double minimum=0.;
  if(thermal){
    minimum=std::numeric_limits<double>::infinity();
    for(std::size_t i=0;i<width;++i)for(std::size_t j=0;j<width;++j)for(std::size_t k=0;k<width;++k)
      minimum=std::min(minimum,node(i,j,k));
  }
  // Use the widest native accumulator for stable thermal derivatives. A
  // zero-weight corner can contribute to dZ, so the shift uses all corners.
  long double partition=0.;
  std::array<long double,3> gradient{};
  std::array<std::array<long double,3>,3> hessian{};
  for(std::size_t i=0;i<width;++i)for(std::size_t j=0;j<width;++j)for(std::size_t k=0;k<width;++k){
    const double u=node(i,j,k);
    const long double coefficient=thermal
        ? std::exp(-(static_cast<long double>(u)-minimum)/temperature) : u;
    const std::array<std::size_t,3> ijk{i,j,k};
    if(thermal)partition+=coefficient*weights[0][i]*weights[1][j]*weights[2][k];
    for(std::size_t a=0;a<3;++a){
      const std::size_t b=(a+1)%3,c=(a+2)%3;
      gradient[a]+=coefficient*first[a][ijk[a]]*weights[b][ijk[b]]*weights[c][ijk[c]];
      hessian[a][a]+=coefficient*second[a][ijk[a]]*weights[b][ijk[b]]*weights[c][ijk[c]];
      hessian[a][b]+=coefficient*first[a][ijk[a]]*first[b][ijk[b]]*weights[c][ijk[c]];
    }
  }
  for(std::size_t d=0;d<3;++d)hessian[(d+1)%3][d]=hessian[d][(d+1)%3];
  if(thermal){
    if(!(partition>0.)||!std::isfinite(partition))return unavailable_differential(energy);
    for(auto& g:gradient)g/=partition;
    for(std::size_t a=0;a<3;++a)for(std::size_t b=0;b<3;++b)
      hessian[a][b]=-temperature*(hessian[a][b]/partition - gradient[a]*gradient[b]);
    for(auto& g:gradient)g*=-temperature;
  }

  HostGridDifferential output{energy,{},0.,true};
  long double laplacian=0.;
  // t_a = level_mesh[a] * f_a - origin_a, f = x_cart * inverse.
  // Contract every Hessian term with J^T J, including mixed terms.
  for(std::size_t d=0;d<3;++d){
    std::array<long double,3> jacobian{};
    long double g=0.;
    for(std::size_t a=0;a<3;++a){
      jacobian[a]=static_cast<long double>(inverse[3*d+a])*level_mesh[a];
      g+=jacobian[a]*gradient[a];
    }
    output.gradient[d]=static_cast<double>(g);
    for(std::size_t a=0;a<3;++a)for(std::size_t b=0;b<3;++b)
      laplacian+=hessian[a][b]*jacobian[a]*jacobian[b];
  }
  output.laplacian=static_cast<double>(laplacian);
  if(!std::isfinite(output.laplacian)||!std::all_of(output.gradient.begin(),output.gradient.end(),
      [](double u){return std::isfinite(u);}))return unavailable_differential(energy);
  constexpr double boundary_margin=1e-10;
  output.interior=std::all_of(t.begin(),t.end(),[](double x){
    return x>boundary_margin && x<1-boundary_margin;
  });
  return output;
}

}
#endif
