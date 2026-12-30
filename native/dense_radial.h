#pragma once
#include <cmath>
#include <cstddef>
#include <vector>

// Host-built coefficients shared by the CPU and CUDA real-space evaluators.
struct DenseBoysTerms {
 double c[6];
 double& operator[](int i){return c[i];}
 double operator[](int i) const{return c[i];}
};
inline std::vector<DenseBoysTerms> dense_boys(double alpha,double rc2){
  // erf(alpha*r)/r = (2 alpha / sqrt(pi)) F_0(x), x = (alpha*r)^2.
  // F_n(x) = integral_0^1 u^(2n) exp(-x u^2) du. dF_n/dx = -F_(n+1).
  // On a 1/64 interval the Taylor remainder about its midpoint is at most
  // (1/128)^6 / (720*13) < 2.5e-17 before the common prefactor.
  std::vector<DenseBoysTerms> boys(1+size_t(64*(alpha*alpha)*rc2));
  for(size_t i=0;i<boys.size();++i){
   const long double x=(i+.5L)/64;
   long double factor=2.L*alpha/std::sqrt(std::acos(-1.L))*std::exp(-x);
   for(int n=0;n<6;++n){
    long double t=1.L/(2*n+1),s=t;
    for(int j=1;j<256;++j){
     t*=2*x/(2*n+2*j+1);s+=t;
     if(t<=1e-20L*s)break;
    }
    boys[i][n]=double(s*factor);
    factor/=-double(n+1);
   }
  }
  return boys;
}
