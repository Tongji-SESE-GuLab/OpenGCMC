// Experimental bound for near-orthogonal, unshifted LJ + Ewald K=1 rigid insertion.
#pragma once
#include "short_range_cuda.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cfenv>
#include <limits>
#include <vector>
extern "C" int poremc_spatial_host_sites(void*,size_t,const double*,const double*,double,int,int,double,PoreMCCudaPairSite*);
namespace poremc {
class SpatialReject {
 using S=PoreMCCudaPairSite;
 using Box=std::vector<S>;
 static constexpr double ck=167100.94689828736, guard=1.e-4;
 std::array<int,3> n{};
 std::array<double,3> L{};
 std::array<double,9> inv{};
 std::vector<Box> host,guest;
 std::vector<S> probes;
 size_t host_sites=0,guests=0;
 double rc=0,pad=0,host_floor=0,guest_floor=0,internal_floor=0;
 bool ok=false;
 static bool site_ok(const S& s){
  return s.sigma>=.1&&s.sigma<20&&s.sqrt_epsilon>=.01&&s.sqrt_epsilon<100&&std::abs(s.charge)<10.;
 }
 static double floor_pair(const S& a,const S& b){
  const double sig=(a.sigma+b.sigma)*.5,e=a.sqrt_epsilon*b.sqrt_epsilon,c=std::max(0.,-ck*a.charge*b.charge)/sig;
  // 4e(t^12-t^6) >= -2e + 2e*t^12. Minimize the latter minus c*t.
  return -2*e-(11./12.)*c*std::pow(c/(24*e),1./11.);
 }
 bool frac(const double* p,double* f)const{
  for(int d=0;d<3;++d)if(!(std::abs(p[d])<1000.))return false;
  for(int d=0;d<3;++d){
   const double a=p[0]*inv[d]+p[1]*inv[d+3]+p[2]*inv[d+6];
   if(!std::isfinite(a))return false;
   f[d]=a-std::floor(a);
  }
  return true;
 }
 int key(int i,int j,int k)const{return (i*n[1]+j)*n[2]+k;}
 std::array<int,3> center(const double *f)const{
  return {std::min(n[0]-1,int(f[0]*n[0])),std::min(n[1]-1,int(f[1]*n[1])),std::min(n[2]-1,int(f[2]*n[2]))};
 }
 template<class F> void boxes(const double* f,F fn){
  auto c=center(f);
  for(int i=-1;i<=1;++i)for(int j=-1;j<=1;++j)for(int k=-1;k<=1;++k)
   fn(key((c[0]+n[0]+i)%n[0],(c[1]+n[1]+j)%n[1],(c[2]+n[2]+k)%n[2]));
 }
 void add(std::vector<Box>& grid,const S& s){boxes(s.fraction,[&](int i){grid[i].push_back(s);});}
 public:
 bool initialize(void* frame,size_t hosts,const std::array<double,9>& h,const std::array<double,9>& inverse,
                 double cutoff,double alpha,const std::vector<double>& sigma,const std::vector<double>& eps,
                 const std::vector<double>& q,const std::vector<std::vector<double>>& particles){
  inv=inverse;rc=cutoff;host_sites=hosts;pad=1e-8;
  if(std::fegetround()!=FE_TONEAREST||!hosts||hosts>=100000||q.empty()||q.size()>64||!(alpha>0&&alpha<10))return false;
  for(int d=0;d<3;++d){
   L[d]=h[4*d];if(!(L[d]>10&&L[d]<100&&rc>2&&2*rc<L[d]))return false;
   n[d]=int(std::floor(L[d]/2.4)); // one-cell halo always covers the overlap guard
   for(int j=0;j<3;++j)if(j!=d){
    if(!(std::abs(h[3*d+j])<1e-9))return false;
    pad+=.5*std::abs(h[3*d+j]);
   }
  }
  for(size_t a=0;a<q.size();++a){
   S p{{},sigma[a],std::sqrt(eps[a]),q[a]};if(!site_ok(p))return false;
   for(const S& other:probes)
    internal_floor-=ck*std::max(0.,p.charge*other.charge)*std::max(2*alpha/std::sqrt(std::acos(-1.)),1/rc);
   probes.push_back(p);
  }
  if(particles.size()*q.size()>100000-hosts)return false;
  for(const S& p:probes)for(const S& b:probes)guest_floor+=floor_pair(p,b);
  host.resize(size_t(n[0])*n[1]*n[2]);guest.resize(host.size());
  std::vector<S> source(hosts);
  if(poremc_spatial_host_sites(frame,hosts,h.data(),inv.data(),rc,0,2,alpha,source.data()))return false;
  for(const S& b:source){
   if(!site_ok(b))return false;
   for(double x:b.fraction)if(!(x>=0&&x<=1))return false;
   for(const S& p:probes)host_floor+=floor_pair(p,b);
   add(host,b);
  }
  ok=true;
  for(const auto& x:particles)update(x,true);
  return ok;
 }
 void update(const std::vector<double>& x,bool insert){
  if(!ok)return;
  if(std::fegetround()!=FE_TONEAREST){ok=false;return;}
  if(x.size()!=3*probes.size()||(!insert&&!guests)){ok=false;return;}
  for(size_t a=0;a<probes.size();++a){
   S s=probes[a];if(!frac(x.data()+3*a,s.fraction)){ok=false;return;}
   if(insert)add(guest,s);
   else boxes(s.fraction,[&](int i){
    auto& v=guest[i];auto it=std::find_if(v.begin(),v.end(),[&](const S& other){
     return other.sigma==s.sigma&&other.sqrt_epsilon==s.sqrt_epsilon&&other.charge==s.charge&&
            std::equal(other.fraction,other.fraction+3,s.fraction);
    });
    if(it==v.end()){ok=false;return;}*it=v.back();v.pop_back();
   });
  }
  if(insert)++guests;else --guests;
 }
 bool reject(const double* x,size_t actual_n,double reciprocal_lo,double reciprocal_hi,double threshold)const{
  if(!ok||std::fegetround()!=FE_TONEAREST||actual_n!=guests||guests>(100000-host_sites)/probes.size()||
     !(std::abs(reciprocal_lo)<1e100&&std::abs(reciprocal_hi)<1e100&&reciprocal_lo<=reciprocal_hi&&std::abs(threshold)<1e10))return false;
  double gain=0.;
  for(size_t a=0;a<probes.size();++a){
   double f[3];if(!frac(x+3*a,f))return false;const auto c=center(f);const int i=key(c[0],c[1],c[2]);
   const S& p=probes[a];double best=0.;
   for(const Box* box:{&host[i],&guest[i]})for(const S& b:*box){
    double delta[3];for(int d=0;d<3;++d){double t=f[d]-b.fraction[d];delta[d]=(t-std::nearbyint(t))*L[d];}
    const double r2=delta[0]*delta[0]+delta[1]*delta[1]+delta[2]*delta[2];
    if(r2>4.)continue; // witness search only; all omitted pairs are still covered by the global floor
    const double r=std::sqrt(r2),lo=r-pad,hi=r+pad;
    if(lo<=guard)return false; // cannot certify a finite log weight; preserve original RNG branch
    const double sig=.5*(p.sigma+b.sigma);
    if(hi>=sig||hi>=rc)continue;
    const double v=sig/hi,v2=v*v,t=v2*v2*v2;
    const double witness=4*p.sqrt_epsilon*b.sqrt_epsilon*t*(t-1)-std::abs(ck*p.charge*b.charge)/lo;
    // Leaving the witness's negative global bound in the base makes this looser, never stronger.
    best=std::max(best,witness);
   }
   gain+=best;
  }
  const double base=host_floor+double(guests)*guest_floor+internal_floor+reciprocal_lo;
  // Restricted scales: every external distance > 1e-4 A, sigma<20, e<1e4,
  // <=6.4M pairs, so LJ intermediates, energies, and the K=1 log weight
  // stay finite. Conservative padding also covers the native FP64 summation.
  const double scale=gain+std::abs(host_floor)+double(guests)*std::abs(guest_floor)
                    +std::abs(internal_floor)+std::abs(reciprocal_lo)+std::abs(threshold)+1.;
  return std::isfinite(scale)&&std::isfinite(base)&&gain+base-1.-1e-8*scale>threshold;
 }
};
}
