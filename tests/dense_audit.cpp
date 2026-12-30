// Standalone audit against a full voxel scan and a scalar minimum-image oracle.
// c++ -O3 -ffp-contract=off -std=c++17 tests/dense_audit.cpp -o /tmp/dense_audit
#include "../native/host_grid.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <random>
#include <stdexcept>
struct V {double x,y,z;};
using Mat=std::array<double,9>;
V row(V p,const Mat& h){
 return {p.x*h[0]+p.y*h[3]+p.z*h[6],p.x*h[1]+p.y*h[4]+p.z*h[7],p.x*h[2]+p.y*h[5]+p.z*h[8]};
}
V sub(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
double norm(V a){return std::sqrt(dot(a,a));}
#include "../native/dense_cavity.h"
#include "../native/dense_lj.h"
#define require(ok) do { if(!(ok))throw std::runtime_error("dense audit mismatch at " + std::to_string(__LINE__)); } while(0)
std::mt19937_64 gen(984321);
double uniform(){return std::generate_canonical<double,53>(gen);}
void cavity_audit(){
 constexpr double L=25.832,step=L/32,eps=.05;
 constexpr int M=32*32*32;
 Mat H{L,0,0,0,L,0,0,0,L},inv{1/L,0,0,0,1/L,0,0,0,1/L};
 auto center=[](int a){return V{(a/1024+.5)*step,(a/32%32+.5)*step,(a%32+.5)*step};};
 auto host=[](V v){return v.x+v.y-v.z>16?1000.:0.;};
 DenseCavity guide(H,inv,3.72,298.,1.-eps,host);
 std::vector<int> state;
 double worst=0.,normalization=0.;
 int tested=0,reverse=0;
 auto audit=[&](){
  std::vector<int> open(M);int free=0;
  for(int a=0;a<M;++a){
   require(guide.key(center(a))==a);
   if(host(center(a))>149.)continue;
   int count=0;
   for(int b:state){
    int dd=0;
    for(int stride:{1,32,1024}){
     int d=std::abs((a/stride)%32-(b/stride)%32);
     d=std::min(d,32-d);dd+=d*d;
    }
    count+=std::sqrt(dd)*step<.88*3.72;
   }
   if(!count){open[a]=1;require(guide.select(free++)==a);}
  }
  require(guide.available==free);
  long double sum=0;
  for(int a=0;a<M;++a){
   const double expected=free?eps+open[a]*(1.-eps)*M/free:1.;
   const double l=guide.logq(a,false);
   worst=std::max(worst,std::abs(l-std::log(expected)));
   sum+=std::exp(l)/M;++tested;
  }
  normalization=std::max(normalization,double(std::abs(sum-1.L)));
 };
 audit();
 for(int j=0;j<300;++j){
  int b=j==0?0:j==1?M-1:j%4==0?0:int(uniform()*M);
  auto f=guide.logq(b,false);guide.change(b,true);state.push_back(b);
  worst=std::max(worst,std::abs(f-guide.logq(b,true)));++reverse;
  if(j%2){
   int k=int(uniform()*state.size()),a=state[k];
   const double r=guide.logq(a,true);
   guide.change(a,false);state.erase(state.begin()+k);
   worst=std::max(worst,std::abs(r-guide.logq(a,false)));++reverse;
  }
  if(j%7==0&&j>0){
   guide.change(state.back(),false);state.back()=int(uniform()*M);guide.change(state.back(),true);
  }
  if(j%25==0||j==299)audit();
 }
 // Empty from the start and empty only because the sole candidate is blocked.
 DenseCavity empty(H,inv,3.72,298.,.95,[](V){return 1e5;});
 require(empty.logq(empty.key(empty.draw(uniform)),false)==0.);
 DenseCavity one(H,inv,3.72,298.,.95,[](V p){return std::max({p.x,p.y,p.z})<step?0.:1e5;});
 const auto l=one.logq(0,false);one.change(0,true);
 require(one.available==0&&one.logq(0,true)==l&&one.logq(0,false)==0.);
 one.change(0,false);require(one.available==1);
 require(worst<1e-11&&normalization<1e-11);
 std::cout<<"points="<<tested<<" reverse_pairs="<<reverse<<" max_log_error="<<worst
          <<" max_normalization_error="<<normalization<<" empty_fallback=ok\n";
}
void pair_audit(){
 const Mat H{26,0,0,4,28,0,-3,5,30};
 const Mat inv{1./26,0,0,-4./(26*28),1./28,0,104./(26*28*30),-5./(28*30),1./30};
 constexpr double rc=11.,sigma=3.72,epsilon=158.5;
 constexpr int n=137;
 double x[n],y[n],z[n],s[n],e[n];
 for(int i=0;i<n;++i){
  x[i]=uniform();y[i]=uniform();z[i]=uniform();s[i]=2.+uniform()*2;e[i]=i%9?2.+9.*uniform():0.;
 }
 poremc::HostGridSites sites{n,rc,x,y,z,s,e,nullptr};
 DenseLJ cpp(H,inv,sites,sigma,epsilon,true,false);
#ifdef POREMC_DENSE_RUST
 DenseLJ rust(H,inv,sites,sigma,epsilon,true,true);
#endif
 std::vector<V> guests;
 auto point=[](){return V{2.*uniform()-.5,2.*uniform()-.5,2.*uniform()-.5};};
 auto pair=[&](V a,V b,double sig,double ep){
  V f=sub(a,b);
  V d=row({f.x-std::round(f.x),f.y-std::round(f.y),f.z-std::round(f.z)},H);
  double r2=dot(d,d);
  if(r2>=rc*rc||ep==0)return 0.;
  double t=std::pow(sig*sig/r2,3),c=std::pow(sig/rc,6);
  return 4.*ep*(t*(t-1.)-c*(c-1.));
 };
 double err=0.;int queries=0;
 for(int i=0;i<10000;++i){
  V f=point(),xyz=row(f,H);
  if(i%3==0&&guests.size()<160){
   cpp.reserve();cpp.insert(xyz);
#ifdef POREMC_DENSE_RUST
   rust.reserve();rust.insert(xyz);
#endif
   guests.push_back(f);
  }else if(i%4==0&&!guests.empty()){
   size_t j=gen()%guests.size();V tail=row(guests.back(),H);
   cpp.erase(j,tail);
#ifdef POREMC_DENSE_RUST
   rust.erase(j,tail);
#endif
   guests[j]=guests.back();guests.pop_back();
  }
  if(i%5==0&&!guests.empty()){
   size_t j=gen()%guests.size();
   f=point();xyz=row(f,H);
   cpp.set(j,xyz);
#ifdef POREMC_DENSE_RUST
   rust.set(j,xyz);
#endif
   guests[j]=f;
  }
  size_t skip=i%3&&guests.size()?gen()%guests.size():SIZE_MAX;
  f=skip==SIZE_MAX?point():guests[skip];xyz=row(f,H);
  double host=0.,guest=0.;
  for(int k=0;k<n;++k)host+=pair(f,{x[k],y[k],z[k]},.5*(sigma+s[k]),std::sqrt(epsilon)*e[k]);
  for(size_t k=0;k<guests.size();++k)if(k!=skip)guest+=pair(f,guests[k],sigma,epsilon);
  double a=cpp.host(xyz),b=cpp.guest(xyz,skip);
  require(std::isfinite(a)&&std::isfinite(b));
#ifdef POREMC_DENSE_RUST
  require(a==rust.host(xyz)&&b==rust.guest(xyz,skip));
#endif
  err=std::max({err,std::abs(a-host)/(1+std::abs(host)),std::abs(b-guest)/(1+std::abs(guest))});
  queries+=2;
 }
 // Separate exact overlaps (infinite repulsion) from finite error bounds.
 if(!guests.empty()){
  const V v=row(guests[0],H);
  require(std::isinf(cpp.guest(v,SIZE_MAX)));
#ifdef POREMC_DENSE_RUST
  require(std::isinf(rust.guest(v,SIZE_MAX)));
#endif
 }
 require(err<1e-9);
 std::cout<<"skew_cell_energy_queries="<<queries<<" max_abs_error_over_1_plus_abs_U="<<err<<"\n";
}
int main(){cavity_audit();pair_audit();}
