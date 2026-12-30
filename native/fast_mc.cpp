// Independently derived, full C++ Monte Carlo loop. No upstream code copied.
#include "fast_mc.h"
#include "ewald_state.h"
#include "host_grid.h"
#include "guest_cells.h"
#include "short_range_cuda.h"
#include "dense_radial.h"
#include "spatial_reject.h"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <iomanip>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
extern "C" {
void* poremc_environment_create(size_t,const double*,const double*,const double*,const double*,const double*,double,int,double,int,int,int);
void poremc_environment_destroy(void*);
int poremc_environment_energy(void*,size_t,size_t,const double*,const double*,const double*,const double*,double*);
int poremc_environment_energy_excluding(void*,size_t,size_t,const double*,const double*,const double*,const double*,size_t,size_t,double*);
const char* poremc_last_error();
void* poremc_query_create(void*,size_t,const double*,const double*,const double*);
void poremc_query_destroy(void*);
int poremc_query_energy(void*,size_t,const double*,double*);
}
namespace {
constexpr double PI=3.1415926535897932384626433832795;
constexpr double CK=167100.94689828736;
thread_local std::string fast_error;
struct V {double x,y,z;};
V add(V a,V b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
V sub(V a,V b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
V mul(V a,double s){return {a.x*s,a.y*s,a.z*s};}
double dot(V a,V b){return a.x*b.x+a.y*b.y+a.z*b.z;}
V cross(V a,V b){return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
double norm(V a){return std::sqrt(dot(a,a));}
V unit(V a){double n=norm(a);if(n<1e-14)throw std::runtime_error("degenerate molecular reference axis");return mul(a,1/n);}
V get(const std::vector<double>& x,size_t i){return {x[3*i],x[3*i+1],x[3*i+2]};}
void put(std::vector<double>& x,size_t i,V v){x[3*i]=v.x;x[3*i+1]=v.y;x[3*i+2]=v.z;}
V row(V a,const std::array<double,9>& h){return {a.x*h[0]+a.y*h[3]+a.z*h[6],a.x*h[1]+a.y*h[4]+a.z*h[7],a.x*h[2]+a.y*h[5]+a.z*h[8]};}
using Env=std::unique_ptr<void,void(*)(void*)>;
struct Growth {
 std::vector<double> x;double logw=0,energy=0;bool valid=true;
 double first_draw=-1.,reverse_cap=0.;
};
struct HostMLP {
 size_t width;
 double cap;
 std::vector<double> input_weights,hidden_bias,output_weights,output_bias;

 HostMLP(size_t atoms,size_t neurons,const double* inputs,const double* hidden,
         const double* outputs,const double* bias,double cap_K)
     :width(neurons),cap(cap_K){
  constexpr double limit=1e12;
  if(width==0||width>256||atoms>std::numeric_limits<size_t>::max()/(6*width))
   throw std::invalid_argument("invalid host MLP width or site count");
  if(!(cap>0.&&cap<=limit))throw std::invalid_argument("invalid host MLP output cap in K");
  auto copy=[](const double* data,size_t count){
   if(!data||!std::all_of(data,data+count,[](double v){return std::abs(v)<=1e12;}))
    throw std::invalid_argument("invalid host MLP parameter");
   return std::vector<double>(data,data+count);
  };
  input_weights=copy(inputs,atoms*width*6);
  hidden_bias=copy(hidden,atoms*width);
  output_weights=copy(outputs,atoms*width);
  output_bias=copy(bias,atoms);
 }

 double energy(const double* xyz,const std::array<double,9>& inverse_cell)const{
  double total=0.;
  for(size_t i=0;i<output_bias.size();++i){
   const V f=row({xyz[3*i],xyz[3*i+1],xyz[3*i+2]},inverse_cell);
   const double x=2*PI*(f.x-std::floor(f.x));
   const double y=2*PI*(f.y-std::floor(f.y));
   const double z=2*PI*(f.z-std::floor(f.z));
   const std::array<double,6> features{
    std::cos(x),std::sin(x),std::cos(y),std::sin(y),std::cos(z),std::sin(z)
   };
   double correction=output_bias[i];
   for(size_t j=i*width;j<(i+1)*width;++j){
    double a=hidden_bias[j];
    for(size_t k=0;k<features.size();++k)a+=features[k]*input_weights[6*j+k];
    correction+=output_weights[j]*std::tanh(a);
   }
   total+=std::clamp(correction,-cap,cap);
  }
  return total;
 }
};
#include "dense_cavity.h"
V centroid(const double* xyz,size_t atoms){
 V c{0.,0.,0.};
 for(size_t j=0;j<atoms;++j)c=add(c,{xyz[3*j],xyz[3*j+1],xyz[3*j+2]});
 return mul(c,1./atoms);
}
struct MoleculePlan {
 std::unique_ptr<DenseCavity> ewald_cavity;
 std::vector<V> centered_body;
 double cavity_diameter=0.;
 size_t A,ntors;
 double z,scale14lj,scale14q;
 bool rigid,has_partial_charge;
 std::vector<double> sigma,epsilon,charge,bond,angle,body,brange,arange,bk,ak,tk,tp;
 std::vector<int32_t> parent,aref,dref,K,excluded,tidx,tn,graph;
 Env host_query{nullptr,poremc_query_destroy};
 std::vector<Env> host_sites;
 Env near_host_query{nullptr,poremc_query_destroy};
 std::vector<Env> near_sites;
 std::vector<double> host_lj_tail;
 double molecule_lj_tail=0.;
 std::vector<std::vector<size_t>> torsions_at;
 std::vector<double> bond_cube_lo,bond_cube_span,angle_cos,angle_cos_lo,angle_cos_span;
 std::vector<double> root_probability,root_threshold;
 std::vector<size_t> root_alias;
 std::array<int,3> root_shape{};
 // Equal fractional-volume and equal solid-angle bins in a one-molecule host field.
 std::vector<double> pose_cdf,pose_log_density;
 std::vector<V> axial_body;
 size_t axis_endpoint=0;
 bool needs_roll=false;
 std::unique_ptr<poremc::HostGrid> host_grid;
 std::unique_ptr<const HostMLP> host_mlp;
 size_t cuda_grid=std::numeric_limits<size_t>::max();
 explicit MoleculePlan(const PoreMCFastConfig& c)
     :A(c.atoms),ntors(c.torsions),z(c.activity),scale14lj(c.scale14_lj),
      scale14q(c.scale14_coulomb),rigid(c.rigid) {
  if(!A||z<0||!std::isfinite(z))throw std::invalid_argument("invalid molecule size or activity");
  auto dv=[&](const double*p,size_t n){return n ? std::vector<double>(p,p+n) : std::vector<double>{};};auto iv=[&](const int32_t*p,size_t n){return n ? std::vector<int32_t>(p,p+n) : std::vector<int32_t>{};};
  sigma=dv(c.sigma,A);epsilon=dv(c.epsilon,A);charge=dv(c.charge,A);bond=dv(c.bond_lengths,A);angle=dv(c.angles,A);body=dv(c.rigid_positions,3*A);
  has_partial_charge=std::any_of(charge.begin(),charge.end(),[](double value){return value!=0.0;});
  brange=dv(c.bond_ranges,2*A);arange=dv(c.angle_ranges,2*A);bk=dv(c.bond_constants,A);ak=dv(c.angle_constants,A);
  parent=iv(c.parents,A);aref=iv(c.angle_refs,A);dref=iv(c.dihedral_refs,A);K=iv(c.trials,A);excluded=iv(c.exclusions,A*A);
  tidx=iv(c.torsion_indices,4*ntors);tn=iv(c.torsion_periodicity,ntors);tk=dv(c.torsion_k,ntors);tp=dv(c.torsion_phase,ntors);
  for(auto k:K)if(k<1)throw std::invalid_argument("invalid CBMC trial count");
  graph.assign(A*A,static_cast<int32_t>(A+1));for(size_t i=0;i<A;++i){graph[i*A+i]=0;if(parent[i]>=0){graph[i*A+parent[i]]=1;graph[parent[i]*A+i]=1;}}
  for(size_t k=0;k<A;++k)for(size_t i=0;i<A;++i)for(size_t j=0;j<A;++j)graph[i*A+j]=std::min(graph[i*A+j],graph[i*A+k]+graph[k*A+j]);
  host_query=Env(poremc_query_create(c.host,A,sigma.data(),epsilon.data(),charge.data()),poremc_query_destroy);
  if(!host_query)throw std::runtime_error(poremc_last_error());
  for(size_t i=0;i<A;++i){host_sites.emplace_back(poremc_query_create(c.host,1,&sigma[i],&epsilon[i],&charge[i]),poremc_query_destroy);if(!host_sites.back())throw std::runtime_error(poremc_last_error());}
  torsions_at.resize(A);for(size_t t=0;t<ntors;++t)torsions_at[*std::max_element(tidx.begin()+4*t,tidx.begin()+4*t+4)].push_back(t);
  bond_cube_lo.resize(A);bond_cube_span.resize(A);angle_cos.resize(A);angle_cos_lo.resize(A);angle_cos_span.resize(A);
  for(size_t i=0;i<A;++i){double lo=brange[2*i],hi=brange[2*i+1];bond_cube_lo[i]=lo*lo*lo;bond_cube_span[i]=hi*hi*hi-lo*lo*lo;angle_cos[i]=std::cos(angle[i]);angle_cos_lo[i]=std::cos(arange[2*i+1]);angle_cos_span[i]=std::cos(arange[2*i])-angle_cos_lo[i];}
 }
};
#include "dense_lj.h"
#include "dense_ewald.h"
struct Fast {
 std::unique_ptr<DenseEwaldReal> ewald_real;
 std::unique_ptr<DenseCavity> cavity;
 std::unique_ptr<DenseLJ> dense;
 std::vector<double> dense_host;
 // Diagnostic only. Acceptance always uses freshly evaluated local energies.
 double dense_energy=0.;

 size_t max_particles;
 double T,rc,alpha,max_translation,max_rotation,Vbox;
 int shifted,coulomb,algorithm,threads;
 std::array<double,9> H,inv;
 std::array<double,5> probability;
 // Bound queries in molecules borrow this immutable auxiliary neighbor list.
 Env near_host{nullptr,poremc_environment_destroy};
 std::vector<MoleculePlan> molecules;
 std::vector<double> component_cdf;
 const MoleculePlan* mol=nullptr;
 std::vector<std::vector<double>> particles;
 std::vector<size_t> particle_type;
 std::vector<std::vector<size_t>> members;
 std::unique_ptr<poremc::EwaldState> longrange;
 bool reference_cbmc=false;
 bool dense_ewald=false;
 bool device_loop=false,device_cbmc=false;
 uint64_t device_seed=0;
 DenseCounters device_stats{};
 std::vector<DenseMode> fourier_table;
 bool delayed_acceptance=false,gridfree=false,factorized_rigid=false,host_pose=false,has_host_mlp=false;
 double near_cutoff=0.;
 bool partial_regrowth=false;
 double root_bias=0;
 // Counters per move: stage-1 evaluation/pass, exact evaluation, stage-2 accept.
 std::array<uint64_t,20> acceleration_counters{};
 std::vector<poremc::ChargeContribution> particle_charge;
 std::vector<double> particle_host_internal, particle_reference_local, particle_host_mlp;
 std::vector<double> scratch_reciprocal;
 std::mt19937_64 rng;
 std::array<uint64_t,10> counters{};
 uint64_t steps=0;
 void* host;
 size_t framework_site_count;
 Env short_range_cuda{nullptr,poremc_short_cuda_destroy};
 size_t short_range_min_batch=1;
 size_t cuda_dirty_first=0,cuda_dirty_end=std::numeric_limits<size_t>::max();
 std::vector<PoreMCCudaPairSite> short_range_guest_sites;
 std::vector<size_t> short_range_guest_offsets{0};
 uint64_t cuda_framework_batches=0,cuda_guest_batches=0,cuda_guest_uploads=0,cuda_guest_upload_bytes=0;
 uint64_t cuda_grid_batches=0,cuda_grid_site_lookups=0;
 uint64_t cuda_overlap_batches=0;
 // These caches never supply an acceptance decision or advance the live RNG.
 std::vector<uint64_t> delete_epoch;
 std::vector<double> delete_logw,exchange_xyz,exchange_energies;
 std::vector<unsigned char> exchange_rejected,reject_scalar;
 uint64_t accepted_epoch=1,delete_hits=0,delete_misses=0,prefetch_batches=0,prefetch_sites=0,prefetch_hits=0;
 uint64_t bound_tested=0,bound_skipped=0,bound_actual=0;
 size_t exchange_cursor=0,exchange_limit=0;
 bool use_delete_cache=true,use_reject_bound=false,use_spatial=false,spatial_tried=false;
 int exchange_rounding=FE_TONEAREST;
 std::unique_ptr<poremc::SpatialReject> spatial;
 uint64_t spatial_tested=0,spatial_skipped=0,spatial_actual=0;
 Env guest_cache{nullptr,poremc_environment_destroy};
 std::unique_ptr<poremc::GuestCells> guest_cells;
 bool guest_dirty=true;
 size_t excluded_particle=std::numeric_limits<size_t>::max();
 size_t excluded_site_begin=0, excluded_site_end=0;
 std::vector<size_t> guest_offsets;
 std::uint64_t guest_builds=0,guest_reuses=0,guest_updates=0;
 std::vector<double> scratch_other,scratch_trial,scratch_energy,scratch_values,scratch_weights,scratch_local_pair;
 std::vector<double> rigid_roots,rigid_root_u,rigid_poses,rigid_pose_u;
 double dsf_value=0,dsf_slope=0;

 Fast(const PoreMCFastConfig* configs,size_t components,const double* weights,int local,
      size_t mesh_refresh,bool background,bool partial,const char* lj_prefix,
      const char* electrostatic_path,double adaptive_tolerance=0.,int adaptive_depth=0,
      double adaptive_repulsion=10.,bool adaptive_hybrid=false)
     :max_particles(configs[0].max_particles),T(configs[0].temperature),rc(configs[0].cutoff),
      alpha(configs[0].alpha),max_translation(configs[0].max_translation),max_rotation(configs[0].max_rotation),
      shifted(configs[0].shifted),coulomb(configs[0].coulomb),algorithm(configs[0].algorithm),
      threads(configs[0].threads),members(components),partial_regrowth(partial),rng(configs[0].seed),host(configs[0].host),framework_site_count(configs[0].host_atoms) {
  const auto& c=configs[0];
  device_loop=c.sampling_mode==21||c.sampling_mode==22;
  device_cbmc=c.sampling_mode==23;
  device_seed=c.seed;
  if(device_loop&&(components!=1||!c.rigid||c.atoms>16||c.trials[0]!=1))
   throw std::invalid_argument("CUDA Dense requires one rigid K=1 species with at most 16 sites");
  auto option=[](const char* key,long fallback,long maximum){
   const char* value=std::getenv(key);
   if(!value||!*value)return fallback;
   char* end=nullptr;const long x=std::strtol(value,&end,10);
   if(end==value||*end||x<0||x>maximum)throw std::invalid_argument(std::string("invalid ")+key);
   return x;
  };
  exchange_limit=size_t(option("POREMC_EXCHANGE_LOOKAHEAD",0,256));
  use_delete_cache=option("POREMC_DELETE_CACHE",1,1)!=0;
  use_reject_bound=option("POREMC_PROVEN_REJECT",0,1)!=0;
  use_spatial=option("POREMC_SPATIAL_REJECT",0,1)!=0;
  dsf_value=std::erfc(alpha*rc)/rc;dsf_slope=std::erfc(alpha*rc)/(rc*rc)+2*alpha/std::sqrt(PI)*std::exp(-alpha*alpha*rc*rc)/rc;
  if(max_particles==0||!host||!(T>0)||!std::isfinite(T))throw std::invalid_argument("invalid FastGCMC thermodynamics/configuration");
  if(coulomb<0||coulomb>3)throw std::invalid_argument("unknown native Coulomb method");
  std::copy(c.cell,c.cell+9,H.begin());
  const double *h=H.data();Vbox=h[0]*(h[4]*h[8]-h[5]*h[7])-h[1]*(h[3]*h[8]-h[5]*h[6])+h[2]*(h[3]*h[7]-h[4]*h[6]);
  if(!(Vbox>0))throw std::invalid_argument("invalid cell");
  inv={(h[4]*h[8]-h[5]*h[7])/Vbox,(h[2]*h[7]-h[1]*h[8])/Vbox,(h[1]*h[5]-h[2]*h[4])/Vbox,(h[5]*h[6]-h[3]*h[8])/Vbox,(h[0]*h[8]-h[2]*h[6])/Vbox,(h[2]*h[3]-h[0]*h[5])/Vbox,(h[3]*h[7]-h[4]*h[6])/Vbox,(h[1]*h[6]-h[0]*h[7])/Vbox,(h[0]*h[4]-h[1]*h[3])/Vbox};
  double sum=0;for(size_t m=0;m<5;++m){probability[m]=c.move_weights[m];if(probability[m]<0||!std::isfinite(probability[m]))throw std::invalid_argument("invalid move probability");sum+=probability[m];}
  if(!(sum>0)||bool(probability[0])!=bool(probability[1]))throw std::invalid_argument("insertion and deletion weights must both be positive or both zero");
  for(auto&p:probability)p/=sum;
  molecules.reserve(components);
  for(size_t i=0;i<components;++i)molecules.emplace_back(configs[i]);
  mol=&molecules[0];
  sum=0.;
  for(size_t i=0;i<components;++i){
   const double weight=weights?weights[i]:1.;
   if(!std::isfinite(weight)||weight<=0.)throw std::invalid_argument("invalid component probability");
   sum+=weight;
   component_cdf.push_back(sum);
  }
  if(!std::isfinite(sum))throw std::invalid_argument("component probability overflow");
  for(auto& w:component_cdf)w/=sum;
  if(local)guest_cells=std::make_unique<poremc::GuestCells>(H.data(),rc,std::min(coulomb,2),alpha,shifted);
  if(coulomb>=2){
   poremc::ReciprocalConfig cfg;cfg.cell=H;cfg.alpha=alpha;cfg.threads=threads;
   cfg.half_spectrum=c.ewald_half_spectrum;cfg.k_cutoff=c.ewald_k_cutoff;
   for(int d=0;d<3;++d){cfg.kmax[d]=c.ewald_kmax[d];cfg.mesh[d]=c.pme_mesh[d];}
   cfg.method=c.reciprocal_method;cfg.backend=c.reciprocal_backend;
   cfg.pme_refresh=mesh_refresh;cfg.background=background;
   if(cfg.method!=(coulomb==3?1:0))throw std::invalid_argument("Coulomb and reciprocal method disagree");
   if(c.cuda_library)cfg.cuda_library=c.cuda_library;
   longrange=std::make_unique<poremc::EwaldState>(cfg,c.host_atoms,c.host_positions,c.host_charge);
  }
  if((c.sampling_mode>=16 && c.sampling_mode<=18)||c.sampling_mode==21){
   if(components!=1||!mol->rigid||mol->A!=1||!guest_cells||mol->has_partial_charge||
      coulomb!=0||shifted<0||shifted>1||max_particles>UINT32_MAX||adaptive_depth||partial||
      mol->K[0]!=1||probability[0]<=0.||probability[3]!=0.||probability[4]!=0.||
      lj_prefix||electrostatic_path||(c.host_grid_cache&&*c.host_grid_cache))
    throw std::invalid_argument("dense requires one neutral rigid LJ site, incremental guests, K=1, exchange and optional translation");
   root_bias=c.grid_root_bias;
   if(c.sampling_mode!=18&&!device_loop)
    dense=std::make_unique<DenseLJ>(H,inv,poremc::host_grid_sites(host),mol->sigma[0],
                                  mol->epsilon[0],shifted!=0,c.sampling_mode==17);
   // Use the same host query during setup for identical eligibility masks.
   cavity=std::make_unique<DenseCavity>(H,inv,mol->sigma[0],T,root_bias,[&](V p){
    double xyz[3]{p.x,p.y,p.z},energy;
    if(poremc_query_energy(mol->host_query.get(),1,xyz,&energy))throw std::runtime_error(poremc_last_error());
    return energy;
   });
   return;
  }
  // The proposal bit is independent of the target / acceptance rule. Existing ABI values 0..3 are unchanged.
  dense_ewald=c.sampling_mode==19||c.sampling_mode==20||c.sampling_mode==22||device_cbmc;
  if(dense_ewald){
   if(coulomb!=2||c.reciprocal_method||c.reciprocal_backend!=(device_cbmc?4:0)||!guest_cells||
      adaptive_depth||partial||max_particles>UINT32_MAX)
    throw std::invalid_argument("dense-ewald requires incremental direct Ewald with a regular grid");
   for(size_t i=0;i<components;++i){
    const auto& m=molecules[i];
    if(configs[i].sampling_mode!=c.sampling_mode||!m.rigid||std::abs(std::accumulate(m.charge.begin(),m.charge.end(),0.))>1.e-10||
       *std::max_element(m.sigma.begin(),m.sigma.end())<=0.)
     throw std::invalid_argument("dense-ewald requires neutral rigid species with positive LJ diameter");
   }
   if(c.sampling_mode==20&&components==1&&mol->A>=2&&mol->A<=4&&mol->K[0]==1&&
      shifted!=2&&alpha*rc<=6.&&framework_site_count<=8192)
    ewald_real=std::make_unique<DenseEwaldReal>(H,inv,poremc::host_grid_sites(host),*mol,alpha,shifted!=0,T);
  }else if(c.sampling_mode<0||c.sampling_mode>11)throw std::invalid_argument("unknown sampling mode");
  const int mode=dense_ewald?1:c.sampling_mode & 3;
  factorized_rigid=!dense_ewald&&(c.sampling_mode & 4)!=0;
  host_pose=(c.sampling_mode & 8)!=0;
  if(host_pose&&mode!=1&&mode!=2)throw std::invalid_argument("host-pose requires delayed or reference-mh");
  reference_cbmc=mode!=0;
  gridfree=mode==3;
  delayed_acceptance=mode==1||gridfree;
  std::array<int,3> reciprocal_grid_mesh{c.host_grid_mesh[0],c.host_grid_mesh[1],c.host_grid_mesh[2]};
  if(adaptive_depth){
   if(!reference_cbmc||gridfree||c.reciprocal_method!=0||c.reciprocal_backend!=0||
      !(c.host_grid_cap>0.)||lj_prefix||electrostatic_path)
    throw std::invalid_argument("adaptive host grid requires CPU grid CBMC and a positive reference cap");
   if(adaptive_depth<1||adaptive_depth>6||!std::isfinite(adaptive_tolerance)||adaptive_tolerance<=0.||
      !std::isfinite(adaptive_repulsion)||adaptive_repulsion<=0.)
    throw std::invalid_argument("invalid adaptive host grid configuration");
   constexpr int finest_limit=16777216;
   const int scale=1<<adaptive_depth;
   int node_count=1;
   for(auto& m:reciprocal_grid_mesh){
    if(m<4||m>finest_limit/node_count/scale)
     throw std::invalid_argument("adaptive host grid exceeds the finest-grid node limit");
    m*=scale;
    node_count*=m;
   }
  }
  if(gridfree){
   if(c.reciprocal_method!=0||c.reciprocal_backend!=0||c.grid_root_bias!=0.||
      (c.host_grid_cache&&*c.host_grid_cache)||(lj_prefix&&*lj_prefix)||(electrostatic_path&&*electrostatic_path))
    throw std::invalid_argument("delayed-direct requires a CPU direct target, uniform root and no grid caches");
   for(size_t i=1;i<components;++i)if(configs[i].sampling_mode!=c.sampling_mode)
    throw std::invalid_argument("all species must share delayed-direct");
   initialize_near_host();
  }
  root_bias=c.grid_root_bias;
  const bool hybrid_symmetry=adaptive_hybrid&&option("POREMC_HOST_GRID_SYMMETRY",1,1);
  poremc::HostGridOrbitPlan orbit_plan;
  std::vector<double> adaptive_reciprocal;
  bool orbits_checked=false;
  auto symmetry=[&]() -> poremc::HostGridOrbitPlan {
   if(!orbits_checked){
    if(option("POREMC_HOST_GRID_SYMMETRY",1,1)){
     const std::array<int,3> mesh{c.host_grid_mesh[0],c.host_grid_mesh[1],c.host_grid_mesh[2]};
     orbit_plan=poremc::host_grid_orbits(H,mesh,poremc::host_grid_sites(host));
    }
    orbits_checked=true;
   }
   return orbit_plan;
  };
  if(reference_cbmc&&!gridfree)for(size_t i=0;i<components;++i){
   const auto& input=configs[i];
   auto& plan=molecules[i];
   mol=&plan;
   if(adaptive_depth&&input.host_grid_cache&&*input.host_grid_cache)
    throw std::invalid_argument("adaptive host grid uses an in-memory reference field");
   poremc::HostGridConfig gc;gc.cell=H;gc.threads=threads;gc.surrogate_cap=c.host_grid_cap;
   gc.temperature=T;gc.steep_interpolation=c.host_grid_steep;
   gc.adaptive_tolerance_K=adaptive_tolerance;gc.adaptive_max_depth=adaptive_depth;
   gc.adaptive_repulsion_kBT=adaptive_repulsion;
   gc.adaptive_hybrid=adaptive_hybrid;gc.adaptive_symmetry=hybrid_symmetry;
   for(int d=0;d<3;++d)gc.mesh[d]=c.host_grid_mesh[d];
   if(input.host_grid_cache)gc.cache_path=input.host_grid_cache;
   if(input.host_grid_key)gc.cache_key=input.host_grid_key;
   if(lj_prefix)gc.lj_prefix=lj_prefix;
   if(electrostatic_path)gc.electrostatic_path=electrostatic_path;
   poremc::HostReciprocalGridBuilder build;
   poremc::HostReciprocalEnergy exact;
   if(longrange){
    if(adaptive_depth){
     build=[this,&adaptive_reciprocal,reciprocal_grid_mesh](){
      if(adaptive_reciprocal.empty())adaptive_reciprocal=longrange->host_potential_grid(reciprocal_grid_mesh);
      return adaptive_reciprocal;
     };
    }else build=[this,gc](){return longrange->host_potential_grid(gc.mesh);};
    exact=[this](size_t n,const double*x,const double*q){return longrange->host_insertion_energy(n,x,q);};
   }
   plan.host_grid=std::make_unique<poremc::HostGrid>(gc,host,plan.A,plan.sigma.data(),plan.epsilon.data(),plan.charge.data(),build,exact,symmetry);
   bool guided=host_pose&&build_pose_guide(plan);
   if(dense_ewald){
    const V center=centroid(plan.body.data(),plan.A);
    for(size_t j=0;j<plan.A;++j)plan.centered_body.push_back(sub(get(plan.body,j),center));
    // A collapsed probe estimates free volume only. All actual poses use the
    // complete molecular geometry in both acceptance stages.
    plan.cavity_diameter=*std::max_element(plan.sigma.begin(),plan.sigma.end())*(plan.A>1?1.15:1.);
    plan.ewald_cavity=std::make_unique<DenseCavity>(H,inv,plan.cavity_diameter,T,root_bias,[&](V pos){
     const double xyz[]{pos.x,pos.y,pos.z};
     double energy=0.;
     for(size_t j=0;j<plan.A;++j)energy+=plan.host_grid->site_energy(j,xyz);
     return energy;
    });
   }else if(root_bias>0&&!guided)build_grid_root(plan,root_bias);
  }
  mol=&molecules[0];
 }
 // Evaluate a short, unshifted analytic LJ potential on the actual host sites.
 // The omitted shell is approximated by its uniform-density integral per
 // guest site. Its state-independent bias per species is corrected in stage 2.
 void initialize_near_host(){
  const auto h=poremc::host_grid_sites(host);
  near_cutoff=std::min(rc,6.);
  std::vector<double> x(3*h.count),e(h.count),zero(h.count,0.);
  for(size_t i=0;i<h.count;++i){
   put(x,i,row({h.x[i],h.y[i],h.z[i]},H));e[i]=h.sqrt_epsilon[i]*h.sqrt_epsilon[i];
  }
  near_host.reset(poremc_environment_create(h.count,x.data(),h.sigma,e.data(),zero.data(),
                          H.data(),near_cutoff,0,0.,0,2,threads));
  if(!near_host)throw std::runtime_error(poremc_last_error());
  double d3=std::pow(near_cutoff,-3)-std::pow(rc,-3),d9=std::pow(near_cutoff,-9)-std::pow(rc,-9);
  for(auto& m:molecules){
   auto bind=[&](size_t i,size_t n){
    Env b(poremc_query_create(near_host.get(),n,m.sigma.data()+i,m.epsilon.data()+i,m.charge.data()+i),poremc_query_destroy);
    if(!b)throw std::runtime_error(poremc_last_error());
    return b;
   };
   m.near_host_query=bind(0,m.A);
   for(size_t i=0;i<m.A;++i){
    m.near_sites.push_back(bind(i,1));
    double v=0.;
    for(size_t j=0;j<h.count;++j){
     const double s6=std::pow(.5*(m.sigma[i]+h.sigma[j]),6);
     v+=std::sqrt(m.epsilon[i])*h.sqrt_epsilon[j]*s6*(s6*d9/9.-d3/3.);
    }
    m.host_lj_tail.push_back(v*(16.*PI/Vbox));m.molecule_lj_tail+=m.host_lj_tail.back();
   }
  }
 }
 void near_energy(size_t batches,size_t atoms,size_t first,const double* xyz,double* out) const {
  const bool whole=atoms==mol->A;
  void* query=whole?mol->near_host_query.get():mol->near_sites[first].get();
  if(poremc_query_energy(query,batches,xyz,out))throw std::runtime_error(poremc_last_error());
  const double tail=whole?mol->molecule_lj_tail:mol->host_lj_tail[first];
  for(size_t b=0;b<batches;++b)out[b]+=tail;
 }
 void build_grid_root(MoleculePlan& plan,double bias){
  if(!(bias>0&&bias<1))throw std::invalid_argument("grid_root_bias must be in [0,1)");
  auto m=plan.host_grid->config().mesh;size_t n=size_t(m[0])*m[1]*m[2];
  std::vector<double> xyz(3*n),u(n),p(n);size_t k=0;
  for(int i=0;i<m[0];++i)for(int j=0;j<m[1];++j)for(int l=0;l<m[2];++l){
   put(xyz,k++,row({(i+.5)/m[0],(j+.5)/m[1],(l+.5)/m[2]},H));
  }
  plan.host_grid->batch_energy(n,1,xyz.data(),0,u.data());
  double minimum=*std::min_element(u.begin(),u.end()),sum=0;
  for(size_t i=0;i<n;++i){p[i]=std::exp(-(u[i]-minimum)/T);sum+=p[i];}
  if(!(sum>0)||!std::isfinite(sum))throw std::runtime_error("invalid host-grid root proposal");
  for(double&v:p)v=(1-bias)/n+bias*v/sum;
  set_root(plan,m[0],m[1],m[2],p.data());
 }
 double uniform(){return std::generate_canonical<double,53>(rng);}
 void set_root(MoleculePlan& plan,int nx,int ny,int nz,const double*p) {
  if(cavity||dense_ewald)throw std::invalid_argument("dense uses a dynamic root proposal");
  if(!plan.pose_cdf.empty())throw std::invalid_argument("host-pose already supplies the joint spatial and angular proposal");
  if(gridfree)throw std::invalid_argument("delayed-direct uses a uniform root proposal");
  if(steps!=0)throw std::invalid_argument("root proposal must be fixed before production");
  invalidate_exchange();
  if(nx<1||ny<1||nz<1)throw std::invalid_argument("invalid proposal grid");
  size_t n=size_t(nx)*ny*nz;plan.root_shape={nx,ny,nz};plan.root_probability.assign(p,p+n);
  double total=0;for(double v:plan.root_probability){if(!(v>0)||!std::isfinite(v))throw std::invalid_argument("proposal must have full finite support");total+=v;}
  if(!std::isfinite(total))throw std::invalid_argument("proposal overflow");
  for(double&v:plan.root_probability)v/=total;
  std::vector<double> scaled(n);std::vector<size_t> small,large;plan.root_alias.resize(n);plan.root_threshold.assign(n,1.);
  for(size_t i=0;i<n;++i){scaled[i]=plan.root_probability[i]*n;plan.root_alias[i]=i;(scaled[i]<1?small:large).push_back(i);}
  while(!small.empty()&&!large.empty()){
   size_t a=small.back(),b=large.back();small.pop_back();large.pop_back();plan.root_threshold[a]=scaled[a];plan.root_alias[a]=b;scaled[b]-=1-scaled[a];(scaled[b]<1?small:large).push_back(b);
  }
 }
 V root_position(){
  if(mol->root_probability.empty())return row({uniform(),uniform(),uniform()},H);
  double u=uniform()*mol->root_probability.size();size_t i=std::min(mol->root_probability.size()-1,size_t(u));
  size_t k=u-i<mol->root_threshold[i]?i:mol->root_alias[i];
  int iz=k%mol->root_shape[2],iy=(k/mol->root_shape[2])%mol->root_shape[1],ix=k/(size_t(mol->root_shape[2])*mol->root_shape[1]);
  return row({(ix+uniform())/mol->root_shape[0],(iy+uniform())/mol->root_shape[1],(iz+uniform())/mol->root_shape[2]},H);
 }
 double root_logq(V x)const{
  if(mol->root_probability.empty())return 0.;V f=row(x,inv);double v[3]={f.x,f.y,f.z};int key[3];
  for(int d=0;d<3;++d){v[d]-=std::floor(v[d]);key[d]=std::min(mol->root_shape[d]-1,int(v[d]*mol->root_shape[d]));}
  size_t k=(size_t(key[0])*mol->root_shape[1]+key[1])*mol->root_shape[2]+key[2];return std::log(mol->root_probability.size()*mol->root_probability[k]);
 }
 static constexpr int pose_n=16,pose_z=4,pose_phi=8;
 static constexpr size_t pose_angles=pose_z*pose_phi,pose_bins=pose_n*pose_n*pose_n*pose_angles;
 double pose_fraction()const{return root_bias>0?root_bias:.60;}
 static V transverse(V d){return unit(cross(std::abs(d.z)<.8?V{0,0,1}:V{0,1,0},d));}
 static V axial_direction(double z,double phi){
  const double xy=std::sqrt(std::max(0.,(1.-z)*(1.+z)));
  return {xy*std::cos(phi),xy*std::sin(phi),z};
 }
 static void make_axial_pose(const MoleculePlan& plan,V root,V axis,double roll,double* xyz){
  V e{},f{};
  if(plan.needs_roll){
   const V u=transverse(axis),v=cross(axis,u);const double c=std::cos(roll),s=std::sin(roll);
   e=add(mul(u,c),mul(v,s));f=sub(mul(v,c),mul(u,s));
  }
  for(size_t i=0;i<plan.A;++i){
   const V body=plan.axial_body[i];V delta=mul(axis,body.z);
   if(plan.needs_roll)delta=add(delta,add(mul(e,body.x),mul(f,body.y)));
   const V x=add(root,delta);xyz[3*i]=x.x;xyz[3*i+1]=x.y;xyz[3*i+2]=x.z;
  }
 }
 bool build_pose_guide(MoleculePlan& plan){
  if(!plan.rigid||plan.A<2)return false;
  const V origin=get(plan.body,0);double far=0.;
  for(size_t i=1;i<plan.A;++i){
   double ds=norm(sub(get(plan.body,i),origin));
   if(ds>far){far=ds;plan.axis_endpoint=i;}
  }
  if(!(far>1e-12))return false;
  const V axis=mul(sub(get(plan.body,plan.axis_endpoint),origin),1./far);
  const V u=transverse(axis),v=cross(axis,u);
  plan.axial_body.resize(plan.A);
  for(size_t i=0;i<plan.A;++i){
   const V delta=sub(get(plan.body,i),origin);V local={dot(delta,u),dot(delta,v),dot(delta,axis)};
   if(std::hypot(local.x,local.y)>1e-12*far){plan.axial_body.clear();return false;}
   if(i==plan.axis_endpoint)local={0,0,far};
   if(local.x!=0.||local.y!=0.)plan.needs_roll=true;
   plan.axial_body[i]=local;
  }
  std::array<V,pose_angles> angles;
  for(int z=0;z<pose_z;++z)for(int p=0;p<pose_phi;++p)
   angles[z*pose_phi+p]=axial_direction(-1.+2.*(z+.5)/pose_z,2.*PI*(p+.5)/pose_phi);
  std::vector<double> xyz(3*plan.A*pose_angles),energy(pose_bins);
  for(int i=0;i<pose_n;++i)for(int j=0;j<pose_n;++j)for(int k=0;k<pose_n;++k){
   const V at=row({(i+.5)/pose_n,(j+.5)/pose_n,(k+.5)/pose_n},H);
   for(size_t b=0;b<pose_angles;++b)make_axial_pose(plan,at,angles[b],0.,xyz.data()+3*plan.A*b);
   const size_t first=((size_t(i)*pose_n+j)*pose_n+k)*pose_angles;
   plan.host_grid->batch_energy(pose_angles,plan.A,xyz.data(),0,energy.data()+first);
  }
  for(double x:energy)if(std::isnan(x)||x==-std::numeric_limits<double>::infinity())
   throw std::runtime_error("invalid host energy at a pose-table center");
  const double low=*std::min_element(energy.begin(),energy.end());
  const double bias=pose_fraction();long double total=0.,cdf=0.;
  // If every center is excluded, the guides have no information. Use the uniform law.
  for(double& x:energy){x=std::isfinite(low)?std::exp(-(x-low)/T):1.;total+=x;}
  plan.pose_cdf.resize(pose_bins);plan.pose_log_density.resize(pose_bins);
  double previous=0.;
  for(size_t b=0;b<pose_bins;++b){
   cdf+=energy[b]/total;
   const double next=b+1==pose_bins?1.:static_cast<double>(cdf);
   // Sample the uniform component separately so that inaccessible table centers and even
   // guide fractions next to 1 retain true uniform support despite CDF roundoff.
   plan.pose_cdf[b]=std::clamp(next,previous,1.);
   plan.pose_log_density[b]=std::log((1.-bias)+bias*pose_bins*(plan.pose_cdf[b]-previous));
   previous=plan.pose_cdf[b];
  }
  return true;
 }
 static int frac_bin(double x,int n){
  x-=std::floor(x);return std::clamp(int(x*n),0,n-1);
 }
 double pose_logq(const double* xyz)const{
  const V first={xyz[0],xyz[1],xyz[2]};const size_t k=3*mol->axis_endpoint;
  const V d=unit(sub({xyz[k],xyz[k+1],xyz[k+2]},first)),f=row(first,inv);
  const int iz=std::clamp(int(.5*(std::clamp(d.z,-1.,1.)+1.)*pose_z),0,pose_z-1);
  const double az=std::atan2(d.y,d.x)/(2.*PI);const int ip=frac_bin(az,pose_phi);
  size_t n=(size_t(frac_bin(f.x,pose_n))*pose_n+frac_bin(f.y,pose_n))*pose_n+frac_bin(f.z,pose_n);
  return mol->pose_log_density[(n*pose_z+iz)*pose_phi+ip];
 }
 std::vector<double> propose_host_pose(){
  const auto& cdf=mol->pose_cdf;size_t b;
  if(uniform()<pose_fraction())b=std::upper_bound(cdf.begin(),cdf.end(),uniform())-cdf.begin();
  else b=std::min(pose_bins-1,size_t(uniform()*pose_bins));
  const int p=b%pose_phi;b/=pose_phi;const int z=b%pose_z;b/=pose_z;
  const int k=b%pose_n;b/=pose_n;const int j=b%pose_n,i=int(b/pose_n);
  const V root=row({(i+uniform())/pose_n,(j+uniform())/pose_n,(k+uniform())/pose_n},H);
  // Normalize volume by V and solid angle by 4*pi: every joint bin has measure 1/pose_bins.
  const double ct=-1.+2.*(z+uniform())/pose_z,phi=2.*PI*(p+uniform())/pose_phi;
  const V axis=axial_direction(ct,phi);std::vector<double> x(3*mol->A);
  make_axial_pose(*mol,root,axis,mol->needs_roll?2.*PI*uniform():0.,x.data());return x;
 }
 void* cached_environment(size_t exclude=std::numeric_limits<size_t>::max()){
  excluded_particle=exclude;
  if(guest_cells){++guest_reuses;return nullptr;}
  if(guest_dirty || !guest_cache){
   guest_cache=environment();
   guest_offsets.assign(1,0);
   for(size_t type:particle_type)guest_offsets.push_back(guest_offsets.back()+molecules[type].A);
   guest_dirty=false;
   ++guest_builds;
  }
  else ++guest_reuses;
  excluded_site_begin=excluded_site_end=0;
  if(exclude<particles.size()){
   excluded_site_begin=guest_offsets[exclude];
   excluded_site_end=guest_offsets[exclude+1];
  }
  return guest_cache.get();
 }

 double normal(){double u=std::max(uniform(),std::numeric_limits<double>::min());return std::sqrt(-2*std::log(u))*std::cos(2*PI*uniform());}
 V direction(){double c=2*uniform()-1,p=2*PI*uniform(),s=std::sqrt(std::max(0.,1-c*c));return {s*std::cos(p),s*std::sin(p),c};}
 std::array<double,9> rotation(){double w=normal(),x=normal(),y=normal(),zz=normal(),n=std::sqrt(w*w+x*x+y*y+zz*zz);w/=n;x/=n;y/=n;zz/=n;return {1-2*(y*y+zz*zz),2*(x*y-w*zz),2*(x*zz+w*y),2*(x*y+w*zz),1-2*(x*x+zz*zz),2*(y*zz-w*x),2*(x*zz-w*y),2*(y*zz+w*x),1-2*(x*x+y*y)};}
 V apply_rotation(V x,const std::array<double,9>&r){return {r[0]*x.x+r[1]*x.y+r[2]*x.z,r[3]*x.x+r[4]*x.y+r[5]*x.z,r[6]*x.x+r[7]*x.y+r[8]*x.z};}
 void wrap(std::vector<double>& x){V f=row(get(x,0),inv);V d=row({std::floor(f.x),std::floor(f.y),std::floor(f.z)},H);for(size_t i=0;i<mol->A;++i)put(x,i,sub(get(x,i),d));}
 std::vector<double> propose_rigid(){V root=root_position();if(mol->A==1)return {root.x,root.y,root.z};auto rot=rotation();V origin=mol->root_probability.empty()?V{0,0,0}:apply_rotation(get(mol->body,0),rot);std::vector<double>x(3*mol->A);for(size_t i=0;i<mol->A;++i)put(x,i,add(sub(apply_rotation(get(mol->body,i),rot),origin),root));return x;}
 V propose(const std::vector<double>& prefix,size_t i){
  if(i==0)return root_position();
  double r=mol->bond[i];if(mol->brange[2*i+1]>mol->brange[2*i]){double lo=mol->brange[2*i],hi=mol->brange[2*i+1];r=std::cbrt(lo*lo*lo+uniform()*(hi*hi*hi-lo*lo*lo));}
  V p=get(prefix,mol->parent[i]);if(mol->aref[i]<0)return add(p,mul(direction(),r));
  V e1=unit(sub(get(prefix,mol->aref[i]),p));
  V v=mol->dref[i]>=0?sub(get(prefix,mol->dref[i]),get(prefix,mol->aref[i])):(std::fabs(e1.x)<=std::fabs(e1.y)&&std::fabs(e1.x)<=std::fabs(e1.z)?V{1,0,0}:(std::fabs(e1.y)<=std::fabs(e1.z)?V{0,1,0}:V{0,0,1}));
  V e2=sub(v,mul(e1,dot(v,e1)));
  if(norm(e2)<1e-12){v=std::fabs(e1.x)<=std::fabs(e1.y)&&std::fabs(e1.x)<=std::fabs(e1.z)?V{1,0,0}:(std::fabs(e1.y)<=std::fabs(e1.z)?V{0,1,0}:V{0,0,1});e2=sub(v,mul(e1,dot(v,e1)));}
  e2=unit(e2);V e3=cross(e1,e2);double cosine=std::cos(mol->angle[i]);
  if(mol->arange[2*i+1]>mol->arange[2*i])cosine=std::cos(mol->arange[2*i+1])+uniform()*(std::cos(mol->arange[2*i])-std::cos(mol->arange[2*i+1]));
  double phi=2*PI*uniform()-PI,sine=std::sqrt(std::max(0.,1-cosine*cosine));
  return add(p,mul(add(mul(e1,cosine),mul(add(mul(e2,std::cos(phi)),mul(e3,std::sin(phi))),sine)),r));
 }
 void propose_batch(const std::vector<double>&prefix,size_t i,const std::vector<double>*old,std::vector<double>&trial){
  trial.resize(3*mol->K[i]);size_t begin=0;if(old){put(trial,0,get(*old,i));begin=1;}
  V origin{0,0,0},e1{0,0,0},e2{0,0,0},e3{0,0,0};
  if(i){origin=get(prefix,mol->parent[i]);if(mol->aref[i]>=0){
   e1=unit(sub(get(prefix,mol->aref[i]),origin));
   V v=mol->dref[i]>=0?sub(get(prefix,mol->dref[i]),get(prefix,mol->aref[i])):(std::fabs(e1.x)<=std::fabs(e1.y)&&std::fabs(e1.x)<=std::fabs(e1.z)?V{1,0,0}:(std::fabs(e1.y)<=std::fabs(e1.z)?V{0,1,0}:V{0,0,1}));
   e2=sub(v,mul(e1,dot(v,e1)));if(norm(e2)<1e-12){v=std::fabs(e1.x)<=std::fabs(e1.y)&&std::fabs(e1.x)<=std::fabs(e1.z)?V{1,0,0}:(std::fabs(e1.y)<=std::fabs(e1.z)?V{0,1,0}:V{0,0,1});e2=sub(v,mul(e1,dot(v,e1)));}
   e2=unit(e2);e3=cross(e1,e2);
  }}
  for(size_t j=begin;j<size_t(mol->K[i]);++j){
   if(i==0){put(trial,j,root_position());continue;}
   double r=mol->bond[i];if(mol->brange[2*i+1]>mol->brange[2*i])r=std::cbrt(mol->bond_cube_lo[i]+uniform()*mol->bond_cube_span[i]);
   if(mol->aref[i]<0){put(trial,j,add(origin,mul(direction(),r)));continue;}
   double cosine=mol->angle_cos[i];if(mol->arange[2*i+1]>mol->arange[2*i])cosine=mol->angle_cos_lo[i]+uniform()*mol->angle_cos_span[i];
   double phi=2*PI*uniform()-PI,sine=std::sqrt(std::max(0.,1-cosine*cosine));
   put(trial,j,add(origin,mul(add(mul(e1,cosine),mul(add(mul(e2,std::cos(phi)),mul(e3,std::sin(phi))),sine)),r)));
  }
 }
 Env environment(size_t exclude=std::numeric_limits<size_t>::max(),size_t limit=std::numeric_limits<size_t>::max()){
  std::vector<double>p,s,e,q;
  const size_t used=std::min(particles.size(),limit);
  size_t sites=0;
  for(size_t i=0;i<used;++i)if(i!=exclude)sites+=molecules[particle_type[i]].A;
  p.reserve(sites*3);s.reserve(sites);e.reserve(sites);q.reserve(sites);
  for(size_t i=0;i<used;++i)if(i!=exclude){
   const auto& g=molecules[particle_type[i]];
   p.insert(p.end(),particles[i].begin(),particles[i].end());
   s.insert(s.end(),g.sigma.begin(),g.sigma.end());
   e.insert(e.end(),g.epsilon.begin(),g.epsilon.end());
   q.insert(q.end(),g.charge.begin(),g.charge.end());
  }
  void* handle=poremc_environment_create(s.size(),p.data(),s.data(),e.data(),q.data(),H.data(),rc,std::min(coulomb,2),alpha,shifted,algorithm==2?1:algorithm,threads);
  if(!handle)throw std::runtime_error(poremc_last_error());return Env(handle,poremc_environment_destroy);
 }
 bool use_cuda_short_range(size_t batches) const {
  return short_range_cuda && !device_loop && batches>=short_range_min_batch;
 }
 void mark_cuda_guests(size_t first,size_t end){
  if(short_range_cuda){cuda_dirty_first=std::min(cuda_dirty_first,first);cuda_dirty_end=std::max(cuda_dirty_end,end);}
 }
 void upload_cuda_guests(){
  constexpr size_t clean=std::numeric_limits<size_t>::max();
  if(cuda_dirty_first==clean)return;
  const size_t first=std::min(cuda_dirty_first,particles.size());
  const size_t end=std::min(cuda_dirty_end,particles.size());
  short_range_guest_offsets.resize(particles.size()+1);
  const size_t begin_site=short_range_guest_offsets[first];
  size_t end_site=begin_site;
  for(size_t i=first;i<end;++i){
   end_site+=molecules[particle_type[i]].A;
   short_range_guest_offsets[i+1]=end_site;
  }
  if(end==particles.size())short_range_guest_sites.resize(end_site);
  size_t at=begin_site;
  for(size_t i=first;i<end;++i){
   const auto& plan=molecules[particle_type[i]];
   for(size_t a=0;a<plan.A;++a){
    const auto f=row(get(particles[i],a),inv);
    short_range_guest_sites[at++]={{f.x-std::floor(f.x),f.y-std::floor(f.y),f.z-std::floor(f.z)},
                                  plan.sigma[a],std::sqrt(plan.epsilon[a]),plan.charge[a]};
   }
  }
  size_t uploaded=0;
  if(poremc_short_cuda_update_guests(short_range_cuda.get(),short_range_guest_sites.size(),
                                    short_range_guest_sites.data(),begin_site,end_site,&uploaded))
   throw std::runtime_error(poremc_last_error());
  cuda_dirty_first=clean;cuda_dirty_end=0;
  ++cuda_guest_uploads;
  cuda_guest_upload_bytes+=uploaded*sizeof(PoreMCCudaPairSite);
 }
 void cuda_guest_span(int parts,size_t& begin,size_t& end){
  begin=end=0;
  if(parts&POREMC_PAIR_GUESTS){
   upload_cuda_guests();
   if(excluded_particle<particles.size()){
    begin=short_range_guest_offsets[excluded_particle];
    end=short_range_guest_offsets[excluded_particle+1];
   }
  }
 }
 void cuda_pairs(size_t batches,size_t atoms,const double* positions,
                 const double* sigma,const double* epsilon,const double* charge,int parts,double* out,bool grid=false){
  size_t begin,end;cuda_guest_span(parts,begin,end);
  const int status=grid?poremc_short_cuda_grid_energy(short_range_cuda.get(),mol->cuda_grid,size_t(sigma-mol->sigma.data()),
                      batches,atoms,positions,sigma,epsilon,charge,begin,end,parts,out):
                      poremc_short_cuda_energy(short_range_cuda.get(),batches,atoms,positions,sigma,epsilon,charge,begin,end,parts,out);
  if(status)
   throw std::runtime_error(poremc_last_error());
  if(grid){++cuda_grid_batches;cuda_grid_site_lookups+=batches*atoms;}
  if(parts&POREMC_PAIR_FRAMEWORK)++cuda_framework_batches;
  if(parts&POREMC_PAIR_GUESTS)++cuda_guest_batches;
 }
 void external(void* env,const double* positions,size_t batches,size_t atoms,const double*s,const double*e,const double*q,std::vector<double>&out,bool reference=false){
  out.resize(batches);
  const bool grid=reference&&mol->host_grid;
  // Arbitrary partial environments (energy reconstruction) keep their own
  // CPU path. The device snapshot mirrors the complete accepted guest state.
  const bool gpu=use_cuda_short_range(batches)&&(!env||env==guest_cache.get());
  if(gpu&&grid&&mol->cuda_grid!=std::numeric_limits<size_t>::max()&&
     (!particles.empty()||batches>=(63/atoms+1))){
   const int sides=particles.empty()?0:POREMC_PAIR_GUESTS;
   cuda_pairs(batches,atoms,positions,s,e,q,sides,out.data(),true);
   return;
  }
  if(gpu&&!grid&&(framework_site_count||!particles.empty())){
   const int sides=(framework_site_count?POREMC_PAIR_FRAMEWORK:0)
                   | (particles.empty()?0:POREMC_PAIR_GUESTS);
   cuda_pairs(batches,atoms,positions,s,e,q,sides,out.data());
   return;
  }
  void* binding=atoms==mol->A?mol->host_query.get():mol->host_sites[size_t(s-mol->sigma.data())].get();
  if(reference&&gridfree)near_energy(batches,atoms,size_t(s-mol->sigma.data()),positions,out.data());
  else if(grid)mol->host_grid->batch_energy(batches,atoms,positions,size_t(s-mol->sigma.data()),out.data());
  else if(poremc_query_energy(binding,batches,positions,out.data()))throw std::runtime_error(poremc_last_error());
  scratch_other.resize(batches);auto&other=scratch_other;
  if(gpu&&!particles.empty()){
   cuda_pairs(batches,atoms,positions,s,e,q,POREMC_PAIR_GUESTS,other.data());
  }else if(!env){
   const size_t end=excluded_particle<particles.size()?excluded_particle+1:excluded_particle;
   guest_cells->batch(batches,atoms,positions,s,e,q,excluded_particle,end,other.data());
  }else{
   const bool current=env==guest_cache.get();
   if(poremc_environment_energy_excluding(env,batches,atoms,positions,s,e,q,
       current?excluded_site_begin:0,current?excluded_site_end:0,other.data()))
    throw std::runtime_error(poremc_last_error());
  }
  for(size_t b=0;b<batches;++b)out[b]+=other[b];
 }
 double internal(const std::vector<double>&prefix,V x,size_t i,bool reference=false){
  if(mol->rigid&&!longrange)return 0.;double u=0.;
  for(size_t j=0;j<i;++j){double r=norm(sub(x,get(prefix,j)));bool ex=mol->rigid||mol->excluded[i*mol->A+j];double lj=ex?0.:(mol->graph[i*mol->A+j]==3?mol->scale14lj:1.);double cq=ex?0.:(mol->graph[i*mol->A+j]==3?mol->scale14q:1.);
   if(r<rc){double s=.5*(mol->sigma[i]+mol->sigma[j]),e=std::sqrt(mol->epsilon[i]*mol->epsilon[j]);
    if(lj&&s&&e){
     if(r<=1e-12)return std::numeric_limits<double>::infinity();
     const double t6=std::pow(s/r,6);
     double v=4*e*t6*(t6-1);
     if(shifted){
      const double c6=std::pow(s/rc,6);
      v-=4*e*c6*(c6-1);
      if(shifted==2)v-=24*e*c6*(1-2*c6)*(r-rc)/rc;
     }
     u+=lj*v;
    }
    double qq=mol->charge[i]*mol->charge[j];if(coulomb==1&&cq&&qq){if(r<=1e-12)return std::numeric_limits<double>::infinity();u+=cq*CK*qq*(std::erfc(alpha*r)/r-dsf_value+dsf_slope*(r-rc));}
   }
   if(longrange&&mol->charge[i]*mol->charge[j]!=0.){
    // Ewald includes every mol->charge in reciprocal space. Remove the *bare*
    // primary interaction for exclusions / 1-4 scaling, retaining images.
    // Molecular coordinates are unwrapped, never minimum-imaged here.
    double radial=0.;
    if(r<=1e-12){if(cq!=0.)return std::numeric_limits<double>::infinity();radial=reference?0.:-2*alpha/std::sqrt(PI);}
    else if(r<rc)radial=reference?cq/r:(cq==0.?-std::erf(alpha*r):std::erfc(alpha*r)-(1-cq))/r;
    else radial=reference?(std::erf(alpha*r)-(1-cq))/r:-(1-cq)/r;
    u+=CK*mol->charge[i]*mol->charge[j]*radial;
   }
  }
  if(mol->rigid)return u;
  if(i){double r=norm(sub(x,get(prefix,mol->parent[i])));u+=.5*mol->bk[i]*(r-mol->bond[i])*(r-mol->bond[i]);if(mol->aref[i]>=0&&mol->ak[i]){V a=sub(x,get(prefix,mol->parent[i])),b=sub(get(prefix,mol->aref[i]),get(prefix,mol->parent[i]));double co=std::clamp(dot(a,b)/(norm(a)*norm(b)),-1.,1.);double delta=std::acos(co)-mol->angle[i];u+=.5*mol->ak[i]*delta*delta;}}
  for(size_t t:mol->torsions_at[i]){V p[4];for(size_t k=0;k<4;++k)p[k]=mol->tidx[4*t+k]==static_cast<int>(i)?x:get(prefix,mol->tidx[4*t+k]);V b0=sub(p[0],p[1]),b1=unit(sub(p[2],p[1])),b2=sub(p[3],p[2]);V v=sub(b0,mul(b1,dot(b0,b1))),w=sub(b2,mul(b1,dot(b2,b1)));double phi=std::atan2(dot(cross(b1,v),w),dot(v,w));u+=mol->tk[t]*(1+std::cos(mol->tn[t]*phi-mol->tp[t]));}
  return u;
 }
 const poremc::ChargeContribution* excluded_charge(void*env)const{
  return longrange&&(!env||env==guest_cache.get())&&excluded_particle<particle_charge.size()?&particle_charge[excluded_particle]:nullptr;
 }
 void reciprocal_batch(void*env,size_t batches,size_t atoms,const double*xyz,const double*q,
                       const poremc::ChargeContribution*prefix,std::vector<double>&energies){
  if(!longrange)return;
  scratch_reciprocal.resize(batches);
  longrange->batch_insertion(batches,atoms,xyz,q,excluded_charge(env),prefix,scratch_reciprocal.data());
  for(size_t b=0;b<batches;++b)energies[b]+=scratch_reciprocal[b];
 }
 void site_energies(void* env,const std::vector<double>&prefix,size_t i,const std::vector<double>&trial,
                    std::vector<double>&energies,const poremc::ChargeContribution*prefix_charge=nullptr,bool reference=false){
  size_t B=trial.size()/3;external(env,trial.data(),B,1,&mol->sigma[i],&mol->epsilon[i],&mol->charge[i],energies,reference);
  for(size_t b=0;b<B;++b)energies[b]+=internal(prefix,get(trial,b),i,reference);
  if(reference)return;
  poremc::ChargeContribution rebuilt;
  if(longrange&&!prefix_charge){rebuilt=longrange->contribution(i,prefix.data(),mol->charge.data());prefix_charge=&rebuilt;}
  reciprocal_batch(env,B,1,trial.data(),&mol->charge[i],prefix_charge,energies);
 }
 void molecule_energies(void*env,const double*xyz,size_t batches,std::vector<double>&energies,bool include_longrange=true){
  bool overlapped=false;
  if(include_longrange&&mol->rigid&&mol->has_partial_charge&&longrange&&longrange->config().backend==3&&
     batches&&batches<=POREMC_SMALL_PAIR_SITES/mol->A&&use_cuda_short_range(batches)&&
     (!env||env==guest_cache.get())&&(framework_site_count||!particles.empty())&&std::fegetround()==FE_TONEAREST){
   const int parts=(framework_site_count?POREMC_PAIR_FRAMEWORK:0)|(particles.empty()?0:POREMC_PAIR_GUESTS);
   size_t begin,end;cuda_guest_span(parts,begin,end);
   energies.resize(batches);scratch_reciprocal.resize(batches);
   const int rc=poremc_short_cuda_small_begin(short_range_cuda.get(),batches,mol->A,xyz,
          mol->sigma.data(),mol->epsilon.data(),mol->charge.data(),begin,end,parts);
   if(rc<0)throw std::runtime_error(poremc_last_error());
   if(rc==0){
    // The two terms see the same immutable bath. CPU sampling resumes only
    // after both streams complete; intramolecular additions keep their order.
    try{longrange->batch_insertion(batches,mol->A,xyz,mol->charge.data(),excluded_charge(env),nullptr,scratch_reciprocal.data(),true);}
    catch(...){poremc_short_cuda_small_finish(short_range_cuda.get(),nullptr);throw;}
    if(poremc_short_cuda_small_finish(short_range_cuda.get(),energies.data()))throw std::runtime_error(poremc_last_error());
    if(parts&POREMC_PAIR_FRAMEWORK)++cuda_framework_batches;
    if(parts&POREMC_PAIR_GUESTS)++cuda_guest_batches;
    ++cuda_overlap_batches;overlapped=true;
   }
  }
  if(!overlapped)external(env,xyz,batches,mol->A,mol->sigma.data(),mol->epsilon.data(),mol->charge.data(),energies);
  if(!mol->rigid||(longrange&&mol->has_partial_charge)){
   std::vector<double>x(3*mol->A);
   for(size_t b=0;b<batches;++b){std::copy(xyz+3*mol->A*b,xyz+3*mol->A*(b+1),x.begin());for(size_t i=0;i<mol->A;++i)energies[b]+=internal(x,get(x,i),i);}
  }
  if(overlapped){for(size_t b=0;b<batches;++b)energies[b]+=scratch_reciprocal[b];}
  else if(include_longrange)reciprocal_batch(env,batches,mol->A,xyz,mol->charge.data(),nullptr,energies);
 }
 double molecule_energy(void*env,const std::vector<double>&x,bool include_longrange=true){
  molecule_energies(env,x.data(),1,scratch_values,include_longrange);return scratch_values[0];
 }
 void invalidate_exchange(){
  if(++accepted_epoch==0){std::fill(delete_epoch.begin(),delete_epoch.end(),0);accepted_epoch=1;}
  exchange_cursor=0;exchange_xyz.clear();exchange_energies.clear();exchange_rejected.clear();
 }
 bool can_prefetch()const{
  // The direct CUDA Fourier code uses the same mode order for B=1 and B>1.
  // PME and CPU batch selectors can change the numerical path.
  return exchange_limit>1&&std::fegetround()==FE_TONEAREST&&molecules.size()==1&&!reference_cbmc&&mol->rigid&&mol->K[0]==1
      &&short_range_cuda&&short_range_min_batch==1&&(!longrange||(longrange->config().method==0&&longrange->uses_cuda_batches()))
      &&probability[2]==0&&probability[3]==0&&probability[4]==0&&probability[0]>0
      &&particles.size()>=8&&steps>=64&&double(counters[1]+counters[3])/double(steps)<.0625;
 }
 void reciprocal_screen_batch(void*env,const double*x,size_t count,std::vector<double>&energies,std::vector<unsigned char>&reject){
  reject.assign(count,0);
  if(!use_reject_bound||!use_cuda_short_range(1)||!longrange||longrange->config().backend!=3
     ||longrange->config().method!=0||molecules.size()!=1||reference_cbmc||!mol->rigid||mol->K[0]!=1
     ||!mol->root_probability.empty()||probability[0]<=0||probability[1]<=0
     ||probability[2]!=0||probability[3]!=0||probability[4]!=0||excluded_particle<particles.size()){
   molecule_energies(env,x,count,energies);return;
  }
  const double low=longrange->insertion_lower_bound(mol->charge.data(),mol->A);
  const double high=longrange->insertion_upper_bound(mol->charge.data(),mol->A);
  if(!std::isfinite(low)||!std::isfinite(high)||low>high){molecule_energies(env,x,count,energies);return;}
  molecule_energies(env,x,count,energies,false); // all real-space and intramolecular terms, exactly once
  const double offset=std::log(mol->z)+std::log(Vbox)-std::log(double(particles.size()+1));
  const double reverse=std::log(probability[1]/probability[0]);
  const double floor_log=std::log(std::numeric_limits<double>::min());
  const double inf=std::numeric_limits<double>::infinity();
  size_t kept=0;const size_t width=3*mol->A;
  for(size_t b=0;b<count;++b){
   ++bound_tested;
   const double min_u=std::nextafter(energies[b]+low,-inf),max_u=std::nextafter(energies[b]+high,inf);
   // The upper bound also ensures the scalar reference sees a FINITE log
   // weight: a hard overlap takes another RNG path and must never pass here.
   if(!std::isfinite(-min_u/T)||!std::isfinite(-max_u/T)||!(offset+(-min_u/T)+reverse<=floor_log)){
    ++kept;continue;
   }
   // CUDA tensor Ewald phases are 2*pi*(f-floor(f)). Confirm the input dot
   // products are finite before skipping any calls. Invalid poses use the full path.
   bool finite=true;
   for(size_t a=0;a<mol->A&&finite;++a){
    const double* p=x+b*width+3*a;const V f=row({p[0],p[1],p[2]},inv);
    finite=std::isfinite(f.x)&&std::isfinite(f.y)&&std::isfinite(f.z);
   }
   if(finite){reject[b]=1;++bound_skipped;}else ++kept;
  }
  if(kept==count){reciprocal_batch(env,count,mol->A,x,mol->charge.data(),nullptr,energies);return;}
  if(!kept)return;
  std::vector<double> compact;compact.reserve(kept*width);
  for(size_t b=0;b<count;++b)if(!reject[b])compact.insert(compact.end(),x+b*width,x+(b+1)*width);
  std::vector<double> reciprocal(kept);
  longrange->batch_insertion(kept,mol->A,compact.data(),mol->charge.data(),nullptr,nullptr,reciprocal.data());
  for(size_t b=0,j=0;b<count;++b)if(!reject[b])energies[b]+=reciprocal[j++];
 }
 void insertion_batch(void*env,const double*x,size_t count,std::vector<double>&energies,std::vector<unsigned char>&reject){
  if(std::fegetround()!=FE_TONEAREST){reject.assign(count,0);molecule_energies(env,x,count,energies);return;}
  if(!use_spatial||!use_cuda_short_range(1)||!longrange||longrange->config().backend!=3
      ||longrange->config().method!=0||shifted||coulomb!=2||molecules.size()!=1||reference_cbmc
      ||!mol->rigid||mol->K[0]!=1||!mol->root_probability.empty()||!(T>=1&&T<1e4)
      ||probability[0]<=0||probability[1]<=0||probability[2]!=0||probability[3]!=0||probability[4]!=0
      ||excluded_particle<particles.size()){
   reciprocal_screen_batch(env,x,count,energies,reject);return;
  }
  if(!spatial_tried){
   spatial_tried=true;
   auto proposed=std::make_unique<poremc::SpatialReject>();
   if(proposed->initialize(host,framework_site_count,H,inv,rc,alpha,mol->sigma,mol->epsilon,mol->charge,particles))
    spatial=std::move(proposed);
  }
  if(!spatial){reciprocal_screen_batch(env,x,count,energies,reject);return;}
  const double low=longrange->insertion_lower_bound(mol->charge.data(),mol->A);
  const double high=longrange->insertion_upper_bound(mol->charge.data(),mol->A);
  const double threshold=T*(std::log(mol->z)+std::log(Vbox)-std::log(double(particles.size()+1))
                             +std::log(probability[1]/probability[0])-std::log(std::numeric_limits<double>::min()));
  const size_t width=3*mol->A;size_t kept=0;reject.assign(count,0);
  for(size_t b=0;b<count;++b){
   ++spatial_tested;
   if(spatial->reject(x+b*width,particles.size(),low,high,threshold)){reject[b]=2;++spatial_skipped;}else ++kept;
  }
  if(kept==count){reciprocal_screen_batch(env,x,count,energies,reject);return;}
  energies.assign(count,0.); // entries marked 2 are never used as physical energies
  if(!kept)return;
  std::vector<double> coords,remaining;std::vector<unsigned char> screened;coords.reserve(kept*width);
  for(size_t b=0;b<count;++b)if(!reject[b])coords.insert(coords.end(),x+b*width,x+(b+1)*width);
  reciprocal_screen_batch(env,coords.data(),kept,remaining,screened);
  for(size_t b=0,j=0;b<count;++b)if(!reject[b]){energies[b]=remaining[j];reject[b]=screened[j++];}
 }
 unsigned char insertion_energies(void*env,const std::vector<double>&x,std::vector<double>&energies){
  if(!can_prefetch()){insertion_batch(env,x.data(),1,energies,reject_scalar);return reject_scalar[0];}
  const size_t width=x.size();
  if(exchange_cursor<exchange_energies.size()&&
     std::memcmp(x.data(),exchange_xyz.data()+exchange_cursor*width,width*sizeof(double))==0){
   energies.assign(1,exchange_energies[exchange_cursor]);++prefetch_hits;return exchange_rejected[exchange_cursor++];
  }
  exchange_energies.clear();exchange_cursor=0;exchange_xyz=x;
  {
   // Generate possible later coordinates under the assumption that every move
   // is rejected. Restore the real engine even if allocation or proposal fails.
   struct Restore{std::mt19937_64& engine;std::mt19937_64 saved;~Restore(){engine=saved;}} restore{rng,rng};
   for(size_t guesses=1,scanned=0;guesses<exchange_limit&&scanned<8*exchange_limit;){
    uniform();uniform(); // K=1 selection and acceptance after a finite insertion
    while(scanned++<8*exchange_limit){
     if(uniform()<probability[0]){
      auto next=propose_rigid();exchange_xyz.insert(exchange_xyz.end(),next.begin(),next.end());
      ++guesses;break;
     }
     uniform();uniform(); // selected existing particle and deletion acceptance
    }
   }
  }
  const size_t count=exchange_xyz.size()/width;
  if(count==1){insertion_batch(env,x.data(),1,energies,reject_scalar);return reject_scalar[0];}
  insertion_batch(env,exchange_xyz.data(),count,exchange_energies,exchange_rejected);
  ++prefetch_batches;prefetch_sites+=count;
  energies.assign(1,exchange_energies[0]);exchange_cursor=1;return exchange_rejected[0];
 }
 void surrogate_molecule_energies(void*env,const double*xyz,size_t batches,std::vector<double>&energies){
  external(env,xyz,batches,mol->A,mol->sigma.data(),mol->epsilon.data(),mol->charge.data(),energies,true);
  if(!mol->rigid||longrange){
   std::vector<double>x(3*mol->A);
   for(size_t b=0;b<batches;++b){std::copy(xyz+3*mol->A*b,xyz+3*mol->A*(b+1),x.begin());for(size_t i=0;i<mol->A;++i)energies[b]+=internal(x,get(x,i),i,true);}
  }
 }
 double surrogate_molecule_energy(void*env,const std::vector<double>&x){
  surrogate_molecule_energies(env,x.data(),1,scratch_values);return scratch_values[0];
 }
 double host_internal_energy(const std::vector<double>&x,bool allow_cuda=true){
  double u=0;
  if(allow_cuda&&ewald_real)u=ewald_real->framework_energy(x.data());
  else if(allow_cuda&&use_cuda_short_range(1)&&framework_site_count)
   cuda_pairs(1,mol->A,x.data(),mol->sigma.data(),mol->epsilon.data(),mol->charge.data(),POREMC_PAIR_FRAMEWORK,&u);
  else if(poremc_query_energy(mol->host_query.get(),1,x.data(),&u))
   throw std::runtime_error(poremc_last_error());
  if(!mol->rigid||longrange)for(size_t i=0;i<mol->A;++i)u+=internal(x,get(x,i),i);
  return u;
 }
 double reference_host_internal_energy(const std::vector<double>&x){
  double u=0;
  if(gridfree)near_energy(1,mol->A,0,x.data(),&u);
  else mol->host_grid->batch_energy(1,mol->A,x.data(),0,&u);
  if(!mol->rigid||longrange)for(size_t i=0;i<mol->A;++i)u+=internal(x,get(x,i),i,true);
  return u;
 }
 double selected_residual(void*env,const std::vector<double>&x,
                              const poremc::ChargeContribution*known,
                              poremc::ChargeContribution*prepared,
                              const double*cached_local,double*prepared_local,
                              const double*cached_reference,double*prepared_reference){
  // Guest-guest LJ and Ewald-real are identical in U and U0: cancel them
  // algebraically, rather than evaluating them a second time in stage 2.
  if(!cached_local){*prepared_local=host_internal_energy(x);cached_local=prepared_local;}
  if(!cached_reference){*prepared_reference=reference_host_internal_energy(x);cached_reference=prepared_reference;}
  double u=*cached_local-*cached_reference;
  if(longrange){
   if(!known){*prepared=longrange->selected_contribution(mol->A,x.data(),mol->charge.data());known=prepared;}
   u+=longrange->insertion_energy(*known,excluded_charge(env));
  }
  return u;
 }
 std::pair<double,size_t> log_weight(const std::vector<double>&u,bool choose){double maximum=-std::numeric_limits<double>::infinity();for(double e:u){if(std::isnan(e)||e==-std::numeric_limits<double>::infinity())throw std::runtime_error("nonfinite negative or NaN CBMC energy");maximum=std::max(maximum,-e/T);}if(maximum==-std::numeric_limits<double>::infinity())return {maximum,0};if(!std::isfinite(maximum))throw std::runtime_error("CBMC log weight overflow");double sum=0;scratch_weights.resize(u.size());for(size_t j=0;j<u.size();++j){scratch_weights[j]=std::exp(-u[j]/T-maximum);sum+=scratch_weights[j];}size_t selected=0;if(choose){double target=uniform()*sum,cumulative=0;selected=u.size()-1;for(size_t i=0;i<u.size();++i){cumulative+=scratch_weights[i];if(target<cumulative){selected=i;break;}}}return {maximum+std::log(sum)-std::log(static_cast<double>(u.size())),selected};}
 Growth grow_rigid_factorized(void*env,const std::vector<double>*old,bool reference){
  const size_t k=static_cast<size_t>(mol->K[0]),a=mol->A;
  Growth result;
  rigid_roots.resize(3*k);
  for(size_t j=0;j<k;++j)put(rigid_roots,j,(old&&j==0)?get(*old,0):root_position());
  // The root is a single physical site. Reference-grid probes include the host electrostatic
  // field. Exact probes include the single-site insertion into the full reciprocal state.
  site_energies(env,{},0,rigid_roots,rigid_root_u,nullptr,reference);
  if(old&&!std::isfinite(rigid_root_u[0]))throw std::runtime_error("nonfinite retraced rigid root energy");
  scratch_energy=rigid_root_u;
  if(!mol->root_probability.empty())
   for(size_t j=0;j<k;++j)scratch_energy[j]+=T*root_logq(get(rigid_roots,j));
  const auto root=log_weight(scratch_energy,!old);
  if(!std::isfinite(root.first)){result.valid=false;return result;}
  const V pos=get(rigid_roots,root.second),body0=get(mol->body,0);
  rigid_poses.resize(3*k*a);
  for(size_t j=0;j<k;++j){
   if(old&&j==0){std::copy(old->begin(),old->end(),rigid_poses.begin());continue;}
   const auto rot=rotation();
   put(rigid_poses,j*a,pos);
   for(size_t i=1;i<a;++i)put(rigid_poses,j*a+i,add(pos,apply_rotation(sub(get(mol->body,i),body0),rot)));
  }
  if(reference)surrogate_molecule_energies(env,rigid_poses.data(),k,rigid_pose_u);
  else molecule_energies(env,rigid_poses.data(),k,rigid_pose_u);
  if(old&&!std::isfinite(rigid_pose_u[0]))throw std::runtime_error("nonfinite retraced rigid orientation energy");
  // The conditional energy is U(pose) - U(root). The subtracted value is constant across
  // orientations at this root, so it shifts log W but does not affect the categorical draw.
  const auto orient=log_weight(rigid_pose_u,!old);
  if(!std::isfinite(orient.first)){result.valid=false;return result;}
  result.logw=root.first+(orient.first+rigid_root_u[root.second]/T);
  result.energy=rigid_pose_u[orient.second];
  const auto first=rigid_poses.begin()+3*a*orient.second;
  result.x.assign(first,first+3*a);
  return result;
 }
 // Every species has its own proposal mask. Each guest occupies all masks.
 void update_centers(const std::vector<double>& x,bool add_guest){
  const V center=centroid(x.data(),x.size()/3);
  for(const auto& plan:molecules){
   auto& mask=*plan.ewald_cavity;
   mask.change(mask.key(center),add_guest);
  }
 }
 Growth grow_ewald(void*env,const std::vector<double>*old){
  auto& mask=*mol->ewald_cavity;
  const size_t k=mol->K[0],a=mol->A;
  const bool exclude=excluded_particle<particles.size();
  const int key=exclude?mask.key(centroid(particles[excluded_particle].data(),a)):-1;
  // Deletion and both halves of regrowth use the identical (N-1) bath.
  // For a single retrace the reverse normalization can be counted in place.
  const bool virtual_removal=old&&k==1;
  struct Bath {
   DenseCavity& mask; int key;
   Bath(DenseCavity& m,int i):mask(m),key(i){if(key>=0)mask.change(key,false);}
   ~Bath(){if(key>=0)mask.change(key,true);}
  } bath(mask,virtual_removal?-1:key);
  rigid_poses.resize(3*k*a);
  for(size_t j=0;j<k;++j){
   if(old&&j==0){std::copy(old->begin(),old->end(),rigid_poses.begin());continue;}
   const V center=mask.draw([this](){return uniform();});
   const auto rot=rotation();
   for(size_t i=0;i<a;++i)put(rigid_poses,j*a+i,add(center,apply_rotation(mol->centered_body[i],rot)));
  }
  if(ewald_real){
   Growth g;
   if(old){
    g.energy=ewald_real->current(excluded_particle,particle_reference_local[excluded_particle],g.reverse_cap);
    if(!std::isfinite(g.energy))throw std::runtime_error("invalid dense-ewald retrace");
   }else{
    wrap(rigid_poses);
    uniform(); // The K=1 Rosenbluth draw has only one possible outcome.
    g.first_draw=uniform();
    g.energy=ewald_real->evaluate(rigid_poses.data(),excluded_particle,
                                   reference_host_internal_energy(rigid_poses),g.first_draw);
    if(g.energy==std::numeric_limits<double>::infinity()){g.valid=false;return g;}
    if(!std::isfinite(g.energy))throw std::runtime_error("invalid molecular energy");
   }
   const int voxel=mask.key(centroid(rigid_poses.data(),a));
   g.logw=-(g.energy+T*mask.logq(voxel,virtual_removal))/T;
   g.x=rigid_poses;
   return g;
  }else surrogate_molecule_energies(env,rigid_poses.data(),k,rigid_pose_u);
  if(old&&!std::isfinite(rigid_pose_u[0]))throw std::runtime_error("invalid dense-ewald retrace");
  scratch_energy.resize(k);
  for(size_t j=0;j<k;++j){
   const int voxel=mask.key(centroid(rigid_poses.data()+3*a*j,a));
   scratch_energy[j]=rigid_pose_u[j]+T*mask.logq(voxel,virtual_removal);
  }
  const auto w=log_weight(scratch_energy,!old);
  Growth result;
  result.valid=std::isfinite(w.first);
  if(result.valid){
   const auto first=rigid_poses.begin()+3*a*w.second;
   result.x.assign(first,first+3*a);
   result.logw=w.first;
   result.energy=rigid_pose_u[w.second];
  }
  return result;
 }
 Growth grow(void*env,const std::vector<double>*old=nullptr,bool reference=false,
             size_t start=0,const std::vector<double>*initial=nullptr){
  if(dense_ewald)return grow_ewald(env,old);
  if(factorized_rigid&&mol->rigid&&mol->A>1)return grow_rigid_factorized(env,old,reference);
  Growth result;result.x.resize(3*mol->A);
  if(mol->rigid){
   size_t k=mol->K[0];std::vector<double>trials;trials.reserve(k*3*mol->A);
   for(size_t j=0;j<k;++j){auto x=(old&&j==0)?*old:(!mol->pose_cdf.empty()?propose_host_pose():propose_rigid());trials.insert(trials.end(),x.begin(),x.end());}
   std::vector<double>energies;if(reference)surrogate_molecule_energies(env,trials.data(),k,energies);
   else if(!old&&k==1&&(exchange_limit>1||use_reject_bound||use_spatial)){
    if(const auto reason=insertion_energies(env,trials,energies)){
     uniform();uniform(); // exactly the finite K=1 choice and Metropolis draws
     if(reason==2)++spatial_actual;else ++bound_actual;result.valid=false;return result;
    }
   }
   else if(k>=2 && mol->A==3 && longrange && longrange->config().backend==0 &&
           longrange->config().method==0 && mol->root_probability.empty() &&
           mol->charge[0]!=0. && mol->charge[1]!=0. && mol->charge[2]!=0.){
    molecule_energies(env,trials.data(),k,energies,false);
    scratch_reciprocal.resize(k);
    longrange->batch_cbmc_insertion(k,mol->A,trials.data(),mol->charge.data(),excluded_charge(env),nullptr,
                                    scratch_reciprocal.data(),energies.data(),T);
    for(size_t b=0;b<k;++b)energies[b]+=scratch_reciprocal[b];
   }
   else molecule_energies(env,trials.data(),k,energies);
   if(old&&!std::isfinite(energies[0]))throw std::runtime_error("nonfinite actual old rigid retrace energy");
   if(!mol->pose_cdf.empty()){
    // Relative to uniform d(root)/V and d(direction)/(4*pi). The proposal density
    // belongs in the Rosenbluth weights only, never in the physical energy residual.
    scratch_energy=energies;
    for(size_t j=0;j<k;++j)scratch_energy[j]+=T*pose_logq(trials.data()+j*3*mol->A);
    const auto w=log_weight(scratch_energy,!old);result.logw=w.first;result.valid=std::isfinite(w.first);
    if(result.valid){const auto first=trials.begin()+w.second*3*mol->A;
     result.x.assign(first,first+3*mol->A);result.energy=energies[w.second];}
    return result;
   }
   if(!mol->root_probability.empty())for(size_t j=0;j<k;++j)energies[j]+=T*root_logq({trials[j*3*mol->A],trials[j*3*mol->A+1],trials[j*3*mol->A+2]});
   auto w=log_weight(energies,!old);result.logw=w.first;result.valid=std::isfinite(w.first);
   if(result.valid){size_t selected=old?0:w.second;std::copy(trials.begin()+selected*3*mol->A,trials.begin()+(selected+1)*3*mol->A,result.x.begin());result.energy=energies[selected]-(mol->root_probability.empty()?0.:T*root_logq(get(result.x,0)));}
   return result;
  }
  // Prefixes are temporary, including their charge and reciprocal contribution.
  // mol->A rejected trial cannot change the accepted structure factor / PME mesh.
  poremc::ChargeContribution prefix_charge;
  if(start){
   const auto& fixed=old?*old:*initial;
   std::copy_n(fixed.begin(),3*start,result.x.begin());
   if(longrange&&!reference)prefix_charge=longrange->contribution(start,fixed.data(),mol->charge.data());
  }
  for(size_t i=start;i<mol->A;++i){
   const auto&prefix=old?*old:result.x;auto&trial=scratch_trial;
   propose_batch(prefix,i,old,trial);auto&energies=scratch_energy;
   site_energies(env,prefix,i,trial,energies,longrange?&prefix_charge:nullptr,reference);
   if(old&&!std::isfinite(energies[0]))throw std::runtime_error("nonfinite actual old flexible retrace energy");
   if(i==0&&!mol->root_probability.empty())for(size_t j=0;j<energies.size();++j)energies[j]+=T*root_logq(get(trial,j));
   auto w=log_weight(energies,!old);
   if(!std::isfinite(w.first)){result.valid=false;result.logw=-std::numeric_limits<double>::infinity();return result;}
   result.logw+=w.first;size_t selected=old?0:w.second;put(result.x,i,get(trial,selected));
   result.energy+=energies[selected]-((i==0&&!mol->root_probability.empty())?T*root_logq(get(trial,selected)):0.);
   if(longrange&&!reference){auto site=longrange->contribution(1,trial.data()+3*selected,&mol->charge[i]);longrange->accumulate(prefix_charge,site);}
  }
  return result;
 }
 size_t regrowth_start(){
  return partial_regrowth&&!mol->rigid?std::min(mol->A-1,size_t(uniform()*mol->A)):0;
 }
 size_t component()const{return size_t(mol-molecules.data());}
 void select(size_t species){
  if(species>=molecules.size())throw std::invalid_argument("invalid component index");
  mol=&molecules[species];
 }
 template<class V> static void reserve_one(V& v){
  if(v.size()==v.capacity())v.reserve(v.size()?2*v.size():1);
 }
 void insert_cells(size_t index,const MoleculePlan& plan,const std::vector<double>& x){
  guest_cells->insert(index,plan.A,x.data(),plan.sigma.data(),plan.epsilon.data(),plan.charge.data());
  ++guest_updates;
 }
 void commit_insert(std::vector<double> x,poremc::ChargeContribution*prepared=nullptr,
                    const double*prepared_local=nullptr,const double*prepared_reference=nullptr,
                    const double*prepared_mlp=nullptr){
  invalidate_exchange();
  auto& group=members[component()];
  reserve_one(group);reserve_one(particle_type);reserve_one(particles);
  if(cavity){
   reserve_one(dense_host);
   if(dense)dense->reserve();
  }
  auto item=longrange?(prepared?std::move(*prepared):longrange->contribution(mol->A,x.data(),mol->charge.data())):poremc::ChargeContribution{};
  if(longrange)reserve_one(particle_charge);
  double local=0,reference=0;
  if(reference_cbmc){
   local=prepared_local?*prepared_local:host_internal_energy(x);
   reference=prepared_reference?*prepared_reference:reference_host_internal_energy(x);
   reserve_one(particle_host_internal);reserve_one(particle_reference_local);
  }
  double mlp_energy=0.;
  if(has_host_mlp){
   if(mol->host_mlp)mlp_energy=prepared_mlp?*prepared_mlp:mol->host_mlp->energy(x.data(),inv);
   reserve_one(particle_host_mlp);
  }
  if(guest_cells)guest_cells->reserve(mol->A,x.data());
  if(longrange){longrange->commit(&item);particle_charge.push_back(std::move(item));}
  if(guest_cells)insert_cells(particles.size(),*mol,x);
  if(reference_cbmc){particle_host_internal.push_back(local);particle_reference_local.push_back(reference);}
  if(has_host_mlp)particle_host_mlp.push_back(mlp_energy);
  if(cavity){
   dense_host.push_back(prepared_local?*prepared_local:dense_local(x));
   if(dense)dense->insert(get(x,0));
   cavity->change(cavity->key(get(x,0)),true);
  }
  if(ewald_real)ewald_real->commit(particles.size(),x.data());
  if(dense_ewald)update_centers(x,true);
  group.push_back(particles.size());
  particle_type.push_back(component());
  particles.push_back(std::move(x));guest_dirty=true;
  if(spatial)spatial->update(particles.back(),true);
  mark_cuda_guests(particles.size()-1,particles.size());
 }
 template<class V> static void swap_erase(V& v,size_t i){
  if(i+1!=v.size())v[i]=std::move(v.back());
  v.pop_back();
 }
 void commit_erase(size_t index){
  invalidate_exchange();
  const size_t last=particles.size()-1, tail_type=particle_type.back();
  const auto& tail=molecules[tail_type];
  if(guest_cells&&index!=last)guest_cells->reserve(tail.A,particles.back().data());
  if(longrange){longrange->commit(nullptr,&particle_charge[index]);swap_erase(particle_charge,index);}
  if(reference_cbmc){swap_erase(particle_host_internal,index);swap_erase(particle_reference_local,index);}
  if(has_host_mlp)swap_erase(particle_host_mlp,index);
  if(guest_cells){
   guest_cells->erase(index,mol->A,particles[index].data());
   if(index!=last){
    guest_cells->erase(last,tail.A,particles.back().data());
    insert_cells(index,tail,particles.back());
   }else ++guest_updates;
  }
  auto& selected=members[component()];
  selected.erase(std::lower_bound(selected.begin(),selected.end(),index));
  if(index!=last){
   auto& other=members[tail_type];
   other.pop_back(); // last is the greatest member index
   other.insert(std::lower_bound(other.begin(),other.end(),index),index);
  }
  if(spatial)spatial->update(particles[index],false);
  if(cavity){
   cavity->change(cavity->key(get(particles[index],0)),false);
   if(dense)dense->erase(index,get(particles.back(),0));
   swap_erase(dense_host,index);
  }
  if(ewald_real)ewald_real->erase(index);
  if(dense_ewald)update_centers(particles[index],false);
  swap_erase(particle_type,index);swap_erase(particles,index);
  guest_dirty=true;
  // Swap-deleting can change the site offsets of all the remaining guests.
  mark_cuda_guests(index,std::numeric_limits<size_t>::max());
 }
 void commit_replace(size_t index,std::vector<double> x,poremc::ChargeContribution*prepared=nullptr,
                     const double*prepared_local=nullptr,const double*prepared_reference=nullptr,
                     double mlp_energy=0.){
  invalidate_exchange();
  const double local=reference_cbmc?(prepared_local?*prepared_local:host_internal_energy(x)):0.;
  const double reference=reference_cbmc?(prepared_reference?*prepared_reference:reference_host_internal_energy(x)):0.;
  if(guest_cells)guest_cells->reserve(mol->A,x.data());
  if(longrange){
   auto item=prepared?std::move(*prepared):longrange->contribution(mol->A,x.data(),mol->charge.data());
   longrange->commit(&item,&particle_charge[index]);particle_charge[index]=std::move(item);
  }
  if(guest_cells){guest_cells->erase(index,mol->A,particles[index].data());insert_cells(index,*mol,x);}
  if(reference_cbmc){particle_host_internal[index]=local;particle_reference_local[index]=reference;}
  if(has_host_mlp)particle_host_mlp[index]=mlp_energy;
  if(spatial){spatial->update(particles[index],false);spatial->update(x,true);}
  if(cavity){
   const int a=cavity->key(get(particles[index],0)),b=cavity->key(get(x,0));
   if(a!=b){cavity->change(a,false);cavity->change(b,true);}
   if(dense)dense->set(index,get(x,0));
   dense_host[index]=prepared_local?*prepared_local:dense_local(x);
  }
  if(dense_ewald){
   if(ewald_real)ewald_real->commit(index,x.data());
   update_centers(particles[index],false);
   update_centers(x,true);
  }
  particles[index]=std::move(x);guest_dirty=true;
  mark_cuda_guests(index,index+1);
 }
 void add_particle(size_t species,const double* coordinates,bool raw){
  select(species);
  if(particles.size()>=max_particles)throw std::runtime_error("max_particles exceeded");
  std::vector<double> x(coordinates,coordinates+3*mol->A);
  for(double v:x)if(!std::isfinite(v))throw std::invalid_argument("nonfinite positions");
  if(!raw)wrap(x);
  const double added=molecule_energy(cached_environment(),x);
  if(!std::isfinite(added))
   throw std::invalid_argument("initial molecule has nonfinite energy");
  commit_insert(std::move(x));
  if(cavity||dense_ewald)dense_energy+=added;
 }
 bool accept(double ratio){if(std::isnan(ratio))throw std::runtime_error("NaN acceptance ratio");return std::log(std::max(uniform(),std::numeric_limits<double>::min()))<std::min(0.,ratio);}
 double deletion_weight(void*env,size_t index){
  const bool cache=use_delete_cache&&use_cuda_short_range(1)&&std::fegetround()==FE_TONEAREST&&mol->rigid&&mol->K[0]==1;
  if(cache&&index<delete_epoch.size()&&delete_epoch[index]==accepted_epoch){++delete_hits;return delete_logw[index];}
  auto retrace=grow(env,&particles[index]);
  if(!retrace.valid)throw std::runtime_error("cannot retrace invalid current molecule");
  if(cache){
   if(index>=delete_epoch.size()){delete_epoch.resize(index+1,0);delete_logw.resize(index+1);}
   delete_logw[index]=retrace.logw;delete_epoch[index]=accepted_epoch;++delete_misses;
  }
  return retrace.logw;
 }
 std::vector<double> local_proposal(const std::vector<double>&old,size_t move){
  auto candidate=old;
  if(move==2){V d{(2*uniform()-1)*max_translation,(2*uniform()-1)*max_translation,(2*uniform()-1)*max_translation};for(size_t i=0;i<mol->A;++i)put(candidate,i,add(get(old,i),d));}
  else {V center{0,0,0};for(size_t i=0;i<mol->A;++i)center=add(center,get(old,i));center=mul(center,1./mol->A);V axis=direction();double theta=(2*uniform()-1)*max_rotation,c=std::cos(theta),s=std::sin(theta);for(size_t i=0;i<mol->A;++i){V v=sub(get(old,i),center);V rotated=add(add(mul(v,c),mul(cross(axis,v),s)),mul(axis,(1-c)*dot(axis,v)));put(candidate,i,add(center,rotated));}}
  return candidate;
 }
 poremc::ChargeContribution translated_charge(size_t index,const std::vector<double>& candidate) const {
   const V displacement=sub(get(candidate,0),get(particles[index],0));
   return longrange->translated_contribution(particle_charge[index],{displacement.x,displacement.y,displacement.z});
 }
 bool step_reference_cbmc(size_t move){
  const auto& group=members[component()];
  const size_t n=group.size();auto*stats=acceleration_counters.data()+4*move;
  const bool resident=longrange&&longrange->resident();
  const auto* model=mol->host_mlp.get();
  // The grid CBMC weights already define the forward/reverse proposal ratio.
  // Split the exact Metropolis ratio using a deterministic state function M:
  // the screen adds -delta(M)/T and the residual adds it back.
  // For K=1 a costly trial can stop as soon as its uniform draw exceeds
  // c(new) in (0,1]. The complete stage-1 probability is min(c(new),
  // R0*c(old)); the reverse is min(c(old),c(new)/R0). Their ratio is R0.
  // An absent molecule has c=1. The physical stage-2 correction is unchanged.
  double first_draw=-1.,reverse_cap=0.;
  auto screen=[&](double log_reference,double ml_delta){
   ++stats[0];
   const double ratio=model?log_reference-ml_delta/T:log_reference+reverse_cap;
   if(first_draw>=0.){
    if(std::isnan(ratio))throw std::runtime_error("NaN dense-ewald acceptance ratio");
    if(std::log(std::max(first_draw,std::numeric_limits<double>::min()))>=std::min(0.,ratio))return false;
   }else if(delayed_acceptance&&!accept(ratio))return false;
   ++stats[1];return true;
  };
  auto accept_exact=[&](double log_reference,double delta_residual,double ml_delta){
   const double log_residual=model?-(delta_residual-ml_delta)/T:-delta_residual/T;
   const double ratio=delayed_acceptance?log_residual:log_reference+log_residual;
   if(!accept(ratio)){
    if(resident)longrange->discard_resident_trial();
    return false;
   }
   ++stats[3];return true;
  };
  poremc::ChargeContribution prepared;double prepared_local=0,prepared_reference=0;
  if(move==0){
   if(mol->z==0)return false;
   if(particles.size()>=max_particles)throw std::runtime_error("FastGCMC max_particles reached; increase capacity, not a physical truncation");
   void*env=cached_environment();auto candidate=grow(env,nullptr,true);
   if(!candidate.valid){if(ewald_real)++stats[0];return false;}
   first_draw=candidate.first_draw;
   double loga=std::log(mol->z)+std::log(Vbox)-std::log(double(n+1))+candidate.logw+std::log(probability[1]/probability[0]);
   if(model)wrap(candidate.x);
   const double ml_delta=model?model->energy(candidate.x.data(),inv):0.;
   if(!screen(loga,ml_delta))return false;
   if(!model&&!ewald_real)wrap(candidate.x);
   ++stats[2];
   double residual;
   if(resident){
    prepared_local=host_internal_energy(candidate.x);
    prepared_reference=reference_host_internal_energy(candidate.x);
    residual=prepared_local-prepared_reference+
             longrange->resident_trial(mol->A,candidate.x.data(),nullptr,mol->charge.data());
   }else residual=selected_residual(env,candidate.x,nullptr,&prepared,nullptr,&prepared_local,nullptr,&prepared_reference);
   if(!accept_exact(loga,residual,ml_delta))return false;
   if(dense_ewald)dense_energy+=candidate.energy+residual;
   commit_insert(std::move(candidate.x),longrange&&!resident?&prepared:nullptr,
                 &prepared_local,&prepared_reference,&ml_delta);return true;
  }
  if(n==0)return false;
  size_t index=group[std::min(n-1,size_t(uniform()*n))];const auto&old=particles[index];
  void*env=cached_environment(index);
  const auto*old_charge=longrange?&particle_charge[index]:nullptr;
  if(move==1){
   auto retrace=grow(env,&old,true);if(!retrace.valid)throw std::runtime_error("invalid reference deletion retrace");
   reverse_cap=retrace.reverse_cap;
   double loga=mol->z==0?std::numeric_limits<double>::infinity():std::log(double(n))-std::log(mol->z)-std::log(Vbox)-retrace.logw+std::log(probability[0]/probability[1]);
   const double ml_delta=model?-particle_host_mlp[index]:0.;
   if(!screen(loga,ml_delta))return false;
   ++stats[2];
   const double residual=resident
       ? particle_host_internal[index]-particle_reference_local[index]-
         longrange->resident_trial(mol->A,nullptr,old.data(),mol->charge.data())
       : selected_residual(env,old,old_charge,&prepared,&particle_host_internal[index],
                           &prepared_local,&particle_reference_local[index],&prepared_reference);
   if(!std::isfinite(residual))throw std::runtime_error("invalid exact current molecule residual");
   if(!accept_exact(loga,-residual,ml_delta))return false;
   if(dense_ewald)dense_energy-=retrace.energy+residual;
   commit_erase(index);return true;
  }
  std::vector<double> candidate;double old_ref=0,new_ref=0,loga=0;
  if(move==4){
   const auto start=regrowth_start();
   auto grown=grow(env,nullptr,true,start,&old);if(!grown.valid){if(ewald_real)++stats[0];return false;}
   auto retrace=grow(env,&old,true,start);if(!retrace.valid)throw std::runtime_error("invalid reference regrowth retrace");
   first_draw=grown.first_draw;reverse_cap=retrace.reverse_cap;
   old_ref=retrace.energy;new_ref=grown.energy;loga=grown.logw-retrace.logw;candidate=std::move(grown.x);
  }else{
   if(move==3&&mol->A==1)return false;
   candidate=local_proposal(old,move);
   if(ewald_real){
    wrap(candidate);
    first_draw=uniform();
    new_ref=ewald_real->evaluate(candidate.data(),index,reference_host_internal_energy(candidate),first_draw);
    if(new_ref==std::numeric_limits<double>::infinity()){++stats[0];return false;}
    old_ref=ewald_real->current(index,particle_reference_local[index],reverse_cap);
   }else{
    old_ref=surrogate_molecule_energy(env,old);new_ref=surrogate_molecule_energy(env,candidate);
   }
   if(!std::isfinite(old_ref))throw std::runtime_error("invalid reference current molecule energy");
   loga=-(new_ref-old_ref)/T;
  }
  if(model)wrap(candidate);
  const double mlp_new=model?model->energy(candidate.data(),inv):0.;
  const double ml_delta=model?mlp_new-particle_host_mlp[index]:0.;
  if(!screen(loga,ml_delta))return false;
  if(!model&&!ewald_real)wrap(candidate);
  stats[2]+=2;  // old/new molecular residuals; the old local terms are cached.
  double delta=0.;
  if(resident){
    prepared_local=host_internal_energy(candidate);
    prepared_reference=reference_host_internal_energy(candidate);
    delta=prepared_local-prepared_reference-(particle_host_internal[index]-particle_reference_local[index])+
          longrange->resident_trial(mol->A,candidate.data(),old.data(),mol->charge.data());
  }else if(longrange && longrange->config().method==0){
    prepared = move==2 ? translated_charge(index,candidate)
                       : longrange->selected_contribution(mol->A,candidate.data(),mol->charge.data());
    prepared_local=host_internal_energy(candidate);
    prepared_reference=reference_host_internal_energy(candidate);
    const double old_local=particle_host_internal[index]-particle_reference_local[index];
    delta=(prepared_local-prepared_reference)-old_local+longrange->replacement_energy(prepared,*old_charge);
  }else{
    const double old_residual=selected_residual(env,old,old_charge,&prepared,&particle_host_internal[index],&prepared_local,&particle_reference_local[index],&prepared_reference);
    const double new_residual=selected_residual(env,candidate,nullptr,&prepared,nullptr,&prepared_local,nullptr,&prepared_reference);
    if(!std::isfinite(old_residual))throw std::runtime_error("invalid exact current molecule residual");
    delta=new_residual-old_residual;
  }
  if(!accept_exact(loga,delta,ml_delta))return false;
  if(dense_ewald)dense_energy+=new_ref-old_ref+delta;
  commit_replace(index,std::move(candidate),longrange&&!resident?&prepared:nullptr,
                 &prepared_local,&prepared_reference,mlp_new);return true;
 }
 double dense_local(const std::vector<double>& x){
  // Retain the target query at the discontinuity of unshifted LJ.
  return dense&&shifted?dense->host(get(x,0)):host_internal_energy(x);
 }
 double dense_pair(const std::vector<double>& x,size_t skip){
  if(dense)return dense->guest(get(x,0),skip);
  double energy;
  guest_cells->batch(1,1,x.data(),mol->sigma.data(),mol->epsilon.data(),mol->charge.data(),
                     skip,skip<particles.size()?skip+1:skip,&energy);
  return energy;
 }
 // Single-stage continuous MH. For deletion evaluate q in X without the
 // selected particle. No grid energy enters the target or local translations.
 bool step_dense(size_t move){
  const size_t n=particles.size();
  if(move==0){
   if(!mol->z)return false;
   if(n>=max_particles)throw std::runtime_error("FastGCMC max_particles reached; increase capacity");
   const V v=cavity->draw([this](){return uniform();});
   std::vector<double> x{v.x,v.y,v.z};
   const double local=dense_local(x),added=local+dense_pair(x,n);
   const double loga=std::log(mol->z)+std::log(Vbox)-std::log(double(n+1))
       +std::log(probability[1]/probability[0])-cavity->logq(cavity->key(v),false)
       -added/T;
   if(!accept(loga))return false;
   commit_insert(std::move(x),nullptr,&local);
   dense_energy+=added;
   return true;
  }
  if(!n)return false;
  const size_t i=std::min(n-1,size_t(uniform()*n));
  const auto& old=particles[i];
  const double old_energy=dense_host[i]+dense_pair(old,i);
  if(move==1){
   const double loga=mol->z==0?std::numeric_limits<double>::infinity():
       std::log(double(n))-std::log(mol->z)-std::log(Vbox)+std::log(probability[0]/probability[1])
       +cavity->logq(cavity->key(get(old,0)),true)+old_energy/T;
   if(!accept(loga))return false;
   commit_erase(i);
   dense_energy=n==1?0.:dense_energy-old_energy;
   return true;
  }
  if(move!=2)return false;
  auto x=local_proposal(old,move);
  wrap(x);
  const double local=dense_local(x);
  const double delta=(local+dense_pair(x,i))-old_energy;
  if(!accept(-delta/T))return false;
  commit_replace(i,std::move(x),nullptr,&local);
  dense_energy+=delta;
  return true;
 }
 void step(){
  if(use_spatial){
   const int mode=std::fegetround();
   if(mode!=exchange_rounding){invalidate_exchange();exchange_rounding=mode;}
  }
  double sel=uniform(),sum=0;size_t move=4;for(size_t m=0;m<5;++m){sum+=probability[m];if(sel<sum){move=m;break;}}++steps;++counters[2*move];
  if(molecules.size()>1){
   const auto choice=std::upper_bound(component_cdf.begin(),component_cdf.end(),uniform());
   select(std::min(molecules.size()-1,size_t(choice-component_cdf.begin())));
  }else select(0);
  bool accepted=false;
  const auto& group=members[component()];
  const size_t n=group.size();
  if(cavity){
   if(step_dense(move))++counters[2*move+1];
   // Fixed global cadence, independent of recording and run() boundaries.
   if(steps%16384==0)dense_energy=total_energy();
   return;
  }
  if(reference_cbmc){
   if(step_reference_cbmc(move))++counters[2*move+1];
   if(dense_ewald&&steps%16384==0)dense_energy=total_energy();
   return;
  }
  if(move==0){if(mol->z==0)return;if(particles.size()>=max_particles)throw std::runtime_error("FastGCMC max_particles reached; increase capacity, not a physical truncation");void* env=cached_environment();auto candidate=grow(env);if(!candidate.valid)return;double ratio=std::log(mol->z)+std::log(Vbox)-std::log(static_cast<double>(n+1))+candidate.logw+std::log(probability[1]/probability[0]);accepted=accept(ratio);if(accepted){wrap(candidate.x);commit_insert(std::move(candidate.x));}}
  else {if(n==0)return;size_t index=group[std::min(n-1,static_cast<size_t>(uniform()*n))];const auto&old=particles[index];void* env=cached_environment(index);
   if(move==1){double logw=deletion_weight(env,index);double ratio=mol->z==0?std::numeric_limits<double>::infinity():std::log(static_cast<double>(n))-std::log(mol->z)-std::log(Vbox)-logw+std::log(probability[0]/probability[1]);accepted=accept(ratio);if(accepted)commit_erase(index);}
   else if(move==4){const auto start=regrowth_start();auto candidate=grow(env,nullptr,false,start,&old);if(!candidate.valid)return;auto retrace=grow(env,&old,false,start);if(!retrace.valid)throw std::runtime_error("invalid old regrowth path");accepted=accept(candidate.logw-retrace.logw);if(accepted){wrap(candidate.x);commit_replace(index,std::move(candidate.x));}}
   else {
    if(move==3 && mol->A==1)return;
    auto candidate=local_proposal(old,move);
    // On CPU the accepted state already contains the old Fourier contribution.
    // Compute one spectrum and a single dot-product for the entire replacement.
    if(longrange && longrange->config().method==0 && longrange->config().backend==0){
      wrap(candidate);
      auto prepared = move==2 ? translated_charge(index,candidate)
                              : longrange->contribution(mol->A,candidate.data(),mol->charge.data());
      const double old_local=molecule_energy(env,old,false);
      const double new_local=molecule_energy(env,candidate,false);
      if(!std::isfinite(old_local))throw std::runtime_error("invalid current molecule energy");
      const double difference=new_local-old_local+longrange->replacement_energy(prepared,particle_charge[index]);
      accepted=accept(-difference/T);
      if(accepted)commit_replace(index,std::move(candidate),&prepared);
    }else{
      double old_u,new_u;
      const bool short_cuda=use_cuda_short_range(1);
      const bool reciprocal_cuda=longrange&&mol->has_partial_charge&&longrange->uses_cuda_batches();
      // Both poses use the same bath and excluded particle. Keep the original
      // short-range backend when dispatch would change at batch size two.
      if((short_cuda||reciprocal_cuda)&&short_cuda==use_cuda_short_range(2)){
       scratch_local_pair.assign(old.begin(),old.end());
       scratch_local_pair.insert(scratch_local_pair.end(),candidate.begin(),candidate.end());
       molecule_energies(env,scratch_local_pair.data(),2,scratch_values);
       old_u=scratch_values[0];new_u=scratch_values[1];
      }else{
       old_u=molecule_energy(env,old);new_u=molecule_energy(env,candidate);
      }
      if(!std::isfinite(old_u))throw std::runtime_error("invalid current molecule energy");
      accepted=accept(-(new_u-old_u)/T);
      if(accepted){wrap(candidate);commit_replace(index,std::move(candidate));}
    }
   }
  }if(accepted)++counters[2*move+1];
 }
 struct Transfer {
  std::vector<double> spectrum;
  std::unique_ptr<double[]> xyz;
  std::array<uint32_t,DenseCavity::rows> eligible;
  std::vector<DenseOffset> offsets;
  std::array<uint64_t,10> moves{};
  std::array<uint64_t,20> stages{};
 };
 void device_input(DenseJob& j,Transfer& scratch,uint64_t burn,uint64_t length,uint64_t every,
                   uint64_t* counts,double* energies,double* timing){
  if(!device_loop||!short_range_cuda)throw std::runtime_error("CUDA Dense context was not enabled");
  if(length>UINT64_MAX-burn||length+burn>UINT64_MAX-steps)
   throw std::overflow_error("CUDA Dense step counter overflow");
  select(0);
  j.atoms=mol->A;j.grid=mol->cuda_grid;j.seed=device_seed;j.first=steps;
  j.burn=burn;j.steps=length;j.every=every;j.n=particles.size();
  j.capacity=j.n+std::min<uint64_t>(max_particles-j.n,burn+length);
  j.temperature=T;j.bias=root_bias;j.log_zv=std::log(mol->z)+std::log(Vbox);
  j.translation=max_translation;j.rotation=max_rotation;j.energy=dense_energy;
  std::copy_n(probability.data(),5,j.probability);
  j.sigma=mol->sigma.data();j.epsilon=mol->epsilon.data();j.q=mol->charge.data();
  j.body=mol->body.data();
  const auto sites=poremc::host_grid_sites(host);
  j.host_sigma=sites.sigma;j.host_sqrt_e=sites.sqrt_epsilon;j.host_q=sites.charge;
  if(longrange){
   longrange->dense_snapshot(j,fourier_table,scratch.spectrum);
   j.charge=std::accumulate(mol->charge.begin(),mol->charge.end(),0.);
   j.self*=std::inner_product(mol->charge.begin(),mol->charge.end(),mol->charge.begin(),0.);
   for(size_t a=0;a<j.atoms;++a){
    j.internal+=internal(mol->body,get(mol->body,a),a);
    j.reference+=internal(mol->body,get(mol->body,a),a,true);
   }
  }
  auto& mask=cavity?*cavity:*mol->ewald_cavity;
  auto& offsets=scratch.offsets;
  auto& eligible=scratch.eligible;
  for(int r=0;r<DenseCavity::rows;++r)eligible[r]=mask.state[r].eligible;
  for(auto s:mask.periodic)offsets.push_back({s.row,s.bits});
  j.offsets=offsets.data();j.offset_count=offsets.size();j.eligible=eligible.data();
  const size_t stride=j.atoms*3;
  auto& xyz=scratch.xyz;xyz.reset(new double[j.capacity*stride]);
  for(size_t i=0;i<j.n;++i)std::copy_n(particles[i].data(),stride,xyz.get()+i*stride);
  j.xyz=xyz.get();j.counts=counts;j.energies=energies;j.timing=timing;
  j.moves=scratch.moves.data();j.stages=scratch.stages.data();
 }
 void device_output(const DenseJob& j){
  const size_t stride=3*j.atoms;
  auto& mask=cavity?*cavity:*mol->ewald_cavity;
  // The public probes and checkpoints see an ordinary CPU mirror. Rebuild it
  // once at the trajectory boundary, never on an accepted move in the loop.
  while(!particles.empty())commit_erase(particles.size()-1);
  for(size_t i=0;i<j.n;++i)
   commit_insert(std::vector<double>(j.xyz+i*stride,j.xyz+(i+1)*stride));
  if(longrange)longrange->dense_restore(j);
  if(mask.available!=j.available)throw std::runtime_error("device and host cavity counts disagree");
  dense_energy=j.energy;steps+=j.burn+j.steps;
  for(size_t i=0;i<10;++i)counters[i]+=j.moves[i];
  for(size_t i=0;i<20;++i)acceleration_counters[i]+=j.stages[i];
  device_stats=j.counters;
 }
 static void run_devices(void* const* handles,size_t count,uint64_t burn,uint64_t length,uint64_t every,
                         uint64_t* counts,double* energies,double* timing){
  if(!count||!every)throw std::invalid_argument("empty CUDA batch or zero sample interval");
  timing[0]=timing[1]=0.;
  if(!length&&!burn)return;
  const auto start=std::chrono::steady_clock::now();
  std::vector<DenseJob> jobs(count);
  std::vector<Transfer> scratch(count);
  std::vector<void*> contexts(count);
  const size_t draws=length/every;
  for(size_t r=0;r<count;++r){
   if(!handles[r]||std::find(handles,handles+r,handles[r])!=handles+r)
    throw std::invalid_argument("CUDA replicas must use distinct simulations");
   auto& s=*static_cast<Fast*>(handles[r]);
   s.device_input(jobs[r],scratch[r],burn,length,every,draws?counts+r*draws:counts,
                  energies&&draws?energies+r*draws:energies,timing);
   contexts[r]=s.short_range_cuda.get();
  }
  if(poremc_short_cuda_dense(contexts.data(),jobs.data(),count))throw std::runtime_error(poremc_last_error());
  for(size_t r=0;r<count;++r)static_cast<Fast*>(handles[r])->device_output(jobs[r]);
  const double elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  // Charge both transfers and CPU mirror reconstruction to the timed run.
  if(length)timing[0]=elapsed-timing[1];
  else{timing[0]=0.;timing[1]=elapsed;}
 }
 double total_energy(){
  double result=0.;
  for(size_t i=0;i<particles.size();++i){
   select(particle_type[i]);
   const auto& x=particles[i];
   if(guest_cells){
    double previous=0.;
    guest_cells->batch(1,mol->A,x.data(),mol->sigma.data(),mol->epsilon.data(),mol->charge.data(),
                       i,particles.size(),&previous);
    result+=host_internal_energy(x,false)+previous;
   }else{
    auto env=environment(std::numeric_limits<size_t>::max(),i);
    result+=molecule_energy(env.get(),x,false);
   }
  }
  if(longrange)result+=longrange->total_host_relative_energy();
  return result;
 }

};
}
extern "C" {
int poremc_fast_set_root(void*p,int nx,int ny,int nz,const double*prob){try{auto& s=*static_cast<Fast*>(p);for(auto& m:s.molecules)s.set_root(m,nx,ny,nz,prob);return 0;}catch(const std::exception&e){fast_error=e.what();return -1;}}
int poremc_fast_profile(void*p,uint64_t*out){if(!p||!out)return -1;auto&s=*static_cast<Fast*>(p);out[0]=s.guest_builds;out[1]=s.guest_reuses;out[2]=s.steps;return 0;}
size_t poremc_fast_config_size(){return sizeof(PoreMCFastConfig);}
const char* poremc_fast_last_error(){return fast_error.c_str();}
void* poremc_fast_create(const PoreMCFastConfig*c){try{fast_error.clear();if(!c)throw std::invalid_argument("null config");return new Fast(c,1,nullptr,0,1,true,false,nullptr,nullptr);}catch(const std::exception&e){fast_error=e.what();return nullptr;}}
void poremc_fast_destroy(void*p){delete static_cast<Fast*>(p);}
void* poremc_fast_create_components(const PoreMCFastConfig* configs,size_t count,const double* weights,
                                    int local,size_t pme_refresh,int background,int partial,
                                    const char* lj_prefix,const char* electrostatic_path){
 try{
  fast_error.clear();
  if(!configs||!count)throw std::invalid_argument("no component definitions");
  return new Fast(configs,count,weights,local,pme_refresh,background!=0,partial!=0,
                  lj_prefix,electrostatic_path);
 }catch(const std::exception& e){fast_error=e.what();return nullptr;}
}
void* poremc_fast_create_components_adaptive(const PoreMCFastConfig* configs,size_t count,const double* weights,
                                             int local,size_t pme_refresh,int background,int partial,
                                             double tolerance_K,int max_depth,double repulsion_kBT){
 try{
  fast_error.clear();
  if(!configs||!count)throw std::invalid_argument("no component definitions");
  if(max_depth<1)throw std::invalid_argument("adaptive host grid depth must be positive");
  return new Fast(configs,count,weights,local,pme_refresh,background!=0,partial!=0,
                  nullptr,nullptr,tolerance_K,max_depth,repulsion_kBT);
 }catch(const std::exception& e){fast_error=e.what();return nullptr;}
}
void* poremc_fast_create_components_hybrid(const PoreMCFastConfig* configs,size_t count,const double* weights,
                                            int local,size_t pme_refresh,int background,int partial,
                                            double tolerance_K,int max_depth,double repulsion_kBT){
 try{
  fast_error.clear();
  if(!configs||!count)throw std::invalid_argument("no component definitions");
  if(max_depth<1)throw std::invalid_argument("hybrid host grid depth must be positive");
  return new Fast(configs,count,weights,local,pme_refresh,background!=0,partial!=0,
                  nullptr,nullptr,tolerance_K,max_depth,repulsion_kBT,true);
 }catch(const std::exception& e){fast_error=e.what();return nullptr;}
}
int poremc_fast_add_component(void* p,size_t species,const double* coordinates,int raw){
 try{static_cast<Fast*>(p)->add_particle(species,coordinates,raw!=0);return 0;}
 catch(const std::exception& e){fast_error=e.what();return -1;}
}
int poremc_fast_add(void* p,const double* x){return poremc_fast_add_component(p,0,x,0);}
int poremc_fast_add_raw(void* p,const double* x){return poremc_fast_add_component(p,0,x,1);}
size_t poremc_fast_count(void* p){return static_cast<Fast*>(p)->particles.size();}
int poremc_fast_counts(void* p,uint64_t* counts){
 const auto& s=*static_cast<Fast*>(p);
 for(size_t i=0;i<s.members.size();++i)counts[i]=s.members[i].size();
 return 0;
}
int poremc_fast_set_activities(void* p,const double* activities){
 try{
  auto& s=*static_cast<Fast*>(p);
  for(size_t i=0;i<s.molecules.size();++i)
   if(!std::isfinite(activities[i])||activities[i]<0.||(!activities[i]&&!s.members[i].empty()))
    throw std::invalid_argument("invalid activity or occupied zero-activity component");
  s.invalidate_exchange();
  for(size_t i=0;i<s.molecules.size();++i)s.molecules[i].z=activities[i];
  return 0;
 }catch(const std::exception& e){fast_error=e.what();return -1;}
}
uint64_t poremc_fast_step_count(void* p){return static_cast<Fast*>(p)->steps;}
int poremc_fast_export_particles(void* p,uint64_t* species,double* xyz){
 const auto& s=*static_cast<Fast*>(p);
 for(size_t i=0;i<s.particles.size();++i){
  if(species)species[i]=s.particle_type[i];
  xyz=std::copy(s.particles[i].begin(),s.particles[i].end(),xyz);
 }
 return 0;
}
int poremc_fast_positions(void* p,double* out){
 if(static_cast<Fast*>(p)->molecules.size()!=1){fast_error="positions requires a single component";return -1;}
 return poremc_fast_export_particles(p,nullptr,out);
}
uint64_t poremc_fast_guest_updates(void* p){return static_cast<Fast*>(p)->guest_updates;}
int poremc_fast_counters(void* p,uint64_t* out){auto& s=*static_cast<Fast*>(p);std::copy(s.counters.begin(),s.counters.end(),out);return 0;}
int poremc_fast_run_replicas(void* const* handles,size_t count,uint64_t burn,uint64_t steps,uint64_t every,
                             uint64_t* counts,double* energies,int record,double* timing){
 try{
  Fast::run_devices(handles,count,burn,steps,every,counts,record?energies:nullptr,timing);
  return 0;
 }catch(const std::exception& e){fast_error=e.what();return -1;}
}
int poremc_fast_run_components(void* p,uint64_t burn,uint64_t steps,uint64_t every,uint64_t* counts,
                               double* energies,int record,double* timing){
 try{
  if(every==0)throw std::invalid_argument("sample_every is zero");
  auto& s=*static_cast<Fast*>(p);
  if(s.device_loop){Fast::run_devices(&p,1,burn,steps,every,counts,record?energies:nullptr,timing);return 0;}
  const auto start=std::chrono::steady_clock::now();
  for(uint64_t i=0;i<burn;++i)s.step();
  const auto production=std::chrono::steady_clock::now();
  uint64_t out=0;
  for(uint64_t i=0;i<steps;++i){
   s.step();
   if((i+1)%every==0){
    poremc_fast_counts(p,counts+out*s.members.size());
    if(record)energies[out]=(s.cavity||s.dense_ewald)?s.dense_energy:s.total_energy();
    ++out;
   }
  }
  const auto end=std::chrono::steady_clock::now();
  timing[0]=std::chrono::duration<double>(end-production).count();
  timing[1]=std::chrono::duration<double>(production-start).count();
  return 0;
 }catch(const std::exception& e){fast_error=e.what();return -1;}
}
int poremc_fast_run(void* p,uint64_t burn,uint64_t steps,uint64_t every,
                   uint64_t* counts,double* energies,int record,double* timing){
 if(static_cast<Fast*>(p)->molecules.size()!=1){fast_error="use run_components for mixtures";return -1;}
 return poremc_fast_run_components(p,burn,steps,every,counts,energies,record,timing);
}
int poremc_fast_total_energy(void*p,double*out){try{*out=static_cast<Fast*>(p)->total_energy();return 0;}catch(const std::exception&e){fast_error=e.what();return -1;}}
int poremc_fast_restore_dense_energy(void* p,double energy){
 try{
  if(!p||!std::isfinite(energy))throw std::invalid_argument("invalid dense energy checkpoint");
  auto& s=*static_cast<Fast*>(p);
  if(!s.cavity&&!s.dense_ewald)throw std::invalid_argument("dense energy requires dense sampling");
  const double exact=s.total_energy();
  if(!std::isfinite(exact)||std::abs(exact-energy)>1e-7+1e-11*std::abs(exact))
   throw std::invalid_argument("dense checkpoint energy disagrees with the configuration");
  s.dense_energy=energy;
  return 0;
 }catch(const std::exception& e){fast_error=e.what();return -1;}
}
size_t poremc_fast_rng(void*p,char*buffer,size_t capacity){auto&s=*static_cast<Fast*>(p);std::ostringstream stream;if(s.device_loop)stream<<"Philox-v1 "<<s.device_seed<<" "<<s.steps;else stream<<s.rng;std::string state=stream.str();if(buffer&&capacity>=state.size()+1)std::memcpy(buffer,state.c_str(),state.size()+1);return state.size()+1;}
int poremc_fast_restore_bookkeeping(void*p,const char*state,uint64_t steps,const uint64_t*counters){try{auto&s=*static_cast<Fast*>(p);std::istringstream stream(state);
 if(s.device_loop){
  std::string version;uint64_t counter=0;
  if(!(stream>>version>>s.device_seed>>counter)||version!="Philox-v1"||counter!=steps)
   throw std::invalid_argument("invalid Philox checkpoint state");
 }else if(!(stream>>s.rng))throw std::invalid_argument("invalid mt19937_64 checkpoint state");s.invalidate_exchange();s.steps=steps;std::copy(counters,counters+10,s.counters.begin());return 0;}catch(const std::exception&e){fast_error=e.what();return -1;}}
size_t poremc_fast_longrange_state(void*p,char*buffer,size_t capacity){
 try{auto&s=*static_cast<Fast*>(p);std::string state="none";
  if(s.device_loop&&s.longrange)state=s.longrange->serialize();
  else if(s.longrange){
   std::ostringstream out;out<<std::setprecision(17)<<"PoreMC-FastEwald-v3\n"<<std::quoted(s.longrange->serialize())<<'\n'<<s.particle_charge.size()<<'\n';
   for(const auto&v:s.particle_charge){
    // Keep v3 disk checkpoints readable by releases that expect dense direct
    // spectra. Zero modes are materialized only on output, never in RAM.
    const auto zero_modes=(s.longrange->config().method==0 && v.modes.empty())
                          ?s.longrange->stats().modes:0;
    out<<v.charge<<' '<<v.squared_charge<<' '<<(zero_modes?zero_modes:v.modes.size())<<' '<<v.indices.size()<<'\n';
    if(zero_modes)for(size_t i=0;i<zero_modes;++i)out<<"0 0\n";
    else for(const auto&z:v.modes)out<<z.real()<<' '<<z.imag()<<'\n';
    for(size_t j=0;j<v.indices.size();++j)out<<v.indices[j]<<' '<<v.values[j]<<'\n';
   }
   state=out.str();
  }
  if(buffer&&capacity>=state.size()+1)std::memcpy(buffer,state.c_str(),state.size()+1);return state.size()+1;
 }catch(const std::exception&e){fast_error=e.what();return 0;}
}
int poremc_fast_restore_longrange(void*p,const char*state){
 try{auto&s=*static_cast<Fast*>(p);if(!state)throw std::invalid_argument("null reciprocal checkpoint");
  s.invalidate_exchange();
  if(s.longrange){
   std::istringstream in(state);std::string version;std::getline(in,version);
   if(version=="PoreMC-FastEwald-v3"){
    std::string core;size_t count=0;in>>std::quoted(core)>>count;
    if(count!=s.particle_charge.size())throw std::invalid_argument("reciprocal particle count mismatch");
    std::vector<poremc::ChargeContribution> items(count);
    for(size_t i=0;i<count;++i){
     auto&v=items[i];size_t modes=0,entries=0;in>>v.charge>>v.squared_charge>>modes>>entries;
     // Earlier direct-Ewald checkpoints stored explicit zero modes for an
     // uncharged guest. Consume and verify them before canonicalizing.
     const bool uncharged=s.longrange->config().method==0 && s.particle_charge[i].modes.empty();
     if(uncharged && (v.charge!=0. || v.squared_charge!=0.))
      throw std::invalid_argument("uncharged checkpoint particle has nonzero charge");
     const bool legacy_zero=uncharged && modes!=0 && modes==s.longrange->stats().modes;
     if((!legacy_zero && modes!=s.particle_charge[i].modes.size())||entries!=s.particle_charge[i].indices.size())throw std::invalid_argument("reciprocal contribution shape mismatch");
     v.indices.resize(entries);v.values.resize(entries);
     if(legacy_zero){
      for(size_t j=0;j<modes;++j){double re=0,im=0;in>>re>>im;
       if(re!=0. || im!=0.)throw std::invalid_argument("uncharged checkpoint particle has nonzero modes");}
     }else{v.modes.resize(modes);for(auto&z:v.modes){double re=0,im=0;in>>re>>im;z={re,im};}}
     for(size_t j=0;j<entries;++j)in>>v.indices[j]>>v.values[j];
    }
    if(!in)throw std::invalid_argument("truncated reciprocal particle checkpoint");
    s.longrange->restore(core);s.particle_charge=std::move(items);
   }else s.longrange->restore(state);
  }
  else if(std::string(state)!="none")throw std::invalid_argument("reciprocal state supplied to a finite-range engine");
  return 0;
 }catch(const std::exception&e){fast_error=e.what();return -1;}
}
size_t poremc_fast_longrange_info(void*p,char*buffer,size_t capacity){
 try{auto&s=*static_cast<Fast*>(p);std::ostringstream out;
  if(!s.longrange)out<<"{\"method\":\"none\",\"backend\":\"none\"}";
  else{auto st=s.longrange->stats();
   if(s.device_loop){
    st.resident_trials=s.device_stats.reciprocal;st.resident_commits=s.device_stats.accepted;
    st.gpu_batches=s.device_stats.launches;
   }
   out<<"{\"method\":\""<<(s.coulomb==3?"pme":"ewald")<<"\",\"backend\":\""<<(s.device_loop?"cuda-dense":s.longrange->backend_name())<<"\""
    <<",\"host_builds\":"<<st.host_builds<<",\"contributions\":"<<st.contributions
    <<",\"candidate_batches\":"<<st.candidate_batches<<",\"candidates\":"<<st.candidates
    <<",\"accepted_commits\":"<<st.accepted_commits<<",\"fft_transforms\":"<<st.fft_transforms
    <<",\"gpu_fft_transforms\":"<<st.gpu_fft_transforms
    <<",\"gpu_batches\":"<<st.gpu_batches<<",\"gpu_selected_structures\":"<<st.gpu_selected_structures<<",\"device\":"<<std::quoted(s.device_loop?poremc_short_cuda_device(s.short_range_cuda.get()):s.longrange->device_name())<<",\"modes\":"<<st.modes<<",\"full_modes\":"<<st.full_modes
    <<",\"half_spectrum\":"<<(s.longrange->config().half_spectrum?"true":"false")
    <<",\"pme_refresh\":"<<s.longrange->config().pme_refresh<<",\"pme_pending_nodes\":"<<st.pme_pending_nodes
    <<",\"resident_trials\":"<<st.resident_trials<<",\"resident_commits\":"<<st.resident_commits
    <<",\"k_cutoff\":"<<s.longrange->config().k_cutoff<<",\"host_grid_builds\":"<<st.host_grid_builds
    <<",\"host_field_evaluations\":"<<st.host_field_evaluations<<",\"mesh_points\":"<<st.mesh_points<<"}";
  }
  std::string info=out.str();if(buffer&&capacity>=info.size()+1)std::memcpy(buffer,info.c_str(),info.size()+1);return info.size()+1;
 }catch(const std::exception&e){fast_error=e.what();return 0;}
}
int poremc_fast_short_range_enable(void* p,const char* library,size_t min_batch){
 try{
  if(!p||!min_batch)throw std::invalid_argument("CUDA short-range requires a positive minimum batch");
  auto& sim=*static_cast<Fast*>(p);
  if((sim.cavity||sim.dense_ewald)&&!sim.device_loop&&!sim.device_cbmc)
   throw std::invalid_argument("select dense_kernel=cuda for CUDA Dense");
  if(sim.gridfree)throw std::invalid_argument("delayed-direct uses CPU short-range evaluation");
  if(sim.has_host_mlp)
   throw std::invalid_argument("host MLP requires CPU short-range evaluation");
  if(sim.molecules.front().host_grid&&sim.molecules.front().host_grid->config().adaptive_max_depth)
   throw std::invalid_argument("adaptive host grid requires CPU short-range evaluation");
  if(sim.short_range_cuda||sim.steps||!sim.particles.empty())
   throw std::invalid_argument("select CUDA short-range before starting a simulation");
  auto* context=poremc_short_cuda_create(sim.host,library);
  if(!context)throw std::runtime_error(poremc_last_error());
  sim.short_range_cuda.reset(context);
  if(sim.device_loop&&poremc_short_cuda_dense(&context,nullptr,1))throw std::runtime_error(poremc_last_error());
  sim.short_range_min_batch=min_batch;
  if(poremc_short_cuda_has_grid(context)){
   std::vector<PoreMCCudaGridField> fields;
   for(auto& plan:sim.molecules){
    PoreMCCudaHostGrid grid{};
    if(plan.host_grid&&plan.host_grid->cuda_view(grid,fields)&&poremc_short_cuda_add_grid(context,&grid,&plan.cuda_grid))
     throw std::runtime_error(poremc_last_error());
   }
  }
  if(sim.device_loop&&sim.dense_ewald&&sim.mol->cuda_grid==std::numeric_limits<size_t>::max())
   throw std::runtime_error("CUDA Dense requires a packed reference grid");
  return 0;
 }catch(const std::exception& error){fast_error=error.what();return -1;}
}
size_t poremc_fast_short_range_info(void* p,char* buffer,size_t capacity){
 try{
  if(!p)throw std::invalid_argument("closed FastGCMC instance");
  const auto& sim=*static_cast<Fast*>(p);
  std::ostringstream out;
  if(sim.short_range_cuda){
   out<<"{\"backend\":\"cuda\",\"device\":"<<std::quoted(poremc_short_cuda_device(sim.short_range_cuda.get()))
      <<",\"min_batch\":"<<sim.short_range_min_batch
      <<",\"framework_batches\":"<<sim.cuda_framework_batches
      <<",\"guest_batches\":"<<sim.cuda_guest_batches
      <<",\"guest_uploads\":"<<sim.cuda_guest_uploads
      <<",\"guest_upload_bytes\":"<<sim.cuda_guest_upload_bytes
      <<",\"overlapped_small_batches\":"<<sim.cuda_overlap_batches
      <<",\"rigid_delete_cache_enabled\":"<<int(sim.use_delete_cache)
      <<",\"rigid_delete_cache_hits\":"<<sim.delete_hits<<",\"rigid_delete_cache_misses\":"<<sim.delete_misses
      <<",\"exchange_lookahead\":"<<sim.exchange_limit<<",\"exchange_prefetch_batches\":"<<sim.prefetch_batches
      <<",\"exchange_prefetch_candidates\":"<<sim.prefetch_sites<<",\"exchange_prefetch_hits\":"<<sim.prefetch_hits
      <<",\"spatial_enabled\":"<<int(sim.use_spatial)<<",\"spatial_tested\":"<<sim.spatial_tested
      <<",\"spatial_skipped\":"<<sim.spatial_skipped<<",\"spatial_realized_rejects\":"<<sim.spatial_actual
      <<",\"proven_reject_enabled\":"<<int(sim.use_reject_bound)<<",\"bound_tested\":"<<sim.bound_tested
      <<",\"bound_reciprocal_skipped\":"<<sim.bound_skipped<<",\"bound_realized_rejects\":"<<sim.bound_actual
      <<",\"reference_grid_batches\":"<<sim.cuda_grid_batches
      <<",\"reference_grid_site_lookups\":"<<sim.cuda_grid_site_lookups;
   if(sim.device_loop){
    const auto& d=sim.device_stats;
    out<<",\"dense_run\":{\"attempts\":"<<d.attempts<<",\"accepted\":"<<d.accepted
       <<",\"kernel_launches\":"<<d.launches<<",\"stream_syncs\":"<<d.synchronizations
       <<",\"h2d_bytes\":"<<d.uploaded<<",\"d2h_bytes\":"<<d.downloaded
       <<",\"cached_pair_reads\":"<<d.cached_reads<<",\"grid_sites\":"<<d.grid_sites
       <<",\"exact_host_calls\":"<<d.exact<<",\"reciprocal_trials\":"<<d.reciprocal
       <<",\"replicas_per_launch\":"<<d.replicas<<",\"reused_state\":"<<(d.reused?"true":"false")
       <<",\"rebases\":"<<d.rebases<<'}';
   }
   out<<'}';
  }else out<<"{\"backend\":\"cpu\"}";
  auto info=out.str();
  if(buffer&&capacity>=info.size()+1)std::memcpy(buffer,info.c_str(),info.size()+1);
  return info.size()+1;
 }catch(const std::exception& error){fast_error=error.what();return 0;}
}
int poremc_fast_probe_sites(void* p,size_t species,size_t exclude,size_t i,const double* prefix,
                            size_t batches,const double* trials,int reference,double* out){
 try{
  auto& s=*static_cast<Fast*>(p);
  s.select(species);
  if(reference&&!s.reference_cbmc)throw std::invalid_argument("surrogate probes require a reference CBMC mode");
  if(i>=s.mol->A)throw std::invalid_argument("prefix length must be below atom count");
  if(exclude!=std::numeric_limits<size_t>::max()&&exclude>=s.particles.size())
   throw std::invalid_argument("excluded molecule index is out of range");
  if(!batches)return 0;
  std::vector<double> pre;
  if(i)pre.assign(prefix,prefix+3*i);
  std::vector<double> xyz(trials,trials+3*batches),energies;
  s.site_energies(s.cached_environment(exclude),pre,i,xyz,energies,nullptr,reference!=0);
  std::copy(energies.begin(),energies.end(),out);
  return 0;
 }catch(const std::exception& e){fast_error=e.what();return -1;}
}
int poremc_fast_probe_molecules(void* p,size_t species,size_t exclude,size_t batches,
                                const double* trials,int reference,double* out){
 try{
  auto& s=*static_cast<Fast*>(p);
  s.select(species);
  if(reference&&!s.reference_cbmc)throw std::invalid_argument("surrogate probes require a reference CBMC mode");
  if(exclude!=std::numeric_limits<size_t>::max()&&exclude>=s.particles.size())
   throw std::invalid_argument("excluded molecule index is out of range");
  if(!batches)return 0;
  std::vector<double> energies;
  void* env=s.cached_environment(exclude);
  if(reference)s.surrogate_molecule_energies(env,trials,batches,energies);
  else s.molecule_energies(env,trials,batches,energies);
  std::copy(energies.begin(),energies.end(),out);
  return 0;
 }catch(const std::exception& e){fast_error=e.what();return -1;}
}
int poremc_fast_site_energies(void* p,size_t exclude,size_t i,const double* prefix,size_t batches,const double* trials,double* out){
 return poremc_fast_probe_sites(p,0,exclude,i,prefix,batches,trials,0,out);
}
int poremc_fast_molecule_energies(void* p,size_t exclude,size_t batches,const double* trials,double* out){
 return poremc_fast_probe_molecules(p,0,exclude,batches,trials,0,out);
}
int poremc_fast_surrogate_site_energies(void* p,size_t exclude,size_t i,const double* prefix,size_t batches,const double* trials,double* out){
 return poremc_fast_probe_sites(p,0,exclude,i,prefix,batches,trials,1,out);
}
int poremc_fast_surrogate_molecule_energies(void* p,size_t exclude,size_t batches,const double* trials,double* out){
 return poremc_fast_probe_molecules(p,0,exclude,batches,trials,1,out);
}
int poremc_fast_host_mlp_set(void* p,size_t species,size_t width,const double* input_weights,
                            const double* hidden_bias,const double* output_weights,
                            const double* output_bias,double cap_K){
 try{
  if(!p)throw std::invalid_argument("closed FastGCMC instance");
  auto& s=*static_cast<Fast*>(p);
  if(!s.delayed_acceptance||s.gridfree||s.dense_ewald||s.short_range_cuda||
     (s.longrange&&(s.longrange->config().method!=0||s.longrange->config().backend!=0)))
   throw std::invalid_argument("host MLP requires grid-based delayed acceptance and a CPU direct target");
  if(s.steps||!s.particles.empty())
   throw std::invalid_argument("attach the host MLP before starting or adding particles");
  auto& molecule=s.molecules.at(species);
  if(molecule.host_mlp)throw std::invalid_argument("host MLP is already set for this species");
  molecule.host_mlp=std::make_unique<const HostMLP>(
    molecule.A,width,input_weights,hidden_bias,output_weights,output_bias,cap_K);
  s.has_host_mlp=true;
  return 0;
 }catch(const std::exception& e){fast_error=e.what();return -1;}
}
int poremc_fast_host_site_energies(void* p,size_t species,size_t site,size_t batches,
                                  const double* xyz,int mode,double* out){
 try{
  if(!p)throw std::invalid_argument("closed FastGCMC instance");
  const auto& s=*static_cast<Fast*>(p);
  const auto& molecule=s.molecules.at(species);
  if(mode<0||mode>2)throw std::invalid_argument("unknown host site energy mode");
  if(mode!=0&&!molecule.host_grid)throw std::invalid_argument("host reference energies require a reference grid");
  if(site>=molecule.A)throw std::invalid_argument("host site is out of range");
  if(!batches)return 0;
  if(!xyz||!out||batches>std::numeric_limits<size_t>::max()/3||
     !std::all_of(xyz,xyz+3*batches,[](double v){return std::isfinite(v);}))
   throw std::invalid_argument("invalid host site coordinates");
  if(mode==1){
   molecule.host_grid->batch_energy(batches,1,xyz,site,out);
   return 0;
  }
  if(poremc_query_energy(molecule.host_sites[site].get(),batches,xyz,out))
   throw std::runtime_error(poremc_last_error());
  for(size_t i=0;i<batches;++i){
   const auto* position=xyz+3*i;
   if(s.longrange&&molecule.charge[site]!=0.)
    out[i]+=s.longrange->host_insertion_energy(1,position,&molecule.charge[site]);
   if(mode==2)out[i]-=molecule.host_grid->site_energy(site,position);
  }
  return 0;
 }catch(const std::exception& e){fast_error=e.what();return -1;}
}
int poremc_fast_host_residual_sites(void* p,size_t species,size_t site,size_t batches,
                                    const double* xyz,double* out){
 return poremc_fast_host_site_energies(p,species,site,batches,xyz,2,out);
}
int poremc_fast_host_site_differentials(void* p,size_t species,size_t site,size_t batches,
                                       const double* xyz,double* energy,double* gradient,
                                       double* laplacian,uint8_t* interior){
 try{
  if(!p)throw std::invalid_argument("closed FastGCMC instance");
  const auto& s=*static_cast<Fast*>(p);
  const auto& molecule=s.molecules.at(species);
  if(!molecule.host_grid)throw std::invalid_argument("host site differentials require a reference grid");
  if(site>=molecule.A)throw std::invalid_argument("host site is out of range");
  if(!batches)return 0;
  if(!xyz||!energy||!gradient||!laplacian||!interior||batches>std::numeric_limits<size_t>::max()/3||
     !std::all_of(xyz,xyz+3*batches,[](double v){return std::isfinite(v);}))
   throw std::invalid_argument("invalid host differential coordinates or output");
  for(size_t i=0;i<batches;++i){
   const auto field=molecule.host_grid->site_differential(site,xyz+3*i);
   energy[i]=field.energy;
   std::copy(field.gradient.begin(),field.gradient.end(),gradient+3*i);
   laplacian[i]=field.laplacian;
   interior[i]=field.interior;
  }
  return 0;
 }catch(const std::exception& e){fast_error=e.what();return -1;}
}
int poremc_fast_host_mlp_predict(void* p,size_t species,size_t batches,const double* xyz,double* out){
 try{
  if(!p)throw std::invalid_argument("closed FastGCMC instance");
  const auto& s=*static_cast<Fast*>(p);
  const auto& molecule=s.molecules.at(species);
  if(!molecule.host_mlp)throw std::invalid_argument("species has no host MLP");
  if(!batches)return 0;
  const size_t stride=3*molecule.A;
  if(!xyz||!out||batches>std::numeric_limits<size_t>::max()/stride||
     !std::all_of(xyz,xyz+stride*batches,[](double v){return std::isfinite(v);}))
   throw std::invalid_argument("invalid host MLP coordinates");
  for(size_t i=0;i<batches;++i){
   out[i]=molecule.host_mlp->energy(xyz+stride*i,s.inv);
   if(!std::isfinite(out[i]))throw std::invalid_argument("host MLP coordinates exceed the numeric range");
  }
  return 0;
 }catch(const std::exception& e){fast_error=e.what();return -1;}
}
int poremc_fast_acceleration_counters(void*p,uint64_t*out){if(!p||!out)return -1;auto&s=*static_cast<Fast*>(p);std::copy(s.acceleration_counters.begin(),s.acceleration_counters.end(),out);return 0;}
int poremc_fast_restore_acceleration_counters(void*p,const uint64_t*in){if(!p||!in)return -1;auto&s=*static_cast<Fast*>(p);std::copy(in,in+20,s.acceleration_counters.begin());return 0;}
size_t poremc_fast_acceleration_info(void*p,char*buffer,size_t capacity){
 try{auto&s=*static_cast<Fast*>(p);std::ostringstream out;
  const char* selected="not_used";

  if(s.reference_cbmc){
   selected="cpu";
   if(s.device_loop)selected="cuda-dense";
   else if(s.longrange&&s.longrange->resident())selected="cuda-resident";
   else if(s.longrange&&std::string(s.longrange->backend_name())=="cuda-tensor")selected="cuda-tensor-sf/cpu-residual";
  }
  const bool single=s.reference_cbmc&&!s.delayed_acceptance;
  const char* evaluated_key=single?"reference_proposals":"stage1_evaluated";
  const char* passed_key=single?"proposals_reaching_exact":"stage1_passed";
  const char* accepted_key=single?"accepted":"stage2_accepted";
  out<<"{\"rigid_proposal\":\""<<(s.cavity||s.dense_ewald?"cavity":s.host_pose?"host-pose":s.factorized_rigid?"factorized":"whole")<<"\",\"sampling_mode\":\""<<(s.dense_ewald?"dense-ewald":s.cavity?"dense":single?"reference-mh":s.gridfree?"delayed-direct":s.delayed_acceptance?"delayed":"exact")<<"\",\"selected_correction_backend\":\""<<selected<<"\",\"grid_root_bias\":"<<s.root_bias;
  if(s.dense_ewald){
   out<<",\"cavity\":{\"side\":"<<DenseCavity::side<<",\"kernel\":\""<<(s.device_loop?"cuda":s.device_cbmc?"cuda-cbmc":s.ewald_real?"cpp":"reference")
      <<"\",\"cached_pairs\":"<<(s.device_loop||(s.ewald_real&&s.particles.size()<=DenseEwaldReal::limit)?"true":"false")<<",\"tracked_energy_K\":"
      <<std::setprecision(17)<<s.dense_energy<<",\"rebase_steps\":16384,\"species\":[";
   for(size_t i=0;i<s.molecules.size();++i){
    const auto& plan=s.molecules[i];
    const auto& mask=*plan.ewald_cavity;
    if(i)out<<',';
    out<<"{\"eligible\":"<<mask.initial<<",\"available\":"<<mask.available
       <<",\"radius_A\":"<<.88*plan.cavity_diameter<<"}";
   }
   out<<"]}";
  }
  if(s.cavity){
   const auto& c=*s.cavity;
   out<<",\"cavity\":{\"side\":"<<c.side<<",\"kernel\":\""<<(s.device_loop?"cuda":!s.dense?"reference":s.dense->rust?"rust":"cpp")
      <<"\",\"eligible\":"<<c.initial<<",\"available\":"<<c.available
      <<",\"available_fraction\":"<<std::setprecision(17)<<double(c.available)/c.volume
      <<",\"bias\":"<<c.bias<<",\"radius_sigma\":0.88,\"threshold_kBT\":0.5"
      <<",\"tracked_energy_K\":"<<s.dense_energy<<",\"rebase_steps\":16384}}";
   const std::string info=out.str();
   if(buffer&&capacity>=info.size()+1)std::memcpy(buffer,info.c_str(),info.size()+1);
   return info.size()+1;
  }
  if(s.host_pose){out<<",\"host_pose_guide\":{\"position_shape\":[16,16,16],\"cos_theta_bins\":4,\"azimuth_bins\":8,\"bins_per_guided_species\":"<<s.pose_bins<<",\"bias\":"<<s.pose_fraction()<<",\"guided_species\":[";
   bool first=true;for(size_t i=0;i<s.molecules.size();++i)if(!s.molecules[i].pose_cdf.empty()){
    if(!first)out<<',';out<<i;first=false;}out<<"]}";}
  bool first_model=true;
  for(size_t i=0;i<s.molecules.size();++i){
   const auto* model=s.molecules[i].host_mlp.get();
   if(!model)continue;
   if(first_model)out<<",\"host_mlp\":{\"activation\":\"tanh\",\"species\":[";
   else out<<',';
   out<<"{\"index\":"<<i<<",\"width\":"<<model->width<<",\"cap_K\":"<<model->cap<<'}';
   first_model=false;
  }
  if(!first_model)out<<"]}";
  out<<",\"stages\":{";
  const char*names[5]={"insert","delete","translate","rotate","regrow"};
  uint64_t evaluated=0,passed=0,exact=0,accepted=0;
  for(size_t m=0;m<5;++m){auto*c=s.acceleration_counters.data()+4*m;if(m)out<<',';
   out<<'\"'<<names[m]<<"\":{\""<<evaluated_key<<"\":"<<c[0]<<",\""<<passed_key<<"\":"<<c[1]<<",\"exact_evaluations\":"<<c[2]<<",\""<<accepted_key<<"\":"<<c[3]<<'}';
   evaluated+=c[0];passed+=c[1];exact+=c[2];accepted+=c[3];
  }
  out<<"},\""<<evaluated_key<<"\":"<<evaluated<<",\""<<passed_key<<"\":"<<passed<<",\"exact_evaluations\":"<<exact<<",\""<<accepted_key<<"\":"<<accepted;
  if(s.gridfree)out<<",\"reference_host\":\"direct-lj-uniform-shell\",\"reference_cutoff_A\":"<<s.near_cutoff;
  if(s.reference_cbmc&&!s.gridfree){
   poremc::HostGridStats st;
   for(const auto& m:s.molecules){
    const auto g=m.host_grid->stats();
    st.builds+=g.builds;
    st.cache_loads+=g.cache_loads;
    st.cache_writes+=g.cache_writes;
    st.lookups+=g.lookups;
    st.cubic_lookups+=g.cubic_lookups;
    st.linear_lookups+=g.linear_lookups;
    st.boltzmann_lookups+=g.boltzmann_lookups;
    st.exact_fallbacks+=g.exact_fallbacks;
    st.lj_fields+=g.lj_fields;
    st.site_types+=g.site_types;
    st.bytes+=g.bytes;
    st.steep_cells+=g.steep_cells;
    st.raw_field_builds+=g.raw_field_builds;
    st.raw_field_loads+=g.raw_field_loads;
    st.real_space_full_nodes+=g.real_space_full_nodes;
    st.real_space_evaluated_nodes+=g.real_space_evaluated_nodes;
    st.real_space_query_seconds+=g.real_space_query_seconds;
    st.real_space_field_seconds+=g.real_space_field_seconds;
    st.adaptive_leaves+=g.adaptive_leaves;
    st.adaptive_refined_cells+=g.adaptive_refined_cells;
    st.adaptive_depth_reached=std::max(st.adaptive_depth_reached,g.adaptive_depth_reached);
    st.adaptive_probes+=g.adaptive_probes;
    st.adaptive_terminal_cells+=g.adaptive_terminal_cells;
    st.hybrid_base_lookups+=g.hybrid_base_lookups;
    st.hybrid_fine_lookups+=g.hybrid_fine_lookups;
    st.hybrid_symmetry_reuses+=g.hybrid_symmetry_reuses;
    st.mesh_points=g.mesh_points;
   }
   const auto& grid=*s.molecules.front().host_grid;
   out<<",\"host_grid\":{\"builds\":"<<st.builds<<",\"cache_loads\":"<<st.cache_loads<<",\"cache_writes\":"<<st.cache_writes
   <<",\"raw_field_builds\":"<<st.raw_field_builds<<",\"raw_field_loads\":"<<st.raw_field_loads
   <<",\"real_space_full_nodes\":"<<st.real_space_full_nodes<<",\"real_space_evaluated_nodes\":"<<st.real_space_evaluated_nodes
   <<",\"real_space_query_seconds\":"<<st.real_space_query_seconds<<",\"real_space_field_seconds\":"<<st.real_space_field_seconds
   <<",\"lookups\":"<<st.lookups<<",\"cubic_lookups\":"<<st.cubic_lookups<<",\"linear_lookups\":"<<st.linear_lookups<<",\"boltzmann_lookups\":"<<st.boltzmann_lookups<<",\"exact_fallbacks\":"<<st.exact_fallbacks
   <<",\"steep_interpolation\":\""<<(grid.config().steep_interpolation==1?"boltzmann":"linear")<<"\",\"reference_cap_K\":"<<grid.config().surrogate_cap
   <<",\"mesh_points\":"<<st.mesh_points<<",\"lj_fields\":"<<st.lj_fields<<",\"site_types\":"<<st.site_types<<",\"bytes\":"<<st.bytes<<",\"steep_cells\":"<<st.steep_cells;
   if(grid.config().adaptive_max_depth){
    out<<",\"layout\":\""<<(grid.config().adaptive_hybrid?"hybrid-octree":"adaptive-octree")
       <<"\",\"adaptive_leaves\":"<<st.adaptive_leaves
       <<",\"adaptive_refined_cells\":"<<st.adaptive_refined_cells
       <<",\"adaptive_depth_reached\":"<<st.adaptive_depth_reached
       <<",\"adaptive_probes\":"<<st.adaptive_probes
       <<",\"adaptive_terminal_cells\":"<<st.adaptive_terminal_cells;
    if(grid.config().adaptive_hybrid)
     out<<",\"hybrid_base_lookups\":"<<st.hybrid_base_lookups
        <<",\"hybrid_fine_lookups\":"<<st.hybrid_fine_lookups
        <<",\"hybrid_symmetry_reuses\":"<<st.hybrid_symmetry_reuses;
   }
   out<<"}";}
  out<<'}';auto info=out.str();if(buffer&&capacity>=info.size()+1)std::memcpy(buffer,info.c_str(),info.size()+1);return info.size()+1;
 }catch(const std::exception&e){fast_error=e.what();return 0;}
}
}
