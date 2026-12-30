// Immutable periodic host fields for reference-potential CBMC.
// The physical target is corrected separately; no physical energy is capped.
#include "host_grid.h"
#include "adaptive_host_grid.h"
#include "host_grid_differential.h"
#include "hybrid_host_grid.h"
#include "host_grid_interp.h"
#include "host_grid_mask.h"
#include <algorithm>
#include <array>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <utility>
#include <vector>
#ifdef _WIN32
#define NOMINMAX
#include <filesystem>
#include <io.h>
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

extern "C" {
void* poremc_query_create(void*,std::size_t,const double*,const double*,const double*);
void poremc_query_destroy(void*);
int poremc_query_energy(void*,std::size_t,const double*,double*);
const char* poremc_last_error();
}

namespace poremc {
namespace {
using Query=std::unique_ptr<void,void(*)(void*)>;
Query make_query(void* env,double s,double e,double q) {
  Query result(poremc_query_create(env,1,&s,&e,&q),poremc_query_destroy);
  if(!result)throw std::runtime_error(poremc_last_error());
  return result;
}
std::uint64_t checksum(const void* ptr,std::size_t bytes,std::uint64_t h=14695981039346656037ull) {
  const auto* p=static_cast<const unsigned char*>(ptr);
  for(std::size_t i=0;i<bytes;++i){h^=p[i];h*=1099511628211ull;}
  return h;
}
template<class T> bool read_scalar(std::istream& s,T& x) {
  return bool(s.read(reinterpret_cast<char*>(&x),sizeof(T)));
}
// The accepted PMCHG061 layout is independent of the C++ stream ABI.  Use
// an exclusively created sibling file so an incomplete or racing writer
// never exposes its payload at the requested path.
class GridCacheWriter {
 public:
  explicit GridCacheWriter(const std::string& destination) : path_(destination) {
#ifdef _WIN32
    auto target = std::filesystem::u8path(path_);
    auto parent = target.has_parent_path() ? target.parent_path() : std::filesystem::path(L".");
    std::filesystem::create_directories(parent);
    wchar_t name[MAX_PATH];
    if (!GetTempFileNameW(parent.c_str(), L"phg", 0, name))
      throw std::runtime_error("cannot create temporary host grid in " + path_);
    temporary_ = std::filesystem::path(name).u8string();
    stream_ = _wfopen(name, L"wb");
    if (!stream_) {
      const int error = errno;
      DeleteFileW(name);
      fail("open", error);
    }
#else
    const auto slash = path_.find_last_of('/');
    const std::string directory = slash == std::string::npos ? "" : path_.substr(0, slash + 1);
    // Preserve the native API's recursive directory creation.  Avoid
    // std::filesystem on the Linux HPC path, including the rename step.
    for (size_t i = 1; i < directory.size(); ++i) {
      if (directory[i] == '/' && directory[i - 1] != '/') {
        const std::string component = directory.substr(0, i);
        if (::mkdir(component.c_str(), 0777) != 0 && errno != EEXIST)
          fail("create parent directory", errno);
      }
    }
    temporary_ = directory + ".poremc-hg-XXXXXX";
    int fd = ::mkstemp(temporary_.data());
    if (fd < 0) fail("create temporary file", errno);
    stream_ = ::fdopen(fd, "wb");
    if (!stream_) {
      const int error = errno;
      ::close(fd);
      ::unlink(temporary_.c_str());
      fail("open", error);
    }
#endif
  }

  GridCacheWriter(const GridCacheWriter&) = delete;
  GridCacheWriter& operator=(const GridCacheWriter&) = delete;

  ~GridCacheWriter() {
    if (stream_) std::fclose(stream_);
    if (!temporary_.empty()) {
#ifdef _WIN32
      DeleteFileW(std::filesystem::u8path(temporary_).c_str());
#else
      ::unlink(temporary_.c_str());
#endif
    }
  }

  void write(const void* source, size_t bytes, std::uint64_t* hash = nullptr) {
    const auto* data = static_cast<const unsigned char*>(source);
    while (bytes) {
      const size_t n = std::min(bytes, size_t(1) << 20);
      if (std::fwrite(data, 1, n, stream_) != n) fail("write", errno);
      if (hash) *hash = checksum(data, n, *hash);
      data += n;
      bytes -= n;
    }
  }

  template<class T> void scalar(T value) { write(&value, sizeof value); }

  void publish() {
    if (std::fflush(stream_) != 0) fail("flush", errno);
#ifdef _WIN32
    if (::_commit(::_fileno(stream_)) != 0) fail("sync", errno);
#else
    int rc;
    do { rc = ::fsync(::fileno(stream_)); } while (rc != 0 && errno == EINTR);
    if (rc != 0) fail("sync", errno);
#endif
    auto* closing = std::exchange(stream_, nullptr);
    if (std::fclose(closing) != 0) fail("close", errno);
#ifdef _WIN32
    if (!MoveFileExW(std::filesystem::u8path(temporary_).c_str(),
                     std::filesystem::u8path(path_).c_str(),
                     MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
      throw std::runtime_error("host grid cache rename failed: " + path_ +
                               " (Windows error " + std::to_string(GetLastError()) + ")");
#else
    if (::rename(temporary_.c_str(), path_.c_str()) != 0) fail("rename", errno);
#endif
    temporary_.clear();
  }

 private:
  [[noreturn]] void fail(const char* operation, int code) const {
    throw std::runtime_error("host grid cache " + std::string(operation) + " failed for " +
                             path_ + ": " + std::strerror(code ? code : EIO));
  }
  const std::string& path_;
  std::string temporary_;
  std::FILE* stream_ = nullptr;
};

// The lock belongs to the OS file handle and is released on process exit.
// Keep the lock file in place to prevent waiters from locking different inodes.
class FieldLock {
public:
  explicit FieldLock(const std::string& path) {
#ifdef _WIN32
    const auto file=std::filesystem::u8path(path);
    handle_=CreateFileW(file.c_str(),GENERIC_READ|GENERIC_WRITE,FILE_SHARE_READ|FILE_SHARE_WRITE,
                        nullptr,OPEN_ALWAYS,FILE_ATTRIBUTE_NORMAL,nullptr);
    if(handle_==INVALID_HANDLE_VALUE)throw std::runtime_error("cannot open field lock: "+path);
    if(!LockFileEx(handle_,LOCKFILE_EXCLUSIVE_LOCK,0,1,0,&region_)){
      CloseHandle(handle_);
      throw std::runtime_error("cannot acquire field lock: "+path);
    }
#else
    fd_=::open(path.c_str(),O_CREAT|O_RDWR,0666);
    if(fd_<0)throw std::runtime_error("cannot open field lock: "+path);
    int result;
    do{result=::flock(fd_,LOCK_EX);}while(result<0&&errno==EINTR);
    if(result<0){::close(fd_);throw std::runtime_error("cannot acquire field lock: "+path);}
#endif
  }
  FieldLock(const FieldLock&)=delete;
  FieldLock& operator=(const FieldLock&)=delete;
  ~FieldLock(){
#ifdef _WIN32
    CloseHandle(handle_);
#else
    ::close(fd_);
#endif
  }
private:
#ifdef _WIN32
  HANDLE handle_;
  OVERLAPPED region_{};
#else
  int fd_;
#endif
};
}

struct HostGridOrbits {
  std::vector<std::uint32_t> nodes, slot;
};

HostGridOrbitPlan host_grid_orbits(const std::array<double,9>& cell,
                                   const std::array<int,3>& mesh, HostGridSites host) {
  if(!host.count || cell[1]!=0 || cell[2]!=0 || cell[3]!=0 ||
     cell[5]!=0 || cell[6]!=0 || cell[7]!=0) return {};
  std::size_t points=1;
  for(int m:mesh) {
    if(m<4 || points>UINT32_MAX/std::size_t(m)) return {};
    points*=m;
  }
  // Screen candidate isometries against the complete multiset. Rounding is
  // used only to recognize floating-point representations of equivalent sites.
  constexpr std::int64_t scale=std::int64_t(1)<<42;
  using Site=std::array<std::int64_t,4>;
  std::vector<Site> sites;
  std::map<std::array<double,3>,std::int64_t> types;
  for(std::size_t i=0;i<host.count;++i) {
    const auto type=types.emplace(std::array<double,3>{host.sigma[i],host.sqrt_epsilon[i],host.charge[i]},
                                  static_cast<std::int64_t>(types.size())).first->second;
    sites.push_back({std::llround(host.x[i]*scale)%scale,std::llround(host.y[i]*scale)%scale,
                     std::llround(host.z[i]*scale)%scale,type});
  }
  std::sort(sites.begin(),sites.end());
  struct Operation {
    std::array<int,3> axis{0,1,2},sign{1,1,1},shift{};
    std::array<std::int64_t,3> fractional_shift{};
  };
  auto preserves_host=[&](const Operation& op) {
    std::vector<Site> transformed;
    transformed.reserve(sites.size());
    for(const auto& s:sites) {
      Site t=s;
      for(int d=0;d<3;++d)
        t[d]=(op.sign[d]*s[op.axis[d]]+op.fractional_shift[d]+scale)%scale;
      transformed.push_back(t);
    }
    std::sort(transformed.begin(),transformed.end());
    return transformed==sites;
  };
  std::vector<Operation> operations;
  for(int d=0;d<3;++d) {
    Operation flip;flip.sign[d]=-1;
    if(preserves_host(flip))operations.push_back(flip);
    for(int j=d+1;j<3;++j)if(mesh[d]==mesh[j] && cell[4*d]==cell[4*j]) {
      Operation swap;std::swap(swap.axis[d],swap.axis[j]);
      if(preserves_host(swap))operations.push_back(swap);
    }
  }
  // A translation by 1/(2n) generates the translation by 1/n too.
  // Diagonal translations include face- and body-centered lattices.
  for(int mask=1;mask<8;++mask) {
    Operation best;
    for(std::int64_t n=2;n<=static_cast<std::int64_t>(host.count);n*=2) {
      Operation trial;
      bool compatible=true;
      for(int d=0;d<3;++d)if(mask&(1<<d)) {
        compatible=compatible && mesh[d]%n==0;
        trial.shift[d]=static_cast<int>(mesh[d]/n);
        trial.fractional_shift[d]=scale/n;
      }
      if(!compatible || !preserves_host(trial))break;
      best=trial;
    }
    if(best.shift!=std::array<int,3>{})operations.push_back(best);
  }
  if(operations.empty()) return {};
  auto plan=std::make_shared<HostGridOrbits>();
  auto& parent=plan->slot;
  parent.resize(points);
  std::iota(parent.begin(),parent.end(),std::uint32_t(0));
  auto root=[&](std::uint32_t v) {
    while(v!=parent[v]) {parent[v]=parent[parent[v]];v=parent[v];}
    return v;
  };
  for(const auto& op:operations) {
    // Axis lookup tables keep modulo and reflections out of the voxel loop.
    std::array<std::vector<int>,3> transform;
    for(int d=0;d<3;++d) {
      transform[d].resize(mesh[d]);
      for(int v=0;v<mesh[d];++v)transform[d][v]=
        (std::int64_t(op.sign[d])*v+op.shift[d]+mesh[d])%mesh[d];
    }
    std::uint32_t i=0;
    std::array<int,3> a{};
    for(a[0]=0;a[0]<mesh[0];++a[0])for(a[1]=0;a[1]<mesh[1];++a[1])
      for(a[2]=0;a[2]<mesh[2];++a[2],++i) {
        const auto x=std::uint32_t(transform[0][a[op.axis[0]]]);
        const auto y=std::uint32_t(transform[1][a[op.axis[1]]]);
        const auto z=std::uint32_t(transform[2][a[op.axis[2]]]);
        const auto j=(x*mesh[1]+y)*mesh[2]+z;
        if(i!=j) {
          const auto u=root(i), v=root(j);
          parent[std::max(u,v)]=std::min(u,v);
        }
      }
  }
  for(std::uint32_t i=0;i<points;++i)parent[i]=root(i);
  for(std::uint32_t i=0;i<points;++i) {
    if(parent[i]==i) {
      parent[i]=static_cast<std::uint32_t>(plan->nodes.size());
      plan->nodes.push_back(i);
    } else parent[i]=parent[parent[i]];
  }
  if(plan->nodes.size()>100000000/host.count) return {};
  // Roundoff can change inclusion right at the cutoff, or infinity at a
  // coincident site. Evaluate each node of these exceptional orbits directly.
  const double length[3]={cell[0],cell[4],cell[8]};
  const double margin=32*std::max({length[0],length[1],length[2]})/scale;
  const double limit=host.cutoff*host.cutoff;
  std::vector<bool> exceptional(plan->nodes.size(),false);
  for(std::size_t slot=0;slot<plan->nodes.size();++slot) {
    const auto i=plan->nodes[slot];
    const double x=double(i/mesh[2]/mesh[1])/mesh[0];
    const double y=double(i/mesh[2]%mesh[1])/mesh[1];
    const double z=double(i%mesh[2])/mesh[2];
    for(std::size_t a=0;a<host.count;++a) {
      double dx=x-host.x[a],dy=y-host.y[a],dz=z-host.z[a];
      dx=(dx-std::nearbyint(dx))*length[0];dy=(dy-std::nearbyint(dy))*length[1];
      dz=(dz-std::nearbyint(dz))*length[2];
      const double r2=dx*dx+dy*dy+dz*dz;
      if(r2<margin*margin || std::abs(r2-limit)<=margin*(2*host.cutoff+margin)) {
        exceptional[slot]=true;break;
      }
    }
  }
  for(std::uint32_t i=0;i<points;++i) {
    const auto slot=parent[i];
    if(exceptional[slot] && i!=plan->nodes[slot]) {
      parent[i]=static_cast<std::uint32_t>(plan->nodes.size());plan->nodes.push_back(i);
    }
  }
  return plan;
}

struct HostGrid::Impl {
  struct Field {std::vector<double> values;std::vector<std::uint8_t> bad;};
  struct Type {
    double sigma,epsilon,charge;
    std::size_t lj;
    Query exact{nullptr,poremc_query_destroy};
    std::unique_ptr<grid_detail::AdaptiveField> adaptive;
    std::unique_ptr<grid_detail::HybridField> hybrid;
    std::vector<std::uint8_t> steep;
    // Derived at construction from the shareable raw fields. A one-node
    // left and two-node right periodic halo make each 4x4x4 stencil contiguous in z.
    std::vector<double> packed_energy, packed_weight;
  };
  HostGridConfig cfg;
  std::array<double,9> inv{};
  std::size_t points=0;
  std::vector<std::array<double,2>> lj_parameters;
  std::vector<Field> lj;
  Field phi;
  std::vector<Type> types;
  std::vector<std::size_t> site_type;
  HostReciprocalEnergy reciprocal_exact;
  mutable HostGridStats statistics;

  Impl(const HostGridConfig& c,void* host,std::size_t atoms,const double* s,
       const double* e,const double* q,HostReciprocalGridBuilder builder,
       HostReciprocalEnergy exact,const HostGridOrbitBuilder& orbits)
    :cfg(c),reciprocal_exact(std::move(exact)) {
    if(!host||!atoms)throw std::invalid_argument("host grid requires a host and molecular sites");
    if(!(cfg.steep_limit>0)||!std::isfinite(cfg.steep_limit)||cfg.surrogate_cap<0||cfg.threads<1||
       !std::isfinite(cfg.surrogate_cap))throw std::invalid_argument("invalid host grid reference limits");
    if(cfg.steep_interpolation<0||cfg.steep_interpolation>1||!(cfg.temperature>0)||!std::isfinite(cfg.temperature))
      throw std::invalid_argument("invalid host grid Boltzmann interpolation configuration");
    if(!std::isfinite(cfg.adaptive_tolerance_K)||cfg.adaptive_tolerance_K<0.)
      throw std::invalid_argument("invalid adaptive host grid tolerance");
    if(!cfg.cache_path.empty()&&cfg.cache_key.empty())throw std::invalid_argument("host grid cache requires a physics fingerprint");
    points=1;
    for (int m : cfg.mesh) {
      if (m < 4) throw std::invalid_argument("host grid dimensions must be at least four");
      if (points > std::vector<double>().max_size() / std::size_t(m))
        throw std::length_error("host grid mesh exceeds addressable field size");
      points *= std::size_t(m);
    }
    const double* h=cfg.cell.data();
    const double v=h[0]*(h[4]*h[8]-h[5]*h[7])-h[1]*(h[3]*h[8]-h[5]*h[6])+h[2]*(h[3]*h[7]-h[4]*h[6]);
    if(!(v>0)||!std::isfinite(v))throw std::invalid_argument("invalid host grid cell");
    inv={{(h[4]*h[8]-h[5]*h[7])/v,(h[2]*h[7]-h[1]*h[8])/v,(h[1]*h[5]-h[2]*h[4])/v,
          (h[5]*h[6]-h[3]*h[8])/v,(h[0]*h[8]-h[2]*h[6])/v,(h[2]*h[3]-h[0]*h[5])/v,
          (h[3]*h[7]-h[4]*h[6])/v,(h[1]*h[6]-h[0]*h[7])/v,(h[0]*h[4]-h[1]*h[3])/v}};
    std::map<std::array<double,2>,std::size_t> lj_map;
    std::map<std::array<double,3>,std::size_t> type_map;
    bool charged=false;
    for(std::size_t i=0;i<atoms;++i){
      auto pair=std::array<double,2>{{s[i],e[i]}};
      auto inserted=lj_map.emplace(pair,lj_parameters.size());
      if(inserted.second)lj_parameters.push_back(pair);
      auto key=std::array<double,3>{{s[i],e[i],q[i]}};
      auto ti=type_map.emplace(key,types.size());
      if(ti.second){
        Type type{s[i],e[i],q[i],inserted.first->second};
        type.exact=make_query(host,s[i],e[i],q[i]);
        types.push_back(std::move(type));
      }
      site_type.push_back(ti.first->second);charged=charged||q[i]!=0.;
    }
    if(cfg.adaptive_hybrid && !(cfg.adaptive_tolerance_K>0.))
      throw std::invalid_argument("hybrid host grid requires a positive adaptive tolerance");
    if(cfg.adaptive_tolerance_K>0. && !cfg.adaptive_hybrid){
      build_adaptive(charged,builder);
      statistics.mesh_points=points;
      statistics.lj_fields=lj_parameters.size();
      statistics.site_types=types.size();
      ++statistics.builds;
      return;
    }
    lj.resize(lj_parameters.size());
    for(auto& f:lj){f.values.resize(points);f.bad.resize(points);}
    phi.values.resize(points);phi.bad.resize(points);
    if(cfg.adaptive_hybrid){
      build_hybrid(host,charged,builder,orbits);
      ++statistics.builds;
    }
    else if(!cfg.lj_prefix.empty()){
      for(std::size_t i=0;i<lj.size();++i){
        const auto p=lj_parameters[i];
        if(p[1]==0.)continue;
        std::uint64_t sigma=0,epsilon=0;
        std::memcpy(&sigma,&p[0],sizeof(sigma));
        std::memcpy(&epsilon,&p[1],sizeof(epsilon));
        std::ostringstream suffix;
        suffix<<'-'<<std::setfill('0')<<std::hex<<std::setw(16)<<sigma<<'-'<<std::setw(16)<<epsilon;
        raw_field(host,lj[i],p[0],p[1],0.,cfg.lj_prefix+suffix.str()+".bin",{},orbits);
      }
      if(charged&&!cfg.electrostatic_path.empty())
        raw_field(host,phi,0.,0.,1.,cfg.electrostatic_path,std::move(builder),orbits);
      statistics.builds=statistics.raw_field_builds!=0;
      statistics.cache_writes=statistics.raw_field_builds;
      statistics.cache_loads=statistics.raw_field_loads;
    }
    else if(load())++statistics.cache_loads;
    else {
      build(host,charged,std::move(builder),orbits);++statistics.builds;
      if(!cfg.cache_path.empty()){save();++statistics.cache_writes;}
    }
    if(!cfg.adaptive_hybrid)make_stencils();
    statistics.mesh_points=points;statistics.lj_fields=lj.size();statistics.site_types=types.size();
    statistics.bytes+=std::uint64_t((lj.size()+1)*points*(sizeof(double)+sizeof(std::uint8_t))+
                                   types.size()*points*sizeof(std::uint8_t));
  }

  void build_adaptive(bool charged,const HostReciprocalGridBuilder& builder) {
    if(cfg.surrogate_cap<=0. || !std::isfinite(cfg.adaptive_repulsion_kBT) ||
       cfg.adaptive_repulsion_kBT<=0.)
      throw std::invalid_argument("adaptive host grid requires positive cap and repulsion threshold");
    if(!cfg.cache_path.empty() || !cfg.lj_prefix.empty() || !cfg.electrostatic_path.empty())
      throw std::invalid_argument("adaptive host grid does not use dense field caches");
    const auto finest=grid_detail::AdaptiveField::finest_mesh(cfg);
    const auto reciprocal=charged&&builder?builder():std::vector<double>{};
    if(charged&&builder&&reciprocal.size()!=std::size_t(finest[0])*finest[1]*finest[2])
      throw std::invalid_argument("adaptive host reciprocal lattice shape mismatch");
    for(auto& type:types){
      const auto evaluate=[&](std::size_t batches,const double* xyz,double* values){
        if(poremc_query_energy(type.exact.get(),batches,xyz,values))
          throw std::runtime_error(poremc_last_error());
      };
      type.adaptive=std::make_unique<grid_detail::AdaptiveField>(
        cfg,finest,type.charge,reciprocal,evaluate,statistics);
    }
  }

  void build_hybrid(void* host,bool charged,const HostReciprocalGridBuilder& builder,
                    const HostGridOrbitBuilder& coarse_orbits) {
    if(cfg.surrogate_cap<=0. || !std::isfinite(cfg.adaptive_repulsion_kBT) ||
       cfg.adaptive_repulsion_kBT<=0.)
      throw std::invalid_argument("hybrid host grid requires positive cap and repulsion threshold");
    if(!cfg.cache_path.empty() || !cfg.lj_prefix.empty() || !cfg.electrostatic_path.empty())
      throw std::invalid_argument("hybrid host grid does not use dense field caches");

    const auto finest=grid_detail::AdaptiveField::finest_mesh(cfg);
    const auto reciprocal=charged&&builder?builder():std::vector<double>{};
    const std::size_t finest_points=std::size_t(finest[0])*finest[1]*finest[2];
    if(charged&&builder&&reciprocal.size()!=finest_points)
      throw std::invalid_argument("hybrid host reciprocal lattice shape mismatch");
    const auto scale=std::uint32_t(1)<<cfg.adaptive_max_depth;
    const auto fine_key=[&](int x,int y,int z) {
      return ((std::size_t(x)*scale)*finest[1]+std::size_t(y)*scale)*finest[2]+std::size_t(z)*scale;
    };
    HostReciprocalGridBuilder base_reciprocal;
    if(!reciprocal.empty()) {
      base_reciprocal=[&](){
        std::vector<double> result(points);
        for(int x=0;x<cfg.mesh[0];++x)
          for(int y=0;y<cfg.mesh[1];++y)
            for(int z=0;z<cfg.mesh[2];++z)
              result[index(x,y,z)]=reciprocal[fine_key(x,y,z)];
        return result;
      };
    }
    build(host,charged,std::move(base_reciprocal),coarse_orbits);
    make_stencils();

    // The reciprocal sum is retained at each physical lattice coordinate.
    // Only the short-range framework/site interaction shares orbit values.
    const auto plan=cfg.adaptive_symmetry?host_grid_orbits(cfg.cell,finest,host_grid_sites(host)):
                                          HostGridOrbitPlan{};
    const auto dimensions=std::array<std::uint32_t,3>{
      std::uint32_t(finest[0]),std::uint32_t(finest[1]),std::uint32_t(finest[2])};
    const auto coords=[&](std::uint32_t key){
      return std::array<std::uint32_t,3>{
        key/dimensions[2]/dimensions[1],(key/dimensions[2])%dimensions[1],key%dimensions[2]};
    };
    constexpr std::size_t chunk=4096;
    std::vector<double> xyz(3*chunk), values(chunk);
    const auto query=[&](Type& type,const std::vector<std::uint32_t>& keys,auto&& store){
      for(std::size_t begin=0;begin<keys.size();begin+=chunk) {
        const auto n=std::min(chunk,keys.size()-begin);
        for(std::size_t j=0;j<n;++j) {
          const auto point=coords(keys[begin+j]);
          const double fx=double(point[0])/dimensions[0];
          const double fy=double(point[1])/dimensions[1];
          const double fz=double(point[2])/dimensions[2];
          for(int d=0;d<3;++d)xyz[3*j+d]=fx*cfg.cell[d]+fy*cfg.cell[3+d]+fz*cfg.cell[6+d];
        }
        const auto start=std::chrono::steady_clock::now();
        if(poremc_query_energy(type.exact.get(),n,xyz.data(),values.data()))
          throw std::runtime_error(poremc_last_error());
        statistics.real_space_query_seconds+=
          std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        for(std::size_t j=0;j<n;++j)store(begin+j,values[j]);
      }
      statistics.real_space_evaluated_nodes+=keys.size();
    };

    for(auto& type:types) {
      std::vector<double> short_range(plan?plan->nodes.size():0);
      std::vector<std::uint8_t> scheduled(short_range.size(),0);
      std::vector<std::uint32_t> pending;
      std::vector<std::size_t> destinations;
      const auto add_reciprocal=[&](double value,std::uint32_t key) {
        return reciprocal.empty()||type.charge==0.?value:value+type.charge*reciprocal[key];
      };
      const auto evaluate=[&](const std::vector<std::uint32_t>& keys,std::vector<double>& energies){
        const auto start=std::chrono::steady_clock::now();
        energies.resize(keys.size());
        pending.clear();
        destinations.clear();
        std::size_t extra=0;
        for(std::size_t i=0;i<keys.size();++i) {
          const auto key=keys[i];
          if(key>=finest_points)throw std::logic_error("hybrid host grid key outside the finest lattice");
          const auto p=coords(key);
          if(p[0]%scale==0 && p[1]%scale==0 && p[2]%scale==0) {
            const auto k=index(int(p[0]/scale),int(p[1]/scale),int(p[2]/scale));
            energies[i]=uncapped_node(type,k);
          }else{
            ++extra;
            if(plan) {
              const auto slot=plan->slot[key];
              if(!scheduled[slot]) {
                pending.push_back(plan->nodes[slot]);
                scheduled[slot]=1;
              }else ++statistics.hybrid_symmetry_reuses;
            }else pending.push_back(key);
            destinations.push_back(i);
          }
        }
        statistics.real_space_full_nodes+=extra;
        if(plan) {
          query(type,pending,[&](std::size_t i,double u){short_range[plan->slot[pending[i]]]=u;});
          for(const auto i:destinations)
            energies[i]=add_reciprocal(short_range[plan->slot[keys[i]]],keys[i]);
        }else query(type,pending,[&](std::size_t i,double u){
          const auto target=destinations[i];
          energies[target]=add_reciprocal(u,keys[target]);
        });
        statistics.real_space_field_seconds+=
          std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
      };
      const auto base=[&](const std::array<double,3>& fractional){
        return regular_value<false>(type,fractional,nullptr);
      };
      type.hybrid=std::make_unique<grid_detail::HybridField>(cfg,finest,base,evaluate,statistics);
    }
  }

  std::size_t index(int x,int y,int z) const {
    return (std::size_t(x)*cfg.mesh[1]+y)*cfg.mesh[2]+z;
  }
  int periodic(int x,int d) const {
    const int m=cfg.mesh[d];return x<0?x+m:(x>=m?x-m:x);
  }
  bool read_field(const std::string& path,Field& field) const {
    std::ifstream in(path,std::ios::binary);
    char magic[8];
    std::uint64_t n=0,expected=0;
    const std::string key=path.substr(path.find_last_of("/\\")+1);
    std::string stored(key.size(),'\0');
    if(!in.read(magic,8)||std::memcmp(magic,"OGCMCF01",8)||
       !in.read(stored.data(),stored.size())||stored!=key||!read_scalar(in,n)||n!=points||
       !in.read(reinterpret_cast<char*>(field.values.data()),points*sizeof(double))||
       !in.read(reinterpret_cast<char*>(field.bad.data()),points)||
       !read_scalar(in,expected)||in.peek()!=std::char_traits<char>::eof())return false;
    const auto h=checksum(field.values.data(),points*sizeof(double));
    return checksum(field.bad.data(),points,h)==expected;
  }
  void raw_field(void* host,Field& field,double s,double e,double q,const std::string& path,
                 HostReciprocalGridBuilder reciprocal,const HostGridOrbitBuilder& orbits) {
    if(read_field(path,field)){++statistics.raw_field_loads;return;}
    FieldLock lock(path+".lock");
    if(read_field(path,field)){++statistics.raw_field_loads;return;}
    compute_field(host,field,s,e,q,std::move(reciprocal),orbits);
    const std::string key=path.substr(path.find_last_of("/\\")+1);
    GridCacheWriter out(path);
    out.write("OGCMCF01",8);
    out.write(key.data(),key.size());
    out.scalar(std::uint64_t(points));
    std::uint64_t h=14695981039346656037ull;
    out.write(field.values.data(),points*sizeof(double),&h);
    out.write(field.bad.data(),points,&h);
    out.scalar(h);
    out.publish();
    ++statistics.raw_field_builds;
  }
  void compute_field(void* host,Field& field,double s,double e,double q,
                     HostReciprocalGridBuilder reciprocal,const HostGridOrbitBuilder& get_orbits) {
    auto query=make_query(host,s,e,q);
    const auto spectrum=reciprocal?reciprocal():std::vector<double>{};
    if(reciprocal&&spectrum.size()!=points)throw std::invalid_argument("host reciprocal grid shape mismatch");
    const auto start=std::chrono::steady_clock::now();
    const auto plan=get_orbits?get_orbits():HostGridOrbitPlan{};
    const std::size_t evaluated=plan?plan->nodes.size():points;
    if(plan && plan->slot.size()!=points)throw std::invalid_argument("host symmetry grid shape mismatch");
    constexpr std::size_t chunk=4096;
    std::vector<double> xyz(3*std::min(chunk,evaluated)), values(std::min(chunk,evaluated));
    std::vector<double> unique(plan?evaluated:0);
    auto store=[&](std::size_t k,double short_energy) {
      // Only the real-space sum is symmetry-reduced. The original reciprocal
      // mesh may have anisotropic truncation and is used point by point.
      const double u=short_energy+(spectrum.empty()?0.:spectrum[k]);
      field.bad[k]=!std::isfinite(u);
      field.values[k]=field.bad[k]?0.:u;
    };
    for(std::size_t begin=0;begin<evaluated;begin+=chunk) {
      const auto n=std::min(chunk,evaluated-begin);
      for(std::size_t j=0;j<n;++j) {
        const auto key=plan?std::size_t(plan->nodes[begin+j]):begin+j;
        const double fz=double(key%cfg.mesh[2])/cfg.mesh[2],fy=double(key/cfg.mesh[2]%cfg.mesh[1])/cfg.mesh[1];
        const double fx=double(key/cfg.mesh[2]/cfg.mesh[1])/cfg.mesh[0];
        for(int d=0;d<3;++d)xyz[3*j+d]=fx*cfg.cell[d]+fy*cfg.cell[3+d]+fz*cfg.cell[6+d];
      }
      const auto tick=std::chrono::steady_clock::now();
      if(poremc_query_energy(query.get(),n,xyz.data(),values.data()))throw std::runtime_error(poremc_last_error());
      statistics.real_space_query_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-tick).count();
      if(plan)std::copy_n(values.data(),n,unique.data()+begin);
      else for(std::size_t j=0;j<n;++j)store(begin+j,values[j]);
    }
    if(plan)for(std::size_t k=0;k<points;++k)store(k,unique[plan->slot[k]]);
    statistics.real_space_evaluated_nodes+=evaluated;
    statistics.real_space_full_nodes+=points;
    statistics.real_space_field_seconds+=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  }

  void build(void* host,bool charged,HostReciprocalGridBuilder builder,const HostGridOrbitBuilder& orbits) {
    // A failed integrity check may have partially filled unused buffers.
    for(std::size_t t=0;t<lj.size();++t) {
      const auto& p=lj_parameters[t];
      if(p[1]!=0.)compute_field(host,lj[t],p[0],p[1],0.,{},orbits);
      else {
        std::fill(lj[t].values.begin(),lj[t].values.end(),0.);
        std::fill(lj[t].bad.begin(),lj[t].bad.end(),0);
      }
    }
    if(charged)compute_field(host,phi,0.,0.,1.,std::move(builder),orbits);
    else {
      std::fill(phi.values.begin(),phi.values.end(),0.);
      std::fill(phi.bad.begin(),phi.bad.end(),0);
    }
  }

  double node(const Type& t,std::size_t k) const {
    const double u=lj[t.lj].values[k]+t.charge*phi.values[k];
    if(cfg.surrogate_cap>0){
      if(lj[t.lj].bad[k]||(t.charge!=0.&&phi.bad[k])||std::isnan(u))return cfg.surrogate_cap;
      return std::clamp(u,-cfg.surrogate_cap,cfg.surrogate_cap);
    }
    return u;
  }

  double uncapped_node(const Type& t,std::size_t k) const {
    if(lj[t.lj].bad[k]||(t.charge!=0.&&phi.bad[k]))
      return std::numeric_limits<double>::infinity();
    return lj[t.lj].values[k]+t.charge*phi.values[k];
  }

  void pack_stencil_nodes(Type& type) {
    const std::size_t ny=std::size_t(cfg.mesh[1])+3, nz=std::size_t(cfg.mesh[2])+3;
    const std::size_t nx=std::size_t(cfg.mesh[0])+3;
    // An optional in-memory acceleration. Retain the shared raw-field evaluator
    // if a large grid or a highly diverse species would exceed the cache budget.
    constexpr std::size_t budget=192*1024*1024;
    const bool thermal=cfg.steep_interpolation==1 && cfg.surrogate_cap>0 &&
                       cfg.surrogate_cap/cfg.temperature<=500.;
    const std::size_t per_node=(thermal?2:1)*sizeof(double);
    const std::size_t allowed=budget/per_node/types.size();
    if(nx>allowed/ny/nz)return;
    type.packed_energy.resize(nx*ny*nz);
    if(thermal)type.packed_weight.resize(nx*ny*nz);
    for(std::size_t x=0;x<nx;++x)for(std::size_t y=0;y<ny;++y)for(std::size_t z=0;z<nz;++z){
      const auto raw=index(periodic(int(x)-1,0),periodic(int(y)-1,1),periodic(int(z)-1,2));
      const auto here=(x*ny+y)*nz+z;
      const double u=node(type,raw);
      type.packed_energy[here]=u;
      if(thermal)type.packed_weight[here]=std::exp(-u/cfg.temperature);
    }
    statistics.bytes+=per_node*nx*ny*nz;
  }

  void make_stencils() {
    // Mark once. Production avoids discovering the same steep stencil on
    // every trial. A positive-weight interpolation is used around the core.
    const double limit=cfg.surrogate_cap>0?std::min(cfg.steep_limit,.1*cfg.surrogate_cap):cfg.steep_limit;
    for(auto& type:types){
      pack_stencil_nodes(type);
      grid_detail::periodic_stencil_mask(cfg.mesh, limit, cfg.threads, [&](std::size_t k) {
        if (lj[type.lj].bad[k] || (type.charge != 0. && phi.bad[k]))
          return std::numeric_limits<double>::infinity();
        return lj[type.lj].values[k] + type.charge * phi.values[k];
      }, type.steep);
      statistics.steep_cells+=std::count(type.steep.begin(),type.steep.end(),std::uint8_t(1));
    }
  }

  double value(std::size_t site,const double* xyz) const {
    const auto& type=types[site_type[site]];++statistics.lookups;
    std::array<double,3> fractional{};
    for(std::size_t d=0;d<3;++d){
      const double f=xyz[0]*inv[d]+xyz[1]*inv[3+d]+xyz[2]*inv[6+d];
      fractional[d]=f-std::floor(f);
    }
    if(type.adaptive)return type.adaptive->value(fractional,statistics);
    if(type.hybrid) {
      double local=0.;
      if(type.hybrid->evaluate_if_refined(fractional,local,statistics)) {
        ++statistics.hybrid_fine_lookups;
        return local;
      }
      ++statistics.hybrid_base_lookups;
    }
    return regular_value<true>(type,fractional,xyz);
  }

  HostGridDifferential differential(std::size_t site,const double* xyz) const {
    const auto& type=types[site_type[site]];
    std::array<double,3> fractional{};
    for(std::size_t d=0;d<3;++d){
      const double f=xyz[0]*inv[d]+xyz[1]*inv[3+d]+xyz[2]*inv[6+d];
      if(!std::isfinite(f))throw std::invalid_argument("host grid differential requires finite fractional positions");
      fractional[d]=f-std::floor(f);
    }
    if(type.adaptive)return type.adaptive->differential(fractional,inv);
    if(type.hybrid) {
      HostGridDifferential local{};
      if(type.hybrid->differential_if_refined(fractional,inv,local))return local;
    }
    std::array<int,3> base{};
    std::array<double,3> t{};
    for(std::size_t d=0;d<3;++d){
      const double a=fractional[d]*cfg.mesh[d];
      base[d]=std::min(cfg.mesh[d]-1,int(a));
      t[d]=a-base[d];
    }
    const bool steep=type.steep[index(base[0],base[1],base[2])];
    const double energy=regular_value<false>(type,fractional,xyz);
    if(steep&&cfg.surrogate_cap==0.)return grid_detail::unavailable_differential(energy);
    const int halo=steep?0:1;
    return grid_detail::stencil_differential(energy,t,
        {double(cfg.mesh[0]),double(cfg.mesh[1]),double(cfg.mesh[2])},
        inv,!steep,steep&&cfg.steep_interpolation==1,cfg.temperature,
        [&](std::size_t a,std::size_t b,std::size_t c){
          return node(type,index(periodic(base[0]+int(a)-halo,0),
              periodic(base[1]+int(b)-halo,1),periodic(base[2]+int(c)-halo,2)));
        });
  }

  template<bool Count>
  double regular_value(const Type& type,const std::array<double,3>& fractional,const double* xyz) const {
    int base[3];double t[3];
    for(int d=0;d<3;++d){
      const double a=fractional[d]*cfg.mesh[d];base[d]=std::min(cfg.mesh[d]-1,int(a));t[d]=a-base[d];
    }
    const bool steep=type.steep[index(base[0],base[1],base[2])];
    if(steep&&cfg.surrogate_cap==0.){
      if constexpr(Count)++statistics.exact_fallbacks;
      double u;
      if(poremc_query_energy(type.exact.get(),1,xyz,&u))throw std::runtime_error(poremc_last_error());
      if(type.charge!=0.&&reciprocal_exact)u+=reciprocal_exact(1,xyz,&type.charge);
      return u;
    }
    if(!type.packed_energy.empty()){
      if constexpr(Count) {
        if(!steep)++statistics.cubic_lookups;
        else if(cfg.steep_interpolation==1)++statistics.boltzmann_lookups;
        else ++statistics.linear_lookups;
      }
      const std::size_t ny=std::size_t(cfg.mesh[1])+3,nz=std::size_t(cfg.mesh[2])+3;
      const std::size_t start=(std::size_t(base[0])*ny+base[1])*nz+base[2];
      return packed_grid_value(type.packed_energy.data()+start,
          type.packed_weight.empty()?nullptr:type.packed_weight.data()+start,
          ny,nz,t,steep,cfg.steep_interpolation==1,cfg.temperature);
    }
    double result=0.;
    if(steep&&cfg.steep_interpolation==1){
      if constexpr(Count)++statistics.boltzmann_lookups;
      std::array<double,8> weights{},energies{};
      double minimum=std::numeric_limits<double>::infinity();int n=0;
      for(int a=0;a<2;++a)for(int b=0;b<2;++b)for(int c=0;c<2;++c){
        const double weight=(a?t[0]:1-t[0])*(b?t[1]:1-t[1])*(c?t[2]:1-t[2]);
        // Zero-weight corners must not set the shift: an unrelated deep
        // corner could otherwise underflow every nonzero term at a node.
        if(weight<=0.)continue;
        const double energy=node(type,index(periodic(base[0]+a,0),periodic(base[1]+b,1),periodic(base[2]+c,2)));
        weights[n]=weight;energies[n]=energy;++n;minimum=std::min(minimum,energy);
      }
      double partition=0.;
      for(int i=0;i<n;++i)partition+=weights[i]*std::exp(-(energies[i]-minimum)/cfg.temperature);
      result=minimum-cfg.temperature*std::log(partition);
    }else if(steep){
      if constexpr(Count)++statistics.linear_lookups;
      for(int a=0;a<2;++a)for(int b=0;b<2;++b)for(int c=0;c<2;++c){
        const double weight=(a?t[0]:1-t[0])*(b?t[1]:1-t[1])*(c?t[2]:1-t[2]);
        result+=weight*node(type,index(periodic(base[0]+a,0),periodic(base[1]+b,1),periodic(base[2]+c,2)));
      }
    }else{
      if constexpr(Count)++statistics.cubic_lookups;
      double wx[4],wy[4],wz[4];
      cubic_weights(t[0],wx);cubic_weights(t[1],wy);cubic_weights(t[2],wz);
      int ix[4],iy[4],iz[4];
      for(int a=0;a<4;++a){ix[a]=periodic(base[0]+a-1,0);iy[a]=periodic(base[1]+a-1,1);iz[a]=periodic(base[2]+a-1,2);}
      for(int a=0;a<4;++a){double uy=0.;for(int b=0;b<4;++b){double uz=0.;
        for(int c=0;c<4;++c)uz+=wz[c]*node(type,index(ix[a],iy[b],iz[c]));
        uy+=wy[b]*uz;}result+=wx[a]*uy;}
    }
    return result;
  }

  bool load() {
    if(cfg.cache_path.empty())return false;
    std::ifstream in(cfg.cache_path,std::ios::binary);if(!in)return false;
    char magic[8];if(!in.read(magic,8)||std::memcmp(magic,"PMCHG061",8))return false;
    std::uint32_t keysize=0;if(!read_scalar(in,keysize)||keysize!=cfg.cache_key.size())return false;
    std::string key(keysize,'\0');if(!in.read(key.data(),key.size())||key!=cfg.cache_key)return false;
    for(int m:cfg.mesh){std::uint32_t stored;if(!read_scalar(in,stored)||stored!=std::uint32_t(m))return false;}
    std::uint64_t nfield=0,npoint=0;
    if(!read_scalar(in,nfield)||!read_scalar(in,npoint)||nfield!=lj.size()||npoint!=points)return false;
    std::array<double,9> cell{};if(!in.read(reinterpret_cast<char*>(cell.data()),sizeof(cell))||cell!=cfg.cell)return false;
    for(auto p:lj_parameters){std::array<double,2> stored{};if(!in.read(reinterpret_cast<char*>(stored.data()),sizeof(stored))||stored!=p)return false;}
    std::uint64_t hash=14695981039346656037ull;
    auto field=[&](Field& f){
      if(!in.read(reinterpret_cast<char*>(f.values.data()),points*sizeof(double)))return false;
      if(!in.read(reinterpret_cast<char*>(f.bad.data()),points*sizeof(std::uint8_t)))return false;
      hash=checksum(f.values.data(),points*sizeof(double),hash);hash=checksum(f.bad.data(),points*sizeof(std::uint8_t),hash);
      return true;
    };
    for(auto& f:lj)if(!field(f))return false;
    if(!field(phi))return false;
    std::uint64_t expected;if(!read_scalar(in,expected)||hash!=expected)return false;
    // The checksum is an integrity check; cache_key is the physics/source
    // identity supplied by Python. No data-dependent sampling state is saved.
    return in.peek()==std::char_traits<char>::eof();
  }

  void save() const {
    if (cfg.cache_key.size() > std::numeric_limits<std::uint32_t>::max())
      throw std::length_error("host grid cache fingerprint exceeds format limit");
    GridCacheWriter out(cfg.cache_path);
    out.write("PMCHG061", 8);
    out.scalar(std::uint32_t(cfg.cache_key.size()));
    out.write(cfg.cache_key.data(), cfg.cache_key.size());
    for (int m : cfg.mesh) out.scalar(std::uint32_t(m));
    out.scalar(std::uint64_t(lj.size()));
    out.scalar(std::uint64_t(points));
    out.write(cfg.cell.data(), cfg.cell.size() * sizeof(double));
    for (const auto& p : lj_parameters) out.write(p.data(), p.size() * sizeof(double));

    std::uint64_t hash = 14695981039346656037ull;
    auto write_field = [&](const Field& field) {
      if (field.values.size() != points || field.bad.size() != points)
        throw std::logic_error("host grid cache field size differs from mesh");
      out.write(field.values.data(), field.values.size() * sizeof(double), &hash);
      out.write(field.bad.data(), field.bad.size() * sizeof(std::uint8_t), &hash);
    };
    for (const auto& field : lj) write_field(field);
    write_field(phi);
    out.scalar(hash);
    out.publish();
  }
};

HostGrid::HostGrid(const HostGridConfig& c,void* env,std::size_t n,const double* s,const double* e,
                   const double* q,HostReciprocalGridBuilder builder,HostReciprocalEnergy exact,HostGridOrbitBuilder orbits)
  :p_(std::make_unique<Impl>(c,env,n,s,e,q,std::move(builder),std::move(exact),orbits)){}
HostGrid::~HostGrid()=default;
double HostGrid::site_energy(std::size_t site,const double* xyz) const {
  if(site>=p_->site_type.size())throw std::out_of_range("host grid site index");
  return p_->value(site,xyz);
}
HostGridDifferential HostGrid::site_differential(std::size_t site,const double* xyz) const {
  if(site>=p_->site_type.size())throw std::out_of_range("host grid site index");
  return p_->differential(site,xyz);
}
void HostGrid::batch_energy(std::size_t batches,std::size_t atoms,const double* xyz,
                            std::size_t first,double* out) const {
  if(first+atoms>p_->site_type.size())throw std::out_of_range("host grid site range");
  for(std::size_t b=0;b<batches;++b){double sum=0.;
    for(std::size_t a=0;a<atoms;++a)sum+=p_->value(first+a,xyz+3*(b*atoms+a));
    out[b]=sum;
  }
}
HostGridStats HostGrid::stats() const{return p_->statistics;}
const HostGridConfig& HostGrid::config() const{return p_->cfg;}
bool HostGrid::cuda_view(PoreMCCudaHostGrid& grid,std::vector<PoreMCCudaGridField>& fields) const {
  if(p_->cfg.adaptive_hybrid||p_->cfg.surrogate_cap==0.||p_->types.front().packed_energy.empty())return false;
  fields.clear();fields.reserve(p_->types.size());
  for(const auto& type:p_->types)
    fields.push_back({type.packed_energy.data(),type.packed_weight.empty()?nullptr:type.packed_weight.data(),type.steep.data()});
  std::copy(p_->cfg.mesh.begin(),p_->cfg.mesh.end(),grid.mesh);
  std::copy(p_->inv.begin(),p_->inv.end(),grid.inverse);
  grid.boltzmann=p_->cfg.steep_interpolation;
  grid.temperature=p_->cfg.temperature;
  grid.sites=p_->site_type.size();grid.types=fields.size();
  grid.site_type=p_->site_type.data();grid.fields=fields.data();
  return true;
}
}
