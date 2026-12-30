// FP64 native real-space batches. The framework CSR and accepted guests reside
// on the device between calls. Small batches with long neighbour lists can
// distribute one trial atom across several blocks.
#include "short_range_cuda.h"
#include "dense_radial.h"
#include "dense_cuda.h"
#include <chrono>
#include <cstdio>
#include "cuda_buffers.h"
#include "host_grid_interp.h"
#include "../poremc/cached_cuda.cu"
#include <algorithm>
#include <cmath>
#include <memory>
#include <type_traits>
#include <vector>

namespace {
using poremc_cuda::Buffer;
using poremc_cuda::check;
constexpr unsigned block_size=128;
constexpr unsigned tiled_queries=16,inline_queries=32;
constexpr double coulomb_constant=167100.94689828736;
thread_local std::string pair_error;

struct Geometry {
    double cell[9], inverse[9];
    double cutoff, cutoff2, inverse_cutoff2, alpha, dsf_value, dsf_slope;
    int bins[3], diagonal, shifted, coulomb;
};

struct Parameters { double sigma, sqrt_epsilon, charge; };
struct PairEnergy { double framework, guests; };
struct SmallResult {
    PairEnergy atom[POREMC_SMALL_PAIR_SITES];
    double single[POREMC_SMALL_PAIR_SITES];
};
template<unsigned N>struct InlineTrials { double xyz[3*N]; Parameters params[N]; };
struct BufferedTrials { const double* xyz; const Parameters* params; Parameters single; };

template<unsigned N>
InlineTrials<N> pack_trials(size_t queries,size_t atoms,const double* xyz,
                            const double* sigma,const double* epsilon,const double* charge) {
    InlineTrials<N> trials{};
    std::copy_n(xyz,3*queries,trials.xyz);
    for(size_t a=0;a<atoms;++a)trials.params[a]={sigma[a],std::sqrt(epsilon[a]),charge[a]};
    return trials;
}
struct GridView {
    int mesh[3],boltzmann;
    double inverse[9],temperature;
    const size_t* site_type;
    const PoreMCCudaGridField* fields;
};

struct DeviceGrid {
    GridView view{};
    size_t sites=0;
    Buffer<double> energy,weight;
    Buffer<uint8_t> steep;
    Buffer<size_t> site_type;
    Buffer<PoreMCCudaGridField> fields;
};

size_t product(size_t left,size_t right) {
    if(left&&right>std::numeric_limits<size_t>::max()/left)
        throw std::overflow_error("CUDA short-range dimensions overflow");
    return left*right;
}

template<typename T>
void upload(Buffer<T>& buffer,const T* data,size_t count,cudaStream_t stream,const char* operation) {
    buffer.reserve(count);
    if(count)check(cudaMemcpyAsync(buffer.data,data,count*sizeof(T),cudaMemcpyHostToDevice,stream),operation);
}

struct GpuPairs {
    std::shared_ptr<struct DenseWorkspace> dense;
    int device=0;
    cudaStream_t stream=nullptr;
    std::string device_name;
    size_t grid_limit=0, framework_sites=0, guest_sites=0, max_host_neighbours=0;
    Geometry geometry{};
    Buffer<PoreMCCudaPairSite> framework, guests;
    Buffer<size_t> offsets;
    Buffer<uint32_t> neighbours;
    Buffer<double> xyz, result;
    Buffer<Parameters> parameters;
    Buffer<PairEnergy> atom_energy, tile_values;
    poremc_cuda::MappedResult<SmallResult> small;
    size_t queued_batches=0,queued_atoms=0;
    std::vector<Parameters> host_parameters;
    std::vector<std::unique_ptr<DeviceGrid>> grids;
    bool indexed=false,guests_valid=true;

    ~GpuPairs() {
        cudaSetDevice(device);
        if(stream)cudaStreamDestroy(stream);
    }

    void initialize(const PoreMCCudaPairHost& host,int selected) {
        device=selected;
        check(cudaSetDevice(device),"select CUDA short-range device");
        cudaDeviceProp properties{};
        check(cudaGetDeviceProperties(&properties,device),"query CUDA short-range device");
        device_name=properties.name;
        small.unavailable=!properties.canMapHostMemory;
        grid_limit=static_cast<size_t>(properties.maxGridSize[0]);
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"create CUDA short-range stream");
        std::copy_n(host.cell,9,geometry.cell);
        std::copy_n(host.inverse,9,geometry.inverse);
        std::copy_n(host.bins,3,geometry.bins);
        geometry.cutoff=host.cutoff;
        geometry.cutoff2=host.cutoff*host.cutoff;
        geometry.inverse_cutoff2=1/geometry.cutoff2;
        geometry.alpha=host.alpha;
        geometry.dsf_value=host.dsf_value;
        geometry.dsf_slope=host.dsf_slope;
        geometry.diagonal=host.diagonal;
        geometry.shifted=host.shifted;
        geometry.coulomb=host.coulomb;
        upload(framework,host.coordinates,host.sites,stream,"upload CUDA framework");
        max_host_neighbours=host.sites;
        if(host.query_cells) {
            max_host_neighbours=0;
            for(size_t i=0;i<host.query_cells;++i)
                max_host_neighbours=std::max(max_host_neighbours,host.offsets[i+1]-host.offsets[i]);
            upload(offsets,host.offsets,host.query_cells+1,stream,"upload framework neighbour offsets");
            upload(neighbours,host.neighbours,host.neighbour_entries,stream,"upload framework neighbours");
            indexed=true;
        }
        check(cudaStreamSynchronize(stream),"finish framework upload");
        framework_sites=host.sites;
    }
};

__device__ inline double site_energy(const Geometry& g,const double* f,const Parameters& probe,
                                     const PoreMCCudaPairSite& site) {
    const double r2=poremc_cuda::periodic_r2(f[0]-site.fraction[0],f[1]-site.fraction[1],
                                             f[2]-site.fraction[2],g.cell,g.diagonal);
    if(!(r2<g.cutoff2))return 0.;
    const double s=.5*(probe.sigma+site.sigma),s2=s*s;
    const double e4=4*probe.sqrt_epsilon*site.sqrt_epsilon;
    const double c=s2*g.inverse_cutoff2,c3=c*c*c;
    const double shift=g.shifted?e4*c3*(c3-1):0.;
    const double force=g.shifted==2?6*e4*c3*(1-2*c3):0.;
    return poremc_cuda::pair_value(r2,s2,e4,coulomb_constant*probe.charge*site.charge,
                                    shift,force,g.coulomb,g.cutoff,g.alpha,g.dsf_value,g.dsf_slope);
}

// Publish individual pair contributions, not tile sums. The next kernel can
// then reproduce the original per-lane additions even when blocks finish in
// a different order. Small trial inputs travel in the launch arguments.
__global__ void pair_tiles(Geometry geometry,InlineTrials<tiled_queries> trials,unsigned atoms,size_t frameworks,
                           const PoreMCCudaPairSite* framework,const size_t* offsets,
                           const uint32_t* neighbours,size_t guests,const PoreMCCudaPairSite* mobile,
                           size_t exclude_begin,size_t exclude_end,PairEnergy* values) {
    const unsigned q=blockIdx.y;
    const unsigned j=blockIdx.x*block_size+threadIdx.x;
    const double x[]={trials.xyz[3*q],trials.xyz[3*q+1],trials.xyz[3*q+2]};
    const double f[]={poremc_cuda::fractional_component(x,geometry.inverse,0),
                      poremc_cuda::fractional_component(x,geometry.inverse,1),
                      poremc_cuda::fractional_component(x,geometry.inverse,2)};
    const Parameters params=trials.params[q%atoms];
    size_t begin=0,end=frameworks;
    if(offsets) {
        int cell[3];
        for(int d=0;d<3;++d)cell[d]=min(int(f[d]*geometry.bins[d]),geometry.bins[d]-1);
        const size_t index=(size_t(cell[0])*geometry.bins[1]+cell[1])*geometry.bins[2]+cell[2];
        begin=offsets[index];end=offsets[index+1];
    }
    double h=0.,m=0.;
    if(j<end-begin)h=site_energy(geometry,f,params,framework[offsets?neighbours[begin+j]:begin+j]);
    if(j<guests&&(j<exclude_begin||j>=exclude_end))m=site_energy(geometry,f,params,mobile[j]);
    values[(q*gridDim.x+blockIdx.x)*block_size+threadIdx.x]={h,m};
}

__global__ void reduce_pair_tiles(unsigned tiles,unsigned atoms,const PairEnergy* values,
                                  PairEnergy* partial,double* energies) {
    __shared__ PairEnergy lane[block_size];
    const unsigned tid=threadIdx.x,q=blockIdx.x;
    const PairEnergy* base=values+q*tiles*block_size+tid;
    double h=0.,m=0.;
    for(unsigned k=0;k<tiles;++k) {
        const PairEnergy p=base[k*block_size];
        h+=p.framework;m+=p.guests;
    }
    lane[tid]={h,m};
    __syncthreads();
    if(tid<64) {
        lane[tid].framework+=lane[tid+64].framework;
        lane[tid].guests+=lane[tid+64].guests;
    }
    __syncthreads();
    if(tid<32) {
        h=lane[tid].framework+lane[tid+32].framework;
        m=lane[tid].guests+lane[tid+32].guests;
        for(unsigned stride=16;stride;stride/=2) {
            h+=__shfl_down_sync(0xffffffffu,h,stride);
            m+=__shfl_down_sync(0xffffffffu,m,stride);
        }
        if(!tid) {
            if(atoms==1)energies[q]=(0.0+h)+(0.0+m);
            else partial[q]={h,m};
        }
    }
}

__device__ double grid_site_energy(const GridView& grid,size_t site,const double* x) {
    int base[3];
    double t[3];
    for(int d=0;d<3;++d) {
        const double f=poremc_cuda::fractional_component(x,grid.inverse,d)*grid.mesh[d];
        base[d]=min(grid.mesh[d]-1,int(f));
        t[d]=f-base[d];
    }
    const auto field=grid.fields[grid.site_type[site]];
    const size_t cell=(size_t(base[0])*grid.mesh[1]+base[1])*grid.mesh[2]+base[2];
    const size_t ny=size_t(grid.mesh[1])+3,nz=size_t(grid.mesh[2])+3;
    const size_t start=(size_t(base[0])*ny+base[1])*nz+base[2];
    return poremc::packed_grid_value(field.energy+start,field.weight?field.weight+start:nullptr,
                                    ny,nz,t,field.steep[cell],grid.boltzmann,grid.temperature);
}

template<bool Reference,unsigned Width,typename Trials>
__global__ void pair_atoms(Geometry geometry,size_t queries,size_t atoms,Trials trials,
                          size_t frameworks,const PoreMCCudaPairSite* framework,
                          const size_t* offsets,const uint32_t* neighbours,
                          size_t guests,const PoreMCCudaPairSite* mobile,size_t exclude_begin,size_t exclude_end,
                          PairEnergy* partial,double* energies,GridView grid,size_t first) {
    __shared__ double host_sum[Width],guest_sum[Width];
    const unsigned tid=threadIdx.x;
    for(size_t i=blockIdx.x;i<queries;i+=gridDim.x) {
        const size_t atom=atoms==1?0:i%atoms;
        double local[3];
        const double* x;
        Parameters params;
        if constexpr(std::is_same_v<Trials,BufferedTrials>) {
            x=trials.xyz+3*i;
            params=atoms==1?trials.single:trials.params[atom];
        } else {
            local[0]=trials.xyz[3*i];local[1]=trials.xyz[3*i+1];local[2]=trials.xyz[3*i+2];
            x=local;
            params=trials.params[atom];
        }
        const double f[]={poremc_cuda::fractional_component(x,geometry.inverse,0),
                          poremc_cuda::fractional_component(x,geometry.inverse,1),
                          poremc_cuda::fractional_component(x,geometry.inverse,2)};
        double h=0.,m=0.;
        if constexpr(Reference) {
            if(!tid)h=grid_site_energy(grid,first+atom,x);
        } else {
            size_t begin=0,end=frameworks;
            if(offsets) {
                int cell[3];
                for(int d=0;d<3;++d)cell[d]=min(int(f[d]*geometry.bins[d]),geometry.bins[d]-1);
                const size_t index=(size_t(cell[0])*geometry.bins[1]+cell[1])*geometry.bins[2]+cell[2];
                begin=offsets[index];
                end=offsets[index+1];
            }
            for(size_t j=begin+tid;j<end;j+=blockDim.x)
                h+=site_energy(geometry,f,params,framework[offsets?neighbours[j]:j]);
        }
        for(size_t j=tid;j<guests;j+=blockDim.x)
            if(j<exclude_begin||j>=exclude_end)m+=site_energy(geometry,f,params,mobile[j]);
        if constexpr(Width>32) {
            if constexpr(!Reference)host_sum[tid]=h;
            guest_sum[tid]=m;
            __syncthreads();
            for(unsigned stride=Width/2;stride>32;stride/=2) {
                if(tid<stride) {
                    if constexpr(!Reference)host_sum[tid]+=host_sum[tid+stride];
                    guest_sum[tid]+=guest_sum[tid+stride];
                }
                __syncthreads();
            }
        }
        if(tid<32) {
            if constexpr(Width>32) {
                m=guest_sum[tid]+guest_sum[tid+32];
                if constexpr(!Reference)h=host_sum[tid]+host_sum[tid+32];
            }
            for(unsigned stride=16;stride;stride/=2) {
                m+=__shfl_down_sync(0xffffffffu,m,stride);
                if constexpr(!Reference)h+=__shfl_down_sync(0xffffffffu,h,stride);
            }
            if(!tid) {
                // A single site is already the whole candidate.
                if(atoms==1)energies[i]=(0.0+h)+(0.0+m);
                else partial[i]={h,m};
            }
        }
        if constexpr(Width>32)__syncthreads();
    }
}

__global__ void sum_pairs(size_t batches,size_t atoms,const PairEnergy* partial,double* energies) {
    for(size_t b=size_t(blockIdx.x)*blockDim.x+threadIdx.x;b<batches;b+=size_t(gridDim.x)*blockDim.x) {
        double h=0.,m=0.;
        for(size_t a=0;a<atoms;++a) {
            const auto value=partial[b*atoms+a];
            h+=value.framework;
            m+=value.guests;
        }
        energies[b]=h+m;
    }
}

template<bool Reference>
void evaluate(GpuPairs& g,const DeviceGrid* grid,size_t first,size_t batches,size_t atoms,
              const double* xyz,const double* sigma,const double* epsilon,const double* charge,
              size_t exclude_begin,size_t exclude_end,int parts,double* out,SmallResult* mapped=nullptr) {
    if(!batches)return;
    const size_t hosts=parts&POREMC_PAIR_FRAMEWORK?g.framework_sites:0;
    const size_t guests=parts&POREMC_PAIR_GUESTS?g.guest_sites:0;
    if(exclude_begin>exclude_end||exclude_end>guests)throw std::invalid_argument("invalid CUDA guest exclusion span");
    if(!atoms||(!Reference&&!hosts&&!guests)) {std::fill_n(out,batches,0.);return;}
    const size_t queries=product(batches,atoms);
    check(cudaSetDevice(g.device),"select CUDA short-range device");
    if(!mapped){
        g.result.reserve(batches);
        if(atoms>1)g.atom_energy.reserve(queries);
    }
    auto* partial=mapped?mapped->atom:g.atom_energy.data;
    auto* result=mapped?mapped->single:g.result.data;
    const size_t* offsets=hosts&&g.indexed?g.offsets.data:nullptr;
    const size_t longest=std::max(hosts?g.max_host_neighbours:0,guests);
    // Bound the intermediate buffer at 16 MiB and keep small neighbour lists
    // on the existing single-kernel path.
    if(!Reference&&queries<=tiled_queries&&longest>=768&&longest<=65536) {
        auto trials=pack_trials<tiled_queries>(queries,atoms,xyz,sigma,epsilon,charge);
        const unsigned tiles=static_cast<unsigned>((longest+block_size-1)/block_size);
        g.tile_values.reserve(queries*tiles*block_size);
        pair_tiles<<<dim3(tiles,static_cast<unsigned>(queries)),block_size,0,g.stream>>>(
            g.geometry,trials,static_cast<unsigned>(atoms),hosts,g.framework.data,offsets,g.neighbours.data,
            guests,g.guests.data,exclude_begin,exclude_end,g.tile_values.data);
        check(cudaGetLastError(),"launch CUDA short-range neighbour tiles");
        reduce_pair_tiles<<<static_cast<unsigned>(queries),block_size,0,g.stream>>>(
            tiles,static_cast<unsigned>(atoms),g.tile_values.data,partial,result);
        check(cudaGetLastError(),"reduce CUDA short-range neighbour tiles");
    } else {
        auto launch=[&](auto trials){
            auto width_launch=[&](auto width){
                constexpr unsigned lanes=decltype(width)::value;
                pair_atoms<Reference,lanes><<<static_cast<unsigned>(std::min(queries,g.grid_limit)),lanes,0,g.stream>>>(
                    g.geometry,queries,atoms,trials,hosts,g.framework.data,offsets,g.neighbours.data,
                    guests,g.guests.data,exclude_begin,exclude_end,partial,result,grid?grid->view:GridView{},first);
            };
            if(!hosts&&guests<=32)width_launch(std::integral_constant<unsigned,32>{});
            else width_launch(std::integral_constant<unsigned,block_size>{});
        };
        if(queries<=inline_queries)launch(pack_trials<inline_queries>(queries,atoms,xyz,sigma,epsilon,charge));
        else {
            Parameters single{};
            if(atoms==1)single={sigma[0],std::sqrt(epsilon[0]),charge[0]};
            else {
                g.host_parameters.resize(atoms);
                for(size_t a=0;a<atoms;++a)g.host_parameters[a]={sigma[a],std::sqrt(epsilon[a]),charge[a]};
                upload(g.parameters,g.host_parameters.data(),atoms,g.stream,"upload short-range trial parameters");
            }
            upload(g.xyz,xyz,product(3,queries),g.stream,"upload short-range trial coordinates");
            launch(BufferedTrials{g.xyz.data,g.parameters.data,single});
        }
        check(cudaGetLastError(),"launch CUDA short-range pairs");
    }
    if(mapped)return;
    if(atoms>1) {
        const auto blocks=static_cast<unsigned>(std::min((batches-1)/block_size+1,g.grid_limit));
        sum_pairs<<<blocks,block_size,0,g.stream>>>(batches,atoms,g.atom_energy.data,g.result.data);
        check(cudaGetLastError(),"launch CUDA short-range reduction");
    }
    check(cudaMemcpyAsync(out,g.result.data,batches*sizeof(double),cudaMemcpyDeviceToHost,g.stream),
          "download short-range energies");
    check(cudaStreamSynchronize(g.stream),"finish CUDA short-range batch");
}
}

#include "dense_loop.cuh"

extern "C" {
int poremc_pair_cuda_small_begin(void* context,size_t batches,size_t atoms,const double* xyz,
                                const double* sigma,const double* epsilon,const double* charge,
                                size_t begin,size_t end,int parts) {
    auto& g=*static_cast<GpuPairs*>(context);
    try {
        if(g.queued_batches)throw std::logic_error("outstanding CUDA pair batch");
        if(!atoms||!batches||batches>POREMC_SMALL_PAIR_SITES/atoms||
           !(((parts&POREMC_PAIR_FRAMEWORK)&&g.framework_sites)||((parts&POREMC_PAIR_GUESTS)&&g.guest_sites)))return 1;
        check(cudaSetDevice(g.device),"select CUDA small-pair device");
        if(!g.small.prepare())return 1;
        evaluate<false>(g,nullptr,0,batches,atoms,xyz,sigma,epsilon,charge,begin,end,parts,nullptr,g.small.device);
        g.queued_batches=batches;g.queued_atoms=atoms;
        return 0;
    } catch(const std::exception& e){cudaStreamSynchronize(g.stream);pair_error=e.what();return -1;}
}

int poremc_pair_cuda_small_finish(void* context,double* out) {
    auto& g=*static_cast<GpuPairs*>(context);
    const size_t batches=g.queued_batches,atoms=g.queued_atoms;
    g.queued_batches=0;
    try {
        if(!batches)throw std::logic_error("no outstanding CUDA pair batch");
        check(cudaSetDevice(g.device),"select CUDA small-pair result device");
        check(cudaStreamSynchronize(g.stream),"finish CUDA small-pair batch");
        if(!out)return 0;
        if(atoms==1)std::copy_n(g.small.host->single,batches,out);
        else for(size_t b=0;b<batches;++b){
            double h=0.,m=0.;
            for(size_t a=0;a<atoms;++a){
                const auto v=g.small.host->atom[b*atoms+a];
                h+=v.framework;m+=v.guests;
            }
            out[b]=h+m;
        }
        return 0;
    } catch(const std::exception& e){pair_error=e.what();return -1;}
}

void* poremc_pair_cuda_create(const PoreMCCudaPairHost* host,int device) {
    try {
        if(!host)throw std::invalid_argument("null CUDA framework");
        auto pairs=std::make_unique<GpuPairs>();
        pairs->initialize(*host,device);
        return pairs.release();
    } catch(const std::exception& error) {
        pair_error=error.what();
        return nullptr;
    }
}

void poremc_pair_cuda_destroy(void* context) { delete static_cast<GpuPairs*>(context); }
const char* poremc_pair_cuda_error() { return pair_error.c_str(); }
const char* poremc_pair_cuda_device(void* context) {
    return static_cast<GpuPairs*>(context)->device_name.c_str();
}

int poremc_pair_cuda_upload_guests(void* context,size_t sites,const PoreMCCudaPairSite* coords) {
    size_t uploaded=0;
    return poremc_pair_cuda_update_guests(context,sites,coords,0,sites,&uploaded);
}

int poremc_pair_cuda_update_guests(void* context,size_t sites,const PoreMCCudaPairSite* coords,
                                  size_t begin,size_t end,size_t* uploaded) {
    auto& g=*static_cast<GpuPairs*>(context);
    try {
        if(begin>end||end>sites||(sites>g.guest_sites&&(begin>g.guest_sites||end!=sites)))
            throw std::invalid_argument("invalid CUDA guest update span");
        check(cudaSetDevice(g.device),"select CUDA guest device");
        if(sites>g.guests.capacity) {
            const auto capacity=g.guests.capacity;
            g.guests.reserve(capacity<=std::numeric_limits<size_t>::max()/2?std::max(sites,2*capacity):sites);
            g.guests_valid=false;
        }
        if(!g.guests_valid){begin=0;end=sites;}
        if(begin<end) {
            g.guests_valid=false;
            check(cudaMemcpyAsync(g.guests.data+begin,coords+begin,(end-begin)*sizeof(*coords),
                                  cudaMemcpyHostToDevice,g.stream),"upload accepted guest range");
            check(cudaStreamSynchronize(g.stream),"finish accepted guest upload");
        }
        g.guests_valid=true;
        g.guest_sites=sites;
        *uploaded=end-begin;
        return 0;
    } catch(const std::exception& error) {
        cudaStreamSynchronize(g.stream);
        pair_error=error.what();
        return -1;
    }
}

int poremc_pair_cuda_add_grid(void* context,const PoreMCCudaHostGrid* host,size_t* index) {
    auto& g=*static_cast<GpuPairs*>(context);
    try {
        check(cudaSetDevice(g.device),"select CUDA reference grid device");
        auto grid=std::make_unique<DeviceGrid>();
        size_t points=1,packed=1;
        for(int d=0;d<3;++d) {
            points=product(points,size_t(host->mesh[d]));
            packed=product(packed,size_t(host->mesh[d])+3);
        }
        grid->energy.reserve(product(packed,host->types));
        if(host->fields[0].weight)grid->weight.reserve(product(packed,host->types));
        grid->steep.reserve(product(points,host->types));
        std::vector<PoreMCCudaGridField> fields(host->types);
        for(size_t i=0;i<host->types;++i) {
            const auto& field=host->fields[i];
            auto* energy=grid->energy.data+i*packed;
            auto* weight=grid->weight.data?grid->weight.data+i*packed:nullptr;
            auto* steep=grid->steep.data+i*points;
            check(cudaMemcpyAsync(energy,field.energy,packed*sizeof(double),cudaMemcpyHostToDevice,g.stream),"upload reference energies");
            if(weight)check(cudaMemcpyAsync(weight,field.weight,packed*sizeof(double),cudaMemcpyHostToDevice,g.stream),"upload reference Boltzmann weights");
            check(cudaMemcpyAsync(steep,field.steep,points*sizeof(uint8_t),cudaMemcpyHostToDevice,g.stream),"upload reference steep cells");
            fields[i]={energy,weight,steep};
        }
        upload(grid->site_type,host->site_type,host->sites,g.stream,"upload reference site map");
        upload(grid->fields,fields.data(),host->types,g.stream,"upload reference fields");
        check(cudaStreamSynchronize(g.stream),"finish reference grid upload");
        std::copy_n(host->mesh,3,grid->view.mesh);
        std::copy_n(host->inverse,9,grid->view.inverse);
        grid->view.boltzmann=host->boltzmann;grid->view.temperature=host->temperature;
        grid->view.fields=grid->fields.data;grid->view.site_type=grid->site_type.data;
        grid->sites=host->sites;
        *index=g.grids.size();
        g.grids.push_back(std::move(grid));
        return 0;
    } catch(const std::exception& error) {
        cudaStreamSynchronize(g.stream);
        pair_error=error.what();
        return -1;
    }
}

int poremc_pair_cuda_energy(void* context,size_t batches,size_t atoms,const double* xyz,
                           const double* sigma,const double* epsilon,const double* charge,
                           size_t exclude_begin,size_t exclude_end,int parts,double* out) {
    auto& g=*static_cast<GpuPairs*>(context);
    try {
        evaluate<false>(g,nullptr,0,batches,atoms,xyz,sigma,epsilon,charge,exclude_begin,exclude_end,parts,out);
        return 0;
    } catch(const std::exception& error) {
        cudaStreamSynchronize(g.stream);
        pair_error=error.what();
        return -1;
    }
}

int poremc_pair_cuda_grid_energy(void* context,size_t index,size_t first,size_t batches,size_t atoms,
                                const double* xyz,const double* sigma,const double* epsilon,const double* charge,
                                size_t exclude_begin,size_t exclude_end,int parts,double* out) {
    auto& g=*static_cast<GpuPairs*>(context);
    try {
        const auto& grid=*g.grids.at(index);
        if(first>grid.sites||atoms>grid.sites-first)throw std::invalid_argument("invalid reference site range");
        evaluate<true>(g,&grid,first,batches,atoms,xyz,sigma,epsilon,charge,exclude_begin,exclude_end,parts,out);
        return 0;
    } catch(const std::exception& error) {
        cudaStreamSynchronize(g.stream);
        pair_error=error.what();
        return -1;
    }
}
}
