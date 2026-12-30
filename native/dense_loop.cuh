// Included once by short_range_cuda.cu. One nonblocking stream per batch.
// All threads of a CTA follow one sequential Markov chain. A rejected trial
// cannot change the accepted particle array, pair matrix or Fourier bath.
namespace {
constexpr int DC_WIDTH=128, DC_SITES=16, DC_CACHE=512, DC_H=12;
constexpr double DC_TAU=6.28318530717958647692528676656;
struct DcPoint { double x,y,z; };
struct DcSite { DcPoint body; Parameters force; };
struct DcState {
    int n, available, by_x[32], error;
    double energy;
    uint64_t moves[10], stages[20], accepts, exact, reciprocal, reads, grid_sites, rebases;
};
struct DcMask {
    uint32_t eligible[1024], open[1024], plane[32][1024];
    int depth[1024];
};
struct DcCoeff;
struct DcView {
    Geometry geo;
    GridView grid;
    int atoms, hosts, modes, offsets, capacity, harmonic, reuse;
    uint64_t seed, first, burn, every;
    double temperature, bias, logz, ratio, step, angle, cdf[5];
    double internal, reference, self, bg, host_q, host_energy, q;
    const PoreMCCudaPairSite* framework;
    const DenseOffset* stencil;
    const DenseMode* mode;
    const DcCoeff* coeff;
    const DenseBoysTerms* radial;
    const DcSite* site;
    DcState* state;
    DcMask* mask;
    DcPoint *xyz,*fraction;
    double2 *spectrum,*change,*local;
    double *pairs,*trial;
    float *guide,*pending;
    uint64_t* counts;
    double* energies;
};
struct DcShared {
    DcState s;
    DcPoint candidate[DC_SITES], frac[DC_SITES];
    // Axis harmonics for new and old poses, only for molecules of <=4 sites.
    double2 powers[2][4][3][2*DC_H+1];
    double u[12], reduction[DC_WIDTH/32], result;
    double host, ref, delta, logq, exact;
    int move, index, key, oldkey, pass, chosen;
};

__device__ inline DcPoint dc_add(DcPoint a,DcPoint b){return {a.x+b.x,a.y+b.y,a.z+b.z};}
__device__ inline DcPoint dc_sub(DcPoint a,DcPoint b){return {a.x-b.x,a.y-b.y,a.z-b.z};}
__device__ inline DcPoint dc_scale(DcPoint a,double s){return {a.x*s,a.y*s,a.z*s};}
__device__ inline double dc_dot(DcPoint a,DcPoint b){return a.x*b.x+a.y*b.y+a.z*b.z;}
__device__ inline DcPoint dc_cross(DcPoint a,DcPoint b){
    return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};
}
__device__ inline DcPoint dc_mul(DcPoint p,const double* h){
    return {p.x*h[0]+p.y*h[3]+p.z*h[6],p.x*h[1]+p.y*h[4]+p.z*h[7],p.x*h[2]+p.y*h[5]+p.z*h[8]};
}
__device__ inline DcPoint dc_fraction(DcPoint p,const Geometry& g){
    DcPoint f=dc_mul(p,g.inverse);
    return {f.x-floor(f.x),f.y-floor(f.y),f.z-floor(f.z)};
}
__device__ inline int dc_key(const DcView& d,const DcPoint* x){
    DcPoint c{};
    for(int a=0;a<d.atoms;++a)c=dc_add(c,x[a]);
    DcPoint f=dc_fraction(dc_scale(c,1./d.atoms),d.geo);
    return (min(31,int(f.x*32))*32+min(31,int(f.y*32)))*32+min(31,int(f.z*32));
}
// Philox4x32-10. (global attempt, draw slot) is a unique counter, independent
// of the number of kernels, checkpoint boundaries and rejected candidates.
__device__ inline double dc_uniform(uint64_t seed,uint64_t step,unsigned slot){
    uint32_t x=uint32_t(step),y=uint32_t(step>>32),z=slot,w=0,k0=uint32_t(seed),k1=uint32_t(seed>>32);
    #pragma unroll
    for(int r=0;r<10;++r){
        const uint32_t a=0xD2511F53u,b=0xCD9E8D57u;
        const uint32_t nx=__umulhi(b,z)^y^k0,nz=__umulhi(a,x)^w^k1;
        y=b*z;w=a*x;x=nx;z=nz;
        k0+=0x9E3779B9u;k1+=0xBB67AE85u;
    }
    return (double((uint64_t(x)<<20)|(y>>12))+.5)*0x1p-52;
}
__device__ inline double dc_sum(double v,DcShared& b){
    const int t=threadIdx.x,lane=t&31;
    for(int n=16;n;n>>=1)v+=__shfl_down_sync(0xffffffffu,v,n);
    if(!lane)b.reduction[t>>5]=v;
    __syncthreads();
    if(!t)b.result=(b.reduction[0]+b.reduction[1])+(b.reduction[2]+b.reduction[3]);
    __syncthreads();
    return b.result;
}

__device__ inline int dc_row(int key,int xy){
    return ((((key>>10)+(xy>>5))&31)<<5)|(((key>>5)+xy)&31);
}
__device__ inline unsigned dc_once(const DcMask& m,int r){
    unsigned one=m.plane[0][r];
    for(int k=1;k<m.depth[r];++k)one&=~m.plane[k][r];
    return one;
}
// Each periodic offset owns a different 32-bit row, even for a tiny cell.
// Only the integer totals need atomic updates. The bit planes have one writer.
__device__ void dc_change(const DcView& d,DcShared& b,int key,bool add){
    DcMask& m=*d.mask;
    for(int j=threadIdx.x;j<d.offsets;j+=DC_WIDTH){
        const DenseOffset s=d.stencil[j];
        const int r=dc_row(key,s.xy);
        unsigned bits=__funnelshift_l(s.bits,s.bits,key&31)&m.eligible[r];
        if(!bits)continue;
        const unsigned changed=bits&(add?m.open[r]:dc_once(m,r));
        m.open[r]^=changed;
        int k=0;
        while(bits&&k<32){
            unsigned old=m.plane[k][r];
            m.plane[k++][r]=old^bits;
            bits&=add?old:~old;
        }
        if(bits)atomicExch(&b.s.error,2);
        m.depth[r]=max(k,m.depth[r]);
        if(changed){
            int n=(add?-1:1)*__popc(changed);
            atomicAdd(&b.s.by_x[r>>5],n);atomicAdd(&b.s.available,n);
        }
    }
    __syncthreads();
}
__device__ inline double dc_logq(const DcView& d,int n,bool open){
    return n?log(1.-d.bias+(open?d.bias*32768./n:0.)):0.;
}
__device__ inline bool dc_open(const DcView& d,int key){
    return d.mask->open[key>>5]&(1u<<(key&31));
}
// Virtual deletion constructs the reverse normalisation without mutating
// the cavity on rejected deletions.
__device__ void dc_reverse(const DcView& d,DcShared& b,int key){
    int freed=0;
    for(int j=threadIdx.x;j<d.offsets;j+=DC_WIDTH){
        DenseOffset s=d.stencil[j];
        freed+=__popc(__funnelshift_l(s.bits,s.bits,key&31)&dc_once(*d.mask,dc_row(key,s.xy)));
    }
    const int count=b.s.available+int(dc_sum(freed,b));
    if(!threadIdx.x)b.logq=dc_logq(d,count,dc_once(*d.mask,key>>5)&(1u<<(key&31)));
    __syncthreads();
}
__device__ inline int dc_prefix(int v){
    for(int s=1;s<32;s*=2){
        const int other=__shfl_up_sync(0xffffffffu,v,s);
        if(int(threadIdx.x)>=s)v+=other;
    }
    return v;
}
__device__ void dc_draw(const DcView& d,DcShared& b){
    const int t=threadIdx.x;
    if(t<32&&b.s.available&&b.u[2]<d.bias){
        int rank=min(b.s.available-1,int(b.u[3]*b.s.available));
        int end=dc_prefix(b.s.by_x[t]);
        int x=__ffs(__ballot_sync(0xffffffffu,end>rank))-1;
        if(x<0){if(!t){b.s.error=2;b.chosen=-1;}}
        else{
            rank-=__shfl_sync(0xffffffffu,end-b.s.by_x[t],x);
            unsigned bits=d.mask->open[x*32+t];
            int size=__popc(bits);
            end=dc_prefix(size);
            if(rank>=end-size&&rank<end){
                rank-=end-size;
                while(rank--)bits&=bits-1;
                b.chosen=(x*32+t)*32+__ffs(bits)-1;
            }
        }
    }else if(!t)b.chosen=-1;
    __syncthreads();
}

__device__ inline DcPoint dc_centroid(const DcPoint* x,int n){
    DcPoint c{};
    for(int a=0;a<n;++a)c=dc_add(c,x[a]);
    return dc_scale(c,1./n);
}
__device__ void dc_pose(const DcView& d,DcShared& b){
    const int a=threadIdx.x;
    const bool fresh=b.move==0||b.move==4;
    if(fresh)dc_draw(d,b);
    if(a<d.atoms){
        const auto* old=d.xyz+size_t(b.index)*d.atoms;
        const auto u=b.u;
        DcPoint p;
        if(b.move==2){
            p=dc_add(old[a],dc_scale({2*u[4]-1.,2*u[5]-1.,2*u[6]-1.},d.step));
        }else if(fresh){
            const int k=b.chosen;
            DcPoint f={u[4],u[5],u[6]};
            if(k>=0)f=dc_scale(dc_add(f,{double(k>>10),double((k>>5)&31),double(k&31)}),1./32.);
            p=dc_mul(f,d.geo.cell);
            if(d.atoms>1){
                // Uniform quaternion (Haar measure on SO(3)).
                double s,c,v,w;
                sincos(DC_TAU*u[8],&s,&c);sincos(DC_TAU*u[9],&v,&w);
                const DcPoint q={sqrt(1.-u[7])*s,sqrt(1.-u[7])*c,sqrt(u[7])*v};
                const DcPoint z=d.site[a].body;
                const DcPoint t=dc_scale(dc_cross(q,z),2.);
                p=dc_add(p,dc_add(z,dc_add(dc_scale(t,sqrt(u[7])*w),dc_cross(q,t))));
            }
        }else{
            const DcPoint center=dc_centroid(old,d.atoms),v=dc_sub(old[a],center);
            const double z=2*u[4]-1.,r=sqrt(fmax(0.,1.-z*z));
            double ss,cc,s,c;
            sincos(DC_TAU*u[5],&ss,&cc);sincos((2*u[6]-1.)*d.angle,&s,&c);
            const DcPoint axis={r*cc,r*ss,z};
            p=dc_add(center,dc_add(dc_scale(v,c),dc_add(dc_scale(dc_cross(axis,v),s),
                     dc_scale(axis,(1.-c)*dc_dot(axis,v)))));
        }
        b.candidate[a]=p;
    }
    __syncthreads();
    // Every lane must see the unwrapped first site before lane zero writes.
    DcPoint f=dc_mul(b.candidate[0],d.geo.inverse);
    DcPoint shift=dc_mul({floor(f.x),floor(f.y),floor(f.z)},d.geo.cell);
    __syncthreads();
    if(a<d.atoms){
        b.candidate[a]=dc_sub(b.candidate[a],shift);
        b.frac[a]=dc_fraction(b.candidate[a],d.geo);
    }
    __syncthreads();
    if(!a)b.key=dc_key(d,b.candidate);
    __syncthreads();
}

// Mixed coefficients are computed once per species. Group off-diagonal
// sites symmetrically so swap-delete and restart give identical pair rows.
struct DcCoeff {double s2,e4,shift,force,qq;};
__device__ inline double dc_pair(const DcView& d,DcPoint a,DcPoint b,const DcCoeff& p){
    const auto& g=d.geo;
    double r2=poremc_cuda::periodic_r2(a.x-b.x,a.y-b.y,a.z-b.z,g.cell,g.diagonal);
    if(!(r2<g.cutoff2))return 0.;
    if(!d.radial||r2==0.||p.force!=0.)
        return poremc_cuda::pair_value(r2,p.s2,p.e4,p.qq,p.shift,p.force,g.coulomb,g.cutoff,g.alpha,0.,0.);
    double u=0.;
    if(p.e4&&p.s2){
        double v=p.s2/r2,t=v*v*v;
        u=__fma_rn(p.e4*t,t-1.,-p.shift);
    }
    if(!p.qq||isinf(u))return u;
    double x=(g.alpha*g.alpha)*r2;
    int i=int(64*x);
    const double t=x-(i+.5)/64.;
    const auto& c=d.radial[i].c;
    double v=c[5];
    #pragma unroll
    for(int k=4;k>=0;--k)v=__fma_rn(v,t,c[k]);
    return __fma_rn(p.qq,rsqrt(r2)-v,u);
}
__device__ inline double dc_molecule(const DcView& d,const DcPoint* a,const DcPoint* b){
    double sum=0.;
    for(int i=0;i<d.atoms;++i){
        const auto* row=d.coeff+i*d.atoms;
        sum+=dc_pair(d,a[i],b[i],row[i]);
        for(int j=0;j<i;++j)
            sum+=dc_pair(d,a[i],b[j],row[j])+dc_pair(d,a[j],b[i],row[j]);
    }
    return sum;
}
// Deterministic, symmetric *proposal* energy only. Clamp close contacts so
// every finite physical state has positive support. Both directions use the
// same FP32 function. Stage two subtracts its entire contribution in FP64.
__device__ inline float dc_guide_pair(const DcView& d,DcPoint a,DcPoint b,const DcCoeff& p){
    float u=float(a.x)-float(b.x),v=float(a.y)-float(b.y),w=float(a.z)-float(b.z);
    u-=nearbyintf(u);v-=nearbyintf(v);w-=nearbyintf(w);
    const auto* h=d.geo.cell;
    float x=fmaf(u,float(h[0]),fmaf(v,float(h[3]),w*float(h[6])));
    float y=fmaf(u,float(h[1]),fmaf(v,float(h[4]),w*float(h[7])));
    float z=fmaf(u,float(h[2]),fmaf(v,float(h[5]),w*float(h[8])));
    float r2=fmaf(x,x,fmaf(y,y,z*z));
    if(!(r2<float(d.geo.cutoff2)))return 0.f;
    const float inv=rsqrtf(fmaxf(r2,1.e-8f));
    float t=fminf(128.f,float(p.s2)*inv*inv);t*=t*t;
    float lj=fmaf(float(p.e4)*t,t-1.f,-float(p.shift));
    // Abramowitz and Stegun 7.1.26. The exact cutoff, force shift and
    // Ewald-real values enter the target through dc_pair.
    const float ar=float(d.geo.alpha)*r2*inv;
    const float f=__frcp_rn(fmaf(.3275911f,ar,1.f));
    float y0=fmaf(1.061405429f,f,-1.453152027f);
    y0=fmaf(y0,f,1.421413741f);y0=fmaf(y0,f,-.284496736f);
    y0=fmaf(y0,f,.254829592f);
    const float coul=float(p.qq)*inv*(f*y0*__expf(-ar*ar));
    return fmaxf(-1.e8f,fminf(1.e8f,lj+coul));
}
__device__ inline float dc_guide(const DcView& d,const DcPoint* a,const DcPoint* b){
    float u=0.f;
    for(int i=0;i<d.atoms;++i){
        const auto* p=d.coeff+i*d.atoms;
        u+=dc_guide_pair(d,a[i],b[i],p[i]);
        for(int j=0;j<i;++j)
            u+=dc_guide_pair(d,a[i],b[j],p[j])+dc_guide_pair(d,a[j],b[i],p[j]);
    }
    return u;
}
__device__ inline float dc_old_guide(const DcView& d,int i,int j){
    if(i<DC_CACHE&&j<DC_CACHE)return d.guide[i*DC_CACHE+j];
    return dc_guide(d,d.fraction+size_t(i)*d.atoms,d.fraction+size_t(j)*d.atoms);
}
__device__ inline double dc_current(const DcView& d,int i,int j){
    if(i==j)return 0.;
    if(i<DC_CACHE&&j<DC_CACHE)return d.pairs[i*DC_CACHE+j];
    return dc_molecule(d,d.fraction+size_t(i)*d.atoms,d.fraction+size_t(j)*d.atoms);
}
__device__ inline double dc_grid(const DcView& d,const DcPoint* xyz,DcShared& b){
    const int t=threadIdx.x;
    double v=0.;
    if(t<d.atoms){
        const auto r=xyz[t];const double p[]={r.x,r.y,r.z};
        v=grid_site_energy(d.grid,t,p);
    }
    return dc_sum(v,b)+d.reference;
}
__device__ inline double dc_host(const DcView& d,const DcPoint* f,DcShared& b){
    double sum=0.;
    for(int i=threadIdx.x;i<d.hosts;i+=DC_WIDTH){
        const auto* h=d.framework[i].fraction;
        const DcPoint y={h[0],h[1],h[2]};
        const auto* params=d.coeff+d.atoms*d.atoms+i;
        for(int a=0;a<d.atoms;++a)
            sum+=dc_pair(d,f[a],y,params[size_t(a)*d.hosts]);
    }
    return dc_sum(sum,b)+d.internal;
}
__global__ void dc_prepare(DcView d,int n){
    __shared__ DcShared b;
    const int i=blockIdx.x,t=threadIdx.x;
    if(i>=n)return;
    const auto x=d.xyz+size_t(i)*d.atoms;
    auto f=d.fraction+size_t(i)*d.atoms;
    if(t<d.atoms)f[t]=dc_fraction(x[t],d.geo);
    __syncthreads();
    const double h=dc_host(d,f,b),ref=d.modes?dc_grid(d,x,b):h;
    if(!t)d.local[i]=make_double2(h,ref);
    if(i<DC_CACHE)for(int j=t;j<i;j+=DC_WIDTH){
        DcPoint other[DC_SITES];
        const auto y=d.xyz+size_t(j)*d.atoms;
        for(int a=0;a<d.atoms;++a)other[a]=dc_fraction(y[a],d.geo);
        const double e=dc_molecule(d,f,other);
        d.pairs[i*DC_CACHE+j]=d.pairs[j*DC_CACHE+i]=e;
        if(d.modes)d.guide[i*DC_CACHE+j]=d.guide[j*DC_CACHE+i]=dc_guide(d,f,other);
    }
}
__device__ inline double2 dc_product(double2 a,double2 b){
    return make_double2(__fma_rn(a.x,b.x,-a.y*b.y),__fma_rn(a.y,b.x,a.x*b.y));
}
__device__ inline double2 dc_structure(const DcView& d,const DenseMode& m,
                                        const DcPoint* x,const DcShared& b,int side){
    double2 v={0.,0.};
    for(int a=0;a<d.atoms;++a){
        double2 w;
        if(d.harmonic){
            const auto p=b.powers[side][a];
            w=dc_product(dc_product(p[0][m.h[0]+DC_H],p[1][m.h[1]+DC_H]),p[2][m.h[2]+DC_H]);
        }else{
            const DcPoint r=x[a];
            sincos(r.x*m.k[0]+r.y*m.k[1]+r.z*m.k[2],&w.y,&w.x);
        }
        const double q=d.site[a].force.charge;
        v.x+=q*w.x;v.y+=q*w.y;
    }
    return v;
}
__device__ double dc_reciprocal(const DcView& d,DcShared& b){
    const int t=threadIdx.x;
    const bool add=b.move!=1,remove=b.move!=0;
    const auto old=d.xyz+size_t(b.index)*d.atoms;
    if(d.harmonic){
        // Reuse three short banks of harmonics instead of evaluating
        // trigonometric functions for every site of every Fourier mode.
        if(t<6*d.atoms){
            const int side=t/(3*d.atoms),a=(t/3)%d.atoms,k=t%3;
            if(side?remove:add){
                const auto f=side?d.fraction[size_t(b.index)*d.atoms+a]:b.frac[a];
                double2 v; sincos(DC_TAU*(k==0?f.x:k==1?f.y:f.z),&v.y,&v.x);
                double2* p=b.powers[side][a][k]+DC_H;
                double2 z={1.,0.};p[0]=z;
                for(int h=1;h<=d.harmonic;++h){
                    z=dc_product(z,v);p[h]=z;p[-h]=make_double2(z.x,-z.y);
                }
            }
        }
        __syncthreads();
    }
    double sum=0.;
    for(int i=t;i<d.modes;i+=DC_WIDTH){
        const auto& mode=d.mode[i];
        double2 v=add?dc_structure(d,mode,b.candidate,b,0):make_double2(0.,0.);
        if(remove){
            const double2 w=dc_structure(d,mode,old,b,1);
            v.x-=w.x;v.y-=w.y;
        }
        const double2 s=d.spectrum[i];
        sum+=mode.weight*(v.x*(2.*s.x+v.x)+v.y*(2.*s.y+v.y));
        d.change[i]=v;
    }
    const int dn=int(add)-int(remove);
    const double dq=dn*d.q;
    return dc_sum(sum,b)+dn*d.self+d.bg*dq*(2.*(d.host_q+b.s.n*d.q)+dq);
}
__device__ void dc_commit(const DcView& d,DcShared& b){
    const int i=b.index,n=b.s.n,t=threadIdx.x,last=n-1;
    const bool remove=b.move==1;
    if(b.move!=0&&b.move!=4)dc_change(d,b,b.oldkey,false);
    if(!remove)dc_change(d,b,b.key,true);
    if(i<DC_CACHE&&(!remove||i!=last)){
        for(int j=t;j<min(n-int(remove),DC_CACHE);j+=DC_WIDTH)if(j!=i){
            double u=remove?dc_current(d,last,j):d.trial[j];
            d.pairs[i*DC_CACHE+j]=d.pairs[j*DC_CACHE+i]=u;
            if(d.modes){
                float v=remove?dc_old_guide(d,last,j):d.pending[j];
                d.guide[i*DC_CACHE+j]=d.guide[j*DC_CACHE+i]=v;
            }
        }
    }
    __syncthreads();
    if(t<d.atoms){
        const size_t a=size_t(i)*d.atoms+t,z=size_t(last)*d.atoms+t;
        d.xyz[a]=remove?d.xyz[z]:b.candidate[t];
        d.fraction[a]=remove?d.fraction[z]:b.frac[t];
    }
    for(int k=t;k<d.modes;k+=DC_WIDTH){
        d.spectrum[k].x+=d.change[k].x;d.spectrum[k].y+=d.change[k].y;
    }
    if(!t){
        d.local[i]=remove?d.local[last]:make_double2(b.host,b.ref);
        b.s.n+=int(b.move==0)-int(remove);
        b.s.energy=b.s.n?b.s.energy+b.delta:0.;
        ++b.s.moves[2*b.move+1];++b.s.accepts;
        if(d.modes)++b.s.stages[4*b.move+3];
    }
    __syncthreads();
}
__device__ void dc_rebase(const DcView& d,DcShared& b){
    const int n=b.s.n,t=threadIdx.x;
    double u=0.;
    for(int i=t;i<n;i+=DC_WIDTH){
        u+=d.local[i].x;
        for(int j=0;j<i;++j)u+=dc_current(d,i,j);
    }
    for(int k=t;k<d.modes;k+=DC_WIDTH){
        const auto z=d.spectrum[k];
        u+=d.mode[k].weight*(z.x*z.x+z.y*z.y);
    }
    const double q=n*d.q;
    const double full=dc_sum(u,b)-d.host_energy+n*d.self+d.bg*q*(2.*d.host_q+q);
    if(!t){b.s.energy=n?full:0.;++b.s.rebases;}
    __syncthreads();
}

template<bool Ewald>
__device__ void dc_attempt(const DcView& d,DcShared& b,uint64_t step){
    const int t=threadIdx.x,n=b.s.n;
    if(t<12)b.u[t]=dc_uniform(d.seed,step,t);
    __syncthreads();
    if(!t){
        int move=0;
        while(move<4&&b.u[0]>=d.cdf[move])++move;
        b.move=move;++b.s.moves[2*move];
        b.index=move==0?n:min(n-1,int(n*b.u[1]));
        b.logq=0.;b.ref=0.;b.host=0.;
        if(move==0&&n>=d.capacity&&isfinite(d.logz))b.s.error=1;
        if(move&&n)b.oldkey=dc_key(d,d.xyz+size_t(b.index)*d.atoms);
    }
    __syncthreads();
    const int move=b.move,i=b.index;
    const bool add=move!=1,remove=move!=0;
    if(b.s.error||(!remove&&!isfinite(d.logz))||(remove&&!n)||(move==3&&d.atoms==1))return;
    if(move==1)dc_reverse(d,b,b.oldkey);
    if(move==4)dc_change(d,b,b.oldkey,false);
    if(add){
        dc_pose(d,b);
        const double host=Ewald?dc_grid(d,b.candidate,b):dc_host(d,b.frac,b);
        if(!t){
            b.ref=host;
            if(Ewald)b.s.grid_sites+=d.atoms;
            else {b.host=host;++b.s.exact;}
            if(move==0||move==4){
                b.logq=-dc_logq(d,b.s.available,dc_open(d,b.key));
                if(move==4)b.logq+=dc_logq(d,b.s.available,dc_open(d,b.oldkey));
            }
        }
        __syncthreads();
    }
    if(Ewald&&add&&b.ref>14.*d.temperature&&b.u[10]>=1./256.){
        if(!t)++b.s.stages[4*move];
        if(move==4)dc_change(d,b,b.oldkey,true);
        return;
    }
    // Full molecular rows for both directions. For high-energy encounters
    // the cap has to enter the reverse probability too, including deletion.
    double u=0.;
    bool hot_new=add&&b.ref>14.*d.temperature;
    bool hot_old=remove&&d.local[i].y>14.*d.temperature;
    for(int j=t;j<n;j+=DC_WIDTH)if(j!=i){
        if(add){
            const auto other=d.fraction+size_t(j)*d.atoms;
            double v=Ewald?double(dc_guide(d,b.frac,other)):dc_molecule(d,b.frac,other);
            hot_new|=v>14.*d.temperature;
            if(j<DC_CACHE&&i<DC_CACHE){
                if(Ewald)d.pending[j]=float(v);
                else d.trial[j]=v;
            }
            u+=v;
        }
        if(remove){
            double v=Ewald?double(dc_old_guide(d,i,j)):dc_current(d,i,j);
            hot_old|=v>14.*d.temperature;u-=v;
        }
    }
    const double guest=dc_sum(u,b);
    const int cap_new=Ewald?__syncthreads_or(hot_new):0;
    const int cap_old=Ewald?__syncthreads_or(hot_old):0;
    if(!t){
        if(remove&&i<DC_CACHE)b.s.reads+=min(n,DC_CACHE)-1;
        const double delta=guest+b.ref-(remove?d.local[i].y:0.);
        double ratio=b.logq-delta/d.temperature;
        if(move==0)ratio+=d.logz-log(double(n+1))+d.ratio;
        if(move==1)ratio+=log(double(n))-d.logz-d.ratio;
        if(isnan(ratio)||ratio==INFINITY&&add)b.s.error=3;
        const double cap=-5.5451774444795624753; // log(1/256)
        b.pass=!b.s.error&&log(b.u[10])<fmin(cap_new?cap:0.,ratio+(cap_old?cap:0.));
        b.delta=delta;
        if(Ewald){
            ++b.s.stages[4*move];
            if(b.pass){
                ++b.s.stages[4*move+1];b.s.stages[4*move+2]+=int(add)+int(remove);
                ++b.s.reciprocal;
            }
        }
    }
    __syncthreads();
    if(Ewald&&b.pass){
        double pair_delta=0.;
        for(int j=t;j<n;j+=DC_WIDTH)if(j!=i){
            if(add){
                const double v=dc_molecule(d,b.frac,d.fraction+size_t(j)*d.atoms);
                if(j<DC_CACHE&&i<DC_CACHE)d.trial[j]=v;
                pair_delta+=v;
            }
            if(remove)pair_delta-=dc_current(d,i,j);
        }
        const double physical=dc_sum(pair_delta,b);
        const double h=add?dc_host(d,b.frac,b):0.;
        const double k=dc_reciprocal(d,b);
        if(!t){
            if(add)++b.s.exact;
            const double delta=physical+h-(remove?d.local[i].x:0.)+k;
            const double residual=delta-b.delta;
            if(isnan(residual)||residual==-INFINITY)b.s.error=3;
            b.pass=!b.s.error&&log(b.u[11])<fmin(0.,-residual/d.temperature);
            b.host=h;b.delta=delta;
        }
        __syncthreads();
    }
    if(b.pass)dc_commit(d,b);
    else if(move==4)dc_change(d,b,b.oldkey,true);
}

template<bool Ewald>
__device__ __forceinline__ void dc_advance(const DcView& d,uint64_t offset,int iterations){
    __shared__ DcShared b;
    const int t=threadIdx.x;
    if(!t)b.s=*d.state;
    __syncthreads();
    if(!offset&&!d.reuse){
        for(int r=t;r<1024;r+=DC_WIDTH){
            d.mask->depth[r]=0;
            d.mask->open[r]=d.mask->eligible[r];
            const int n=__popc(d.mask->open[r]);
            atomicAdd(&b.s.by_x[r>>5],n);atomicAdd(&b.s.available,n);
            for(int k=0;k<32;++k)d.mask->plane[k][r]=0;
        }
        __syncthreads();
        for(int i=0;i<b.s.n;++i){
            if(!t)b.key=dc_key(d,d.xyz+size_t(i)*d.atoms);
            __syncthreads();
            dc_change(d,b,b.key,true);
        }
    }
    for(int i=0;i<iterations;++i){
        if(b.s.error)break;
        const uint64_t iter=offset+i+1,step=d.first+iter;
        dc_attempt<Ewald>(d,b,step);
        __syncthreads();
        if((step&16383u)==0)dc_rebase(d,b);
        if(!t&&iter>d.burn&&(iter-d.burn)%d.every==0){
            size_t j=(iter-d.burn)/d.every-1;
            d.counts[j]=b.s.n;
            if(d.energies)d.energies[j]=b.s.energy;
        }
        __syncthreads();
    }
    if(!t)*d.state=b.s;
}

template<bool Ewald>
__global__ __launch_bounds__(DC_WIDTH) void dc_chain(DcView d,uint64_t offset,int iterations){
    dc_advance<Ewald>(d,offset,iterations);
}
template<bool Ewald>
__global__ __launch_bounds__(DC_WIDTH) void dc_replicas(const DcView* views,uint64_t offset,int iterations){
    // A single launch covers every replica. Only the descriptor is shared
    // within a block. Its state, proposal, mask and RNG are private to it.
    __shared__ DcView view;
    if(!threadIdx.x)view=views[blockIdx.x];
    __syncthreads();
    dc_advance<Ewald>(view,offset,iterations);
}

struct DenseWorkspace {
    Buffer<DcPoint> xyz,fraction;
    Buffer<DcSite> site;
    Buffer<DcCoeff> coeff;
    Buffer<DenseBoysTerms> radial;
    Buffer<DenseMode> modes;
    Buffer<double2> spectrum,change,local;
    Buffer<double> pairs,trial,energy;
    Buffer<float> guide,pending;
    Buffer<DcState> state;
    Buffer<DcMask> mask;
    Buffer<DenseOffset> offsets;
    Buffer<uint64_t> counts;
    Buffer<DcView> views;
    // A CPU checkpoint can replace the state even at the same step count.
    // Verify the actual host input and the storage capacity before reuse.
    std::vector<double> previous_xyz,previous_spectrum;
    DcState previous{};
    uint64_t next=0;
    int harmonic=0;
};
struct DcTransfer {
    cudaStream_t stream;
    DenseCounters& stats;
    template<class T>void send(T* dst,const void* src,size_t count){
        if(!count)return;
        check(cudaMemcpyAsync(dst,src,product(count,sizeof(T)),cudaMemcpyHostToDevice,stream),"Dense upload");
        stats.uploaded+=count*sizeof(T);
    }
    template<class T>void read(void* dst,const T* src,size_t count){
        if(!count)return;
        check(cudaMemcpyAsync(dst,src,product(count,sizeof(T)),cudaMemcpyDeviceToHost,stream),"Dense download");
        stats.downloaded+=count*sizeof(T);
    }
};
struct DcInput {
    DcSite site[DC_SITES]{};
    std::vector<DcCoeff> coeff;
    std::vector<DenseBoysTerms> table;
    DcState state{};
};
DcView dc_upload(GpuPairs& g,DenseJob& j,DcInput& input,cudaStream_t stream){
    if(!j.atoms||j.atoms>DC_SITES||j.capacity>INT_MAX||j.n>j.capacity||!j.every||
       j.modes>INT_MAX||g.framework_sites>INT_MAX||!j.offset_count||j.offset_count>1024)
        throw std::invalid_argument("invalid CUDA Dense dimensions");
    const bool fresh=!g.dense;
    if(fresh)g.dense=std::make_shared<DenseWorkspace>();
    auto& w=*g.dense;
    DcTransfer io{stream,j.counters};
    const size_t sites=product(j.capacity,j.atoms),samples=j.steps/j.every;
    bool reuse=!fresh&&j.first==w.next&&sites<=w.xyz.capacity&&int(j.n)==w.previous.n&&
        j.energy==w.previous.energy&&w.previous_xyz.size()==3*j.n*j.atoms&&
        w.previous_spectrum.size()==2*j.modes&&
        std::equal(w.previous_xyz.begin(),w.previous_xyz.end(),j.xyz)&&
        std::equal(w.previous_spectrum.begin(),w.previous_spectrum.end(),j.spectrum);
    w.xyz.reserve(sites);w.fraction.reserve(sites);w.local.reserve(j.capacity);
    w.counts.reserve(samples);if(j.energies)w.energy.reserve(samples);
    w.state.reserve(1);w.mask.reserve(1);
    w.spectrum.reserve(j.modes);w.change.reserve(j.modes);
    w.pairs.reserve(DC_CACHE*DC_CACHE);w.trial.reserve(DC_CACHE);
    if(j.modes){w.guide.reserve(DC_CACHE*DC_CACHE);w.pending.reserve(DC_CACHE);}
    auto& sites_in=input.site;
    auto& coeff=input.coeff;
    auto& table=input.table;
    if(fresh){
        DcPoint center{};
        for(size_t a=0;a<j.atoms;++a){
            center.x+=j.body[3*a];center.y+=j.body[3*a+1];center.z+=j.body[3*a+2];
        }
        if(j.modes&&g.geometry.alpha*g.geometry.cutoff<=6.){
            table=dense_boys(g.geometry.alpha,g.geometry.cutoff2);
            w.radial.reserve(table.size());
            io.send(w.radial.data,table.data(),table.size());
        }
        coeff.resize(product(j.atoms,j.atoms+g.framework_sites));
        for(size_t a=0;a<j.atoms;++a){
            sites_in[a]={{j.body[3*a]-center.x/j.atoms,j.body[3*a+1]-center.y/j.atoms,
                          j.body[3*a+2]-center.z/j.atoms},{j.sigma[a],std::sqrt(j.epsilon[a]),j.q[a]}};
            auto mix=[&](double sigma,double sqrt_e,double q){
                double s=.5*(j.sigma[a]+sigma),e=4*std::sqrt(j.epsilon[a])*sqrt_e;
                double c=s*s*g.geometry.inverse_cutoff2,c3=c*c*c;
                return DcCoeff{s*s,e,g.geometry.shifted?e*c3*(c3-1.):0.,
                    g.geometry.shifted==2?6*e*c3*(1.-2*c3):0.,coulomb_constant*(j.q[a]*q)};
            };
            for(size_t z=0;z<j.atoms;++z)
                coeff[a*j.atoms+z]=mix(j.sigma[z],std::sqrt(j.epsilon[z]),j.q[z]);
            for(size_t z=0;z<g.framework_sites;++z){
                coeff[j.atoms*j.atoms+a*g.framework_sites+z]=mix(j.host_sigma[z],j.host_sqrt_e[z],j.host_q[z]);
            }
        }
        for(size_t k=0;k<j.modes;++k)for(int h:j.modes_in[k].h)w.harmonic=std::max(w.harmonic,std::abs(h));
        if(w.harmonic>DC_H||j.atoms>4)w.harmonic=0;
        w.site.reserve(j.atoms);w.coeff.reserve(coeff.size());w.modes.reserve(j.modes);w.offsets.reserve(j.offset_count);
        io.send(w.site.data,sites_in,j.atoms);io.send(w.coeff.data,coeff.data(),coeff.size());
        io.send(w.modes.data,j.modes_in,j.modes);io.send(w.offsets.data,j.offsets,j.offset_count);
        io.send(w.mask.data->eligible,j.eligible,1024);
    }
    auto& state=input.state;
    state.n=int(j.n);state.energy=j.energy;
    if(reuse){
        state.available=w.previous.available;
        std::copy_n(w.previous.by_x,32,state.by_x);
    }else{
        io.send(w.xyz.data,j.xyz,j.atoms*j.n);
        io.send(w.spectrum.data,j.spectrum,j.modes);
    }
    io.send(w.state.data,&state,1);
    DcView d{};d.reuse=reuse;j.counters.reused=reuse;
    d.geo=g.geometry;if(j.modes)d.grid=g.grids.at(j.grid)->view;
    d.atoms=j.atoms;d.hosts=g.framework_sites;d.modes=j.modes;d.offsets=j.offset_count;
    d.capacity=j.capacity;d.harmonic=w.harmonic;d.seed=j.seed;d.first=j.first;d.burn=j.burn;d.every=j.every;
    d.temperature=j.temperature;d.bias=j.bias;d.logz=j.log_zv;d.step=j.translation;d.angle=j.rotation;
    d.ratio=j.probability[0]?std::log(j.probability[1])-std::log(j.probability[0]):0.;
    for(int a=0;a<5;++a)d.cdf[a]=(a?d.cdf[a-1]:0.)+j.probability[a];
    d.internal=j.internal;d.reference=j.reference;d.self=j.self;d.bg=j.background;
    d.host_q=j.host_charge;d.host_energy=j.host_reciprocal;d.q=j.charge;
    d.framework=g.framework.data;d.stencil=w.offsets.data;d.mode=w.modes.data;d.coeff=w.coeff.data;d.radial=w.radial.data;
    d.site=w.site.data;d.state=w.state.data;d.mask=w.mask.data;
    d.xyz=w.xyz.data;d.fraction=w.fraction.data;d.spectrum=w.spectrum.data;d.change=w.change.data;
    d.local=w.local.data;d.pairs=w.pairs.data;d.trial=w.trial.data;
    d.guide=w.guide.data;d.pending=w.pending.data;
    d.counts=w.counts.data;d.energies=j.energies?w.energy.data:nullptr;
    if(j.n&&!reuse){
        dc_prepare<<<unsigned(j.n),DC_WIDTH,0,stream>>>(d,int(j.n));
        check(cudaGetLastError(),"launch Dense preload");++j.counters.launches;
    }
    return d;
}

void dc_run(void* const* contexts,DenseJob* jobs,size_t count){
    auto gpu=[&](size_t r)->GpuPairs&{return *static_cast<GpuPairs*>(contexts[r]);};
    const auto stream=gpu(0).stream;
    auto& first=jobs[0];
    check(cudaSetDevice(gpu(0).device),"select CUDA Dense device");
    std::vector<DcInput> inputs(count);
    std::vector<DcView> views(count);
    int chunk_limit=4096;
    for(size_t r=0;r<count;++r){
        auto& j=jobs[r];
        if(gpu(r).device!=gpu(0).device||j.steps!=first.steps||j.burn!=first.burn||
           bool(j.modes)!=bool(first.modes))
            throw std::invalid_argument("incompatible CUDA Dense replicas");
        if(j.atoms>4)chunk_limit=512;
        views[r]=dc_upload(gpu(r),j,inputs[r],stream);
        j.counters.replicas=count;
    }
    auto& descriptors=gpu(0).dense->views;
    if(count>1){
        descriptors.reserve(count);
        DcTransfer{stream,first.counters}.send(descriptors.data,views.data(),count);
    }
    auto wait=[&](){
        check(cudaStreamSynchronize(stream),"finish Dense stream");
        for(size_t r=0;r<count;++r)++jobs[r].counters.synchronizations;
    };
    // No host decisions or transfers between trajectory tiles.
    uint64_t launches=0;
    auto advance=[&](uint64_t begin,uint64_t end){
        for(uint64_t k=begin;k<end;){
            const int chunk=int(std::min<uint64_t>(end-k,chunk_limit));
            if(count>1){
                if(first.modes)dc_replicas<true><<<unsigned(count),DC_WIDTH,0,stream>>>(descriptors.data,k,chunk);
                else dc_replicas<false><<<unsigned(count),DC_WIDTH,0,stream>>>(descriptors.data,k,chunk);
            }else{
                if(first.modes)dc_chain<true><<<1,DC_WIDTH,0,stream>>>(views[0],k,chunk);
                else dc_chain<false><<<1,DC_WIDTH,0,stream>>>(views[0],k,chunk);
            }
            check(cudaGetLastError(),"launch Dense trajectory");++launches;k+=chunk;
        }
    };
    if(first.burn){
        const auto t=std::chrono::steady_clock::now();
        advance(0,first.burn);wait();
        first.timing[1]=std::chrono::duration<double>(std::chrono::steady_clock::now()-t).count();
    }
    advance(first.burn,first.burn+first.steps);
    for(size_t r=0;r<count;++r)
        DcTransfer{stream,jobs[r].counters}.read(&inputs[r].state,views[r].state,1);
    wait();
    for(size_t r=0;r<count;++r){
        const auto& state=inputs[r].state;
        if(state.error==1)throw std::runtime_error("FastGCMC max_particles reached. Increase capacity");
        if(state.error==2)throw std::runtime_error("invalid device cavity coverage");
        if(state.error||!std::isfinite(state.energy))throw std::runtime_error("invalid CUDA Dense energy");
        if(state.n<0||state.n>views[r].capacity)throw std::runtime_error("invalid CUDA Dense occupancy");
    }
    for(size_t r=0;r<count;++r){
        auto& j=jobs[r];auto& state=inputs[r].state;
        const auto& d=views[r];
        DcTransfer io{stream,j.counters};
        j.n=state.n;j.energy=state.energy;j.available=state.available;
        io.read(j.xyz,d.xyz,j.n*j.atoms);io.read(j.spectrum,d.spectrum,j.modes);
        io.read(j.counts,d.counts,j.steps/j.every);
        if(j.energies)io.read(j.energies,d.energies,j.steps/j.every);
        std::copy_n(state.moves,10,j.moves);std::copy_n(state.stages,20,j.stages);
        j.counters.launches+=launches;
        j.counters.attempts=j.steps+j.burn;j.counters.accepted=state.accepts;
        j.counters.exact=state.exact;j.counters.reciprocal=state.reciprocal;
        j.counters.cached_reads=state.reads;j.counters.grid_sites=state.grid_sites;j.counters.rebases=state.rebases;
    }
    wait();
    for(size_t r=0;r<count;++r){
        auto& w=*gpu(r).dense;
        auto& j=jobs[r];
        w.previous=inputs[r].state;w.next=j.first+j.burn+j.steps;
        w.previous_xyz.assign(j.xyz,j.xyz+3*j.n*j.atoms);
        if(j.modes)w.previous_spectrum.assign(j.spectrum,j.spectrum+2*j.modes);
    }
}
} // namespace
extern "C" int poremc_pair_cuda_dense_v2(void* const* contexts,DenseJob* jobs,size_t count){
    if(!count){pair_error="empty Dense batch";return -1;}
    try{dc_run(contexts,jobs,count);return 0;}
    catch(const std::exception& e){
        cudaStreamSynchronize(static_cast<GpuPairs*>(contexts[0])->stream);
        for(size_t r=0;r<count;++r)static_cast<GpuPairs*>(contexts[r])->dense.reset();
        pair_error=e.what();return -1;
    }
}
extern "C" int poremc_dense_device_v1(int device,char* out,size_t length){
    cudaDeviceProp p{};int driver=0,runtime=0;
    if(cudaGetDeviceProperties(&p,device)!=cudaSuccess||cudaDriverGetVersion(&driver)!=cudaSuccess||
       cudaRuntimeGetVersion(&runtime)!=cudaSuccess)return -1;
    const int n=std::snprintf(out,length,"%s sm_%d%d pci=%d:%d:%d driver=%d runtime=%d",
        p.name,p.major,p.minor,p.pciDomainID,p.pciBusID,p.pciDeviceID,driver,runtime);
    return n>=0&&size_t(n)<length?0:-1;
}
