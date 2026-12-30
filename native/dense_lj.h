// Eight independent FP64 accumulators with identical reduction order in Rust.
// Host lanes hold Cartesian periodic images, guest lanes fractional positions.
// Parameters are mixed once. Zero e4 marks an inactive or padded lane.
struct DenseBlock {
 double x[8]{},y[8]{},z[8]{},s2[8]{},e4[8]{},shift[8]{};
};
static_assert(sizeof(DenseBlock)==48*sizeof(double),"dense block layout");
#ifdef POREMC_DENSE_RUST
extern "C" double poremc_dense_rust(const DenseBlock*,size_t,double,double,double,
                                    const double*,double,size_t,int);
#endif

struct DenseLJ {
 using Matrix=std::array<double,9>;
 static constexpr size_t bins=6;
 using Blocks=std::vector<DenseBlock>;
 Matrix h,inv;
 double rc2,sigma,sqrt_epsilon;
 bool shifted,rust;
 std::array<Blocks,bins*bins*bins> tiles;
 Blocks guests;
 size_t size=0;
 V fractional(V xyz)const{
  V f=row(xyz,inv);
  return {f.x-std::floor(f.x),f.y-std::floor(f.y),f.z-std::floor(f.z)};
 }
 static size_t tile(V f){
  auto bin=[](double x){return std::min(bins-1,size_t(x*bins));};
  return (bin(f.x)*bins+bin(f.y))*bins+bin(f.z);
 }
 void pack(DenseBlock& b,size_t i,V p,double s,double se)const{
  b.x[i]=p.x;b.y[i]=p.y;b.z[i]=p.z;
  const double mix=.5*(s+sigma);
  b.s2[i]=mix*mix;
  b.e4[i]=mix>0?4*sqrt_epsilon*se:0.;
  const double c=b.s2[i]*(1./rc2),c3=c*c*c;
  b.shift[i]=shifted?b.e4[i]*c3*(c3-1.):0.;
 }
 DenseLJ(const Matrix& cell,const Matrix& inverse,const poremc::HostGridSites& sites,
         double s,double eps,bool shift,bool use_rust)
   :h(cell),inv(inverse),rc2(sites.cutoff*sites.cutoff),sigma(s),
    sqrt_epsilon(std::sqrt(eps)),shifted(shift),rust(use_rust){
#ifndef POREMC_DENSE_RUST
  if(rust)throw std::invalid_argument("build native/build.py --rust for the Rust dense kernel");
#endif
  // If a point can be inside the sphere, each fractional displacement is
  // bounded by rc times the norm of the corresponding inverse-cell column.
  // Enumerate all possible images, then prune by the tile's enclosing sphere.
  double margin[3];
  for(int d=0;d<3;++d)
   margin[d]=sites.cutoff*norm({inv[d],inv[3+d],inv[6+d]})+.5/bins+1e-12;
  double radius=0.;
  for(int i:{-1,1})for(int j:{-1,1})for(int k:{-1,1})
   radius=std::max(radius,norm(row({.5*i/bins,.5*j/bins,.5*k/bins},h)));
  const double bound=(sites.cutoff+radius)*(1.+1e-12);
  size_t blocks=0;
  for(size_t t=0;t<tiles.size();++t){
   auto& list=tiles[t];size_t n=0;
   const V center{(t/(bins*bins)+.5)/bins,(t/bins%bins+.5)/bins,(t%bins+.5)/bins};
   for(size_t a=0;a<sites.count;++a){
    if(sites.sqrt_epsilon[a]==0.||sqrt_epsilon==0.)continue;
    const V site{sites.x[a],sites.y[a],sites.z[a]};
    const V f=sub(center,site);
    for(int i=int(std::ceil(f.x-margin[0]));i<=f.x+margin[0];++i)
     for(int j=int(std::ceil(f.y-margin[1]));j<=f.y+margin[1];++j)
      for(int k=int(std::ceil(f.z-margin[2]));k<=f.z+margin[2];++k){
       const V image{site.x+i,site.y+j,site.z+k};
       if(norm(row(sub(center,image),h))>bound)continue;
       if(n%8==0){
        if(++blocks>128*1024*1024/sizeof(DenseBlock))
         throw std::invalid_argument("dense host plan exceeds 128 MiB, use dense_kernel='reference'");
        list.emplace_back();
       }
       pack(list.back(),n%8,row(image,h),sites.sigma[a],sites.sqrt_epsilon[a]);
       ++n;
      }
   }
  }
 }
 void reserve(){
  if(size==guests.size()*8)guests.emplace_back();
 }
 void set(size_t i,V p){
  pack(guests[i/8],i%8,fractional(p),sigma,sqrt_epsilon);
 }
 void insert(V p){set(size++,p);}
 void erase(size_t i,V tail){
  --size;
  if(i!=size)set(i,tail);
  guests[size/8].e4[size%8]=0.;
  if(size%8==0)guests.pop_back();
 }
 template<bool periodic> double evaluate(const Blocks& list,V p,size_t skip)const{
  if(list.empty())return 0.;
#ifdef POREMC_DENSE_RUST
  if(rust)return poremc_dense_rust(list.data(),list.size(),p.x,p.y,p.z,h.data(),rc2,skip,periodic);
#endif
#if defined(__clang__) || defined(__GNUC__)
  // Vector extensions keep the same ordered reduction without -ffast-math.
  // memcpy loads allow unaligned blocks and preserve strict aliasing.
  using Pair=double __attribute__((vector_size(16)));
  using Indices=uint64_t __attribute__((vector_size(16)));
  auto load=[](const double* x){Pair a;std::memcpy(&a,x,sizeof(a));return a;};
  auto wrap=[](Pair x){return x-Pair{std::nearbyint(x[0]),std::nearbyint(x[1])};};
  Pair lanes[4]{};
  size_t index=0;
  for(const auto& b:list){
   for(size_t i=0;i<8;i+=2){
    Pair x=p.x-load(b.x+i),y=p.y-load(b.y+i),z=p.z-load(b.z+i);
    if constexpr(periodic){
     const Pair a=wrap(x),b1=wrap(y),c=wrap(z);
     x=a*h[0]+b1*h[3]+c*h[6];
     y=a*h[1]+b1*h[4]+c*h[7];
     z=a*h[2]+b1*h[5]+c*h[8];
    }
    const Pair r2=x*x+y*y+z*z,e4=load(b.e4+i);
    auto active=(r2<rc2)&(e4>0.);
    if constexpr(periodic)active&=(Indices{index+i,index+i+1}!=uint64_t(skip));
    const Pair t=load(b.s2+i)/(active?r2:Pair{1.,1.}),t3=t*t*t;
    const Pair lj=e4*t3*(t3-1.)-load(b.shift+i);
    lanes[i/2]+=active?lj:Pair{};
   }
   index+=8;
  }
  auto pair_sum=[](Pair a){return a[0]+a[1];};
  return (pair_sum(lanes[0])+pair_sum(lanes[1]))+(pair_sum(lanes[2])+pair_sum(lanes[3]));
#else
  double sum[8]{};
  size_t index=0;
  for(const auto& b:list){
   for(size_t i=0;i<8;++i){
    V d{p.x-b.x[i],p.y-b.y[i],p.z-b.z[i]};
    if constexpr(periodic){
     d.x-=std::nearbyint(d.x);d.y-=std::nearbyint(d.y);d.z-=std::nearbyint(d.z);
     d=row(d,h);
    }
    const double r2=dot(d,d);
    const bool active=(r2<rc2)&(b.e4[i]>0.)&(!periodic||index+i!=skip);
    const double t=b.s2[i]/(active?r2:1.),t3=t*t*t;
    sum[i]+=active?b.e4[i]*t3*(t3-1.)-b.shift[i]:0.;
   }
   index+=8;
  }
  return ((sum[0]+sum[1])+(sum[2]+sum[3]))+((sum[4]+sum[5])+(sum[6]+sum[7]));
#endif
 }
 double host(V xyz)const{
  auto f=fractional(xyz);
  return evaluate<false>(tiles[tile(f)],row(f,h),SIZE_MAX);
 }
 double guest(V xyz,size_t skip)const{return evaluate<true>(guests,fractional(xyz),skip);}
};
