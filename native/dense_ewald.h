// Rigid, single-component direct Ewald real-space kernel. Included inside fast_mc.cpp.
// Only the accepted pair matrix is persistent. Its rows are recomputed from
// coordinates in deterministic order on restore; trial rows never change it.
struct DenseEwaldReal {
 struct Mixed {double s2,e4,shift,qq;};
 struct Fixed {V pos;Mixed params;};
 using Terms=DenseBoysTerms;
 using Pose=std::array<V,4>;
 static constexpr size_t limit=1024;
 size_t atoms;
 std::array<double,9> cell,inverse;
 bool diagonal;
 double rc2,alpha2;
 std::vector<Terms> boys;
 std::array<std::vector<Fixed>,4> host;
 Mixed guest[4][4]{};
 std::vector<Pose> accepted;
 std::vector<std::vector<double>> interactions;
 std::vector<double> trial;
 std::vector<size_t> later;
 size_t central=0;
 // A positive screening factor. See Fast::step_reference_cbmc for the
 // reverse correction. No configuration is excluded by this shortcut.
 static constexpr double survival=1./256.;
 double threshold;
 Pose pending{};
 bool has_pending=false;
 size_t pending_skip=0;

 DenseEwaldReal(const std::array<double,9>& h,const std::array<double,9>& inv,const poremc::HostGridSites& framework,
                const MoleculePlan& m,double alpha,bool shifted,double temperature)
   :atoms(m.A),cell(h),inverse(inv),
    diagonal(h[1]==0&&h[2]==0&&h[3]==0&&h[5]==0&&h[6]==0&&h[7]==0),
    rc2(framework.cutoff*framework.cutoff),alpha2(alpha*alpha),threshold(14*temperature){
  const V center=centroid(m.body.data(),atoms);
  for(size_t i=1;i<atoms;++i)
   if(norm(sub(get(m.body,i),center))<norm(sub(get(m.body,central),center)))central=i;
  boys=dense_boys(alpha,rc2);
  for(size_t i=0;i<atoms;++i){
   const auto mix=[&](double sigma,double sqrt_e,double q){
    const double s=.5*(sigma+m.sigma[i]),e=4*std::sqrt(m.epsilon[i])*sqrt_e;
    const double c=s*s/rc2,c3=c*c*c;
    return Mixed{s*s,e,shifted?e*c3*(c3-1.):0.,CK*(m.charge[i]*q)};
   };
   for(size_t j=0;j<atoms;++j)
    guest[i][j]=mix(m.sigma[j],std::sqrt(m.epsilon[j]),m.charge[j]);
   host[i].reserve(framework.count);
   for(size_t j=0;j<framework.count;++j){
    const V pos{framework.x[j],framework.y[j],framework.z[j]};
    host[i].push_back({pos,mix(framework.sigma[j],framework.sqrt_epsilon[j],framework.charge[j])});
   }
  }
 }
 V frac(const double* p)const{
  const V f=row({p[0],p[1],p[2]},inverse);
  return {f.x-std::floor(f.x),f.y-std::floor(f.y),f.z-std::floor(f.z)};
 }
 Pose pose(const double* p)const{
  Pose x{};
  for(size_t j=0;j<atoms;++j)x[j]=frac(p+3*j);
  return x;
 }
 double radial(double d2)const{
  const double x=alpha2*d2;
  const size_t index=size_t(64*x);
  const double t=x-(index+.5)/64;
  const auto& c=boys[index];
  return 1./std::sqrt(d2)-(((((c[5]*t+c[4])*t+c[3])*t+c[2])*t+c[1])*t+c[0]);
 }
 double pair(V a,V b,const Mixed& p)const{
  const V f=sub(a,b);
  const V df{f.x-std::nearbyint(f.x),f.y-std::nearbyint(f.y),f.z-std::nearbyint(f.z)};
  const V d=diagonal?V{df.x*cell[0],df.y*cell[4],df.z*cell[8]}:row(df,cell);
  const double r=dot(d,d);
  if(r>=rc2)return 0.;
  if(r==0.){
   if(p.s2>0.&&p.e4>0.)return std::numeric_limits<double>::infinity();
   return p.qq?std::copysign(std::numeric_limits<double>::infinity(),p.qq):0.;
  }
  const double t=p.s2/r,t3=t*t*t;
  const double lj=p.e4==0.?0.:p.e4*t3*(t3-1.)-p.shift;
  return p.qq?lj+p.qq*radial(r):lj;
 }
 double framework_energy(const double* xyz)const{
  double sum=0.;
  for(size_t i=0;i<atoms;++i){
   const auto a=frac(xyz+3*i);
   for(const auto& site:host[i])sum+=pair(a,site.pos,site.params);
  }
  return sum;
 }
 // Sum symmetric site pairs together so swapping molecular arguments has
 // exactly the same rounding, even when a swap-erase changes owner order.
 template<size_t A> double molecular(const Pose& a,const Pose& b)const{
  double sum=0.;
  for(size_t i=0;i<A;++i){
   sum+=pair(a[i],b[i],guest[i][i]);
   for(size_t j=0;j<i;++j)
    sum+=pair(a[i],b[j],guest[i][j])+pair(a[j],b[i],guest[i][j]);
  }
  return sum;
 }
 double current(size_t i,double host_ref,double& log_cap)const{
  double sum=0.,largest=host_ref;
  if(accepted.size()>limit){
   for(size_t j=0;j<accepted.size();++j)if(i!=j){
    const double u=between(accepted[i],accepted[j]);
    sum+=u;largest=std::max(largest,u);
   }
  }else{
   for(double u:interactions[i]){sum+=u;largest=std::max(largest,u);}
  }
  log_cap=largest>threshold?std::log(survival):0.;
  return host_ref+sum;
 }
 double between(const Pose& a,const Pose& b)const{
  return atoms==3?molecular<3>(a,b):atoms==4?molecular<4>(a,b):molecular<2>(a,b);
 }
 double evaluate(const double* xyz,size_t skip,double host_ref=0.,double draw=0.){
  has_pending=false;
  const bool screen=draw>=survival;
  if(screen&&host_ref>threshold)return std::numeric_limits<double>::infinity();
  trial.resize(accepted.size());
  pending=pose(xyz);
  pending_skip=std::min(skip,accepted.size());
  later.clear();
  if(later.capacity()<accepted.size())later.reserve(accepted.size()*2);
  // Visit close centres first. This is an ordering heuristic only. Every
  // remaining pair is visited before returning a finite energy.
  for(size_t i=0;i<accepted.size();++i){
   const auto& b=accepted[i];
   if(i==skip){trial[i]=0.;continue;}
   const V d=sub(pending[central],b[central]);
   const V f{d.x-std::nearbyint(d.x),d.y-std::nearbyint(d.y),d.z-std::nearbyint(d.z)};
   const V r=row(f,cell);
   if(dot(r,r)>36.){later.push_back(i);continue;}
   trial[i]=between(pending,b);
   if(screen&&trial[i]>threshold)return std::numeric_limits<double>::infinity();
  }
  for(size_t i:later){
   trial[i]=between(pending,accepted[i]);
   if(screen&&trial[i]>threshold)return std::numeric_limits<double>::infinity();
  }
  has_pending=true;
  return host_ref+std::accumulate(trial.begin(),trial.end(),0.);
 }
 void commit(size_t index,const double* xyz){
  const auto final=pose(xyz);
  if(accepted.size()>limit||(index==limit&&accepted.size()==limit)){
   if(index==accepted.size())accepted.push_back(final);
   else accepted[index]=final;
   has_pending=false;
   return;
  }
  // Periodic wrapping may have changed the last bits of the trial coordinates.
  if(!has_pending||pending_skip!=index||std::memcmp(final.data(),pending.data(),atoms*sizeof(V)))evaluate(xyz,index);
  if(index==accepted.size()){
   for(auto& v:interactions)v.push_back(0.);
   accepted.push_back(final);
   interactions.emplace_back(accepted.size(),0.);
   trial.push_back(0.);
  }else accepted[index]=final;
  for(size_t j=0;j<accepted.size();++j)
   interactions[index][j]=interactions[j][index]=trial[j];
  has_pending=false;
 }
 void erase(size_t i){
  accepted[i]=accepted.back();accepted.pop_back();
  has_pending=false;
  if(accepted.size()>=limit){
   if(accepted.size()==limit){
    for(size_t a=0;a<limit;++a)for(size_t b=0;b<a;++b)
     interactions[a][b]=interactions[b][a]=between(accepted[a],accepted[b]);
   }
   return;
  }
  interactions[i].swap(interactions.back());interactions.pop_back();
  for(auto& v:interactions){v[i]=v.back();v.pop_back();}
 }
};
