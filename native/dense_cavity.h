// Included in fast_mc.cpp after V, row and norm. All probabilities refer to
// continuous volume. The spatial discretisation is used only for proposals.
struct DenseCavity {
 static constexpr int side=32, rows=side*side, volume=rows*side;
 using Word=uint32_t;
 using Matrix=std::array<double,9>;
 struct Stencil {int row; Word bits;};
 struct Row {
  Word eligible=0,open=0;
  // Bit k of plane j is bit j of the number of guests covering voxel k.
  // Only planes that have ever been needed are visited.
  Word plane[32]{};
  int depth=0;
  Word once() const {
   Word result=plane[0];
   for(int j=1;j<depth;++j)result &= ~plane[j];
   return result;
  }
  int update(Word mask,bool add) {
   mask &= eligible;
   if(!mask)return 0;
   const Word changed=mask & (add?open:once());
   open^=changed;
   for(int j=0;mask;++j){
    if(j==32)throw std::logic_error("invalid cavity coverage");
    const Word old=plane[j];
    plane[j]^=mask;
    mask &= add?old:~old;
    depth=std::max(depth,j+1);
   }
   return (add?-1:1)*__builtin_popcount(changed);
  }
 };
 Matrix h,inv;
 double bias;
 std::array<Row,rows> state{};
 std::array<int,side> by_x{};
 int available=0,initial=0;
 std::array<std::vector<Stencil>,rows> stencil;
 std::vector<Stencil> periodic;
 static int id(int i,int j,int k){return (i*side+j)*side+k;}
 static V center(int id){
  return {((id>>10)+.5)/side,(((id>>5)&31)+.5)/side,((id&31)+.5)/side};
 }
 static int bin(double f){return std::min(31,int((f-std::floor(f))*side));}
 int key(V xyz)const{
  const V f=row(xyz,inv);
  return id(bin(f.x),bin(f.y),bin(f.z));
 }
 static Word rotate(Word bits,int k){return (bits<<k)|(bits>>((32-k)&31));}
 template<class Energy>
 DenseCavity(const Matrix& cell,const Matrix& inverse,double sigma,double T,double b,Energy energy)
     :h(cell),inv(inverse),bias(b){
  if(!(bias>=0.&&bias<1.&&sigma>0.))throw std::invalid_argument("invalid dense cavity parameters");
  for(int a=0;a<volume;++a){
   if(energy(row(center(a),h))<=.5*T){
    state[a>>5].eligible|=Word(1)<<(a&31);
    ++by_x[a>>10];++available;
   }
  }
  initial=available;
  for(auto& s:state)s.open=s.eligible;
  // Periodic offsets are unique even when the radius spans the whole box.
  auto delta=[](int i){return (i>16?i-32:i)/32.;};
  for(int dx=0;dx<side;++dx)for(int dy=0;dy<side;++dy){
   Word mask=0;
   for(int dz=0;dz<side;++dz)
    if(norm(row({delta(dx),delta(dy),delta(dz)},h))<.88*sigma)mask|=Word(1)<<dz;
   if(!mask)continue;
   periodic.push_back({dx*side+dy,mask});
   for(int i=0;i<side;++i)for(int j=0;j<side;++j){
    int target=((i+dx)&31)*side+((j+dy)&31);
    if(state[target].eligible)stencil[i*side+j].push_back({target,mask});
   }
  }
 }
 void change(int a,bool add){
  for(const auto& s:stencil[a>>5]){
   const int d=state[s.row].update(rotate(s.bits,a&31),add);
   by_x[s.row>>5]+=d;available+=d;
  }
 }
 // Canonical x,y,z order is a function only of the configuration. A restart
 // rebuilds the same rank map even after swaps, deletions and translations.
 int select(int rank)const{
  int i=0;
  while(i<side&&rank>=by_x[i])rank-=by_x[i++];
  for(int j=i*side;j<(i+1)*side&&j<rows;++j){
   Word mask=state[j].open;
   const int count=__builtin_popcount(mask);
   if(rank>=count){rank-=count;continue;}
   while(rank--)mask&=mask-1;
   return j*side+__builtin_ctz(mask);
  }
  throw std::logic_error("invalid cavity rank");
 }
 template<class Random> V draw(Random random)const{
  if(!available||random()>=bias)return row({random(),random(),random()},h);
  const int v=select(std::min(available-1,int(random()*available)));
  return row({((v>>10)+random())/side,(((v>>5)&31)+random())/side,((v&31)+random())/side},h);
 }
 double logq(int a,bool removing)const{
  if(bias==0.)return 0.;
  int m=available;
  const auto& r=state[a>>5];
  if(removing){
   // Exactly those covered once are freed in the reverse insertion state.
   for(const auto& s:stencil[a>>5])
    m+=__builtin_popcount(rotate(s.bits,a&31)&state[s.row].once());
  }
  if(!m)return 0.;
  const bool open=(removing?r.once():r.open)&(Word(1)<<(a&31));
  return std::log((1.-bias)+(open?bias*volume/m:0.));
 }
};
