#include "../native/host_grid_mask.h"
#include <iostream>
#include <random>

int main(){
  std::mt19937 rng(4684);
  unsigned long count=0;
  for(auto shape : {std::array<int,3>{4,4,4},{5,7,9},{17,14,8},{7,9,15}}){
    const int nx=shape[0], ny=shape[1], nz=shape[2];
    std::vector<double> nodes(nx*ny*nz);
    const double cap=6.0;
    for(int scenario=0;scenario<6;++scenario) {
      for(auto& u:nodes) u=(scenario==0?cap:scenario==1?-cap:scenario==2?0.0:(int(rng()%7)-3)*.5);
      if(scenario==2) nodes[0]=std::nextafter(cap,INFINITY);
      if(scenario==3){nodes[nz-1]=NAN; nodes[nz+2]=-INFINITY;}
      if(scenario==4) nodes[ny*nz-1]=4.5;
      if(scenario==5) nodes.back()=-5.0;
      for(int threads : {1,4}){
        std::vector<std::uint8_t> out;
        poremc::grid_detail::periodic_stencil_mask(shape,cap,threads,[&](std::size_t k){return nodes[k];},out);
        for(int x=0;x<nx;++x)for(int y=0;y<ny;++y)for(int z=0;z<nz;++z){
          double lo=INFINITY,hi=-INFINITY; bool flag=false;
          for(int a=-1;a<=2;++a)for(int b=-1;b<=2;++b)for(int c=-1;c<=2;++c){
            double u=nodes[(((x+a+nx)%nx*ny+(y+b+ny)%ny)*nz+(z+c+nz)%nz)];
            flag|=!std::isfinite(u)||std::abs(u)>cap; lo=std::min(lo,u);hi=std::max(hi,u);
          }
          flag|=hi-lo>cap; ++count;
          if(flag!=bool(out[(x*ny+y)*nz+z])) return 1;
        }
      }
    }
  }
  std::cout<<count<<" periodic cell masks agree with the 64-node scalar oracle\n";
}
