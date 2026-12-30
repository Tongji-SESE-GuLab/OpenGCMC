#include "ewald_state.h"
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <iostream>
#include <limits>
int main(){
 poremc::ReciprocalConfig cfg;cfg.cell={51.664,0,0,0,51.664,0,0,0,51.664};cfg.kmax={14,14,14};
 double x[12]={3,5,8,4,5,8,18,19,17,14,15,11},q[4]={.4,-.1,-.5,.2};
 poremc::EwaldState st(cfg,4,x,q);
 double trial[90], charge[3]={-.3256,.6512,-.3256};
 for(int b=0;b<10;b++)for(int i=0;i<3;i++){trial[9*b+3*i]=25+1.149*(i-1);trial[9*b+3*i+1]=12;trial[9*b+3*i+2]=28;}
 auto old=st.contribution(3,trial,charge);st.commit(&old);
 unsigned tiny=0,skips=0,checks=0;
 for(int rounding:{FE_TONEAREST,FE_DOWNWARD}){
  if(std::fesetround(rounding)!=0)return 1;
  for(bool excluded:{false,true})for(double common:{0.,1e8}){
   const double T=300.,gap[10]={1e7,744,0,1,100,700,709,745,746,1e7};
   double local[10],a[10],b[10],x0[10],x1[10];
   for(int i=0;i<10;i++)local[i]=gap[i]*T+common;
   auto ex=excluded?&old:nullptr;
   st.batch_insertion(10,3,trial,charge,ex,nullptr,a);
   st.batch_cbmc_insertion(10,3,trial,charge,ex,nullptr,b,local,T);
   for(int i=0;i<10;i++){x0[i]=-(a[i]+local[i])/T;x1[i]=-(b[i]+local[i])/T;}
   const double m0=*std::max_element(x0,x0+10),m1=*std::max_element(x1,x1+10);
   if(m0!=m1||a[0]!=b[0])return 2;
   for(int i=0;i<10;i++){
    const double v=std::exp(x0[i]-m0),w=std::exp(x1[i]-m1);
    if(v!=w)return 3;
    if(rounding!=FE_TONEAREST&&a[i]!=b[i])return 4;
    tiny+=v>0.&&v<std::numeric_limits<double>::min();
    skips+=std::isinf(b[i]);checks++;
   }
  }
 }
 std::fesetround(FE_TONEAREST);
 if(!tiny||!skips)return 5;
 std::cout<<"relative_weights "<<checks<<" positive_subnormals "<<tiny<<" actually_skipped "<<skips<<"\n";
}
