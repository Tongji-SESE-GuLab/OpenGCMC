// Test-only translation unit. Build in place of fast_mc.cpp in an isolated library.
// Including the actual implementation exercises the same bin lookup as forward growth and retrace.
#include "../native/fast_mc.cpp"

extern "C" int poremc_test_pose_logq(void* handle,size_t species,size_t batches,
                                     const double* full_poses,double* out){
 if(!handle||(!full_poses&&batches)||(!out&&batches))return -1;
 auto& sim=*static_cast<Fast*>(handle);
 if(species>=sim.molecules.size()||sim.molecules[species].pose_cdf.empty())return -1;
 const auto* original=sim.mol;
 try{
  sim.mol=&sim.molecules[species];
  const auto width=3*sim.mol->A;
  for(size_t j=0;j<batches;++j)out[j]=sim.pose_logq(full_poses+j*width);
  sim.mol=original;
  return 0;
 }catch(...){sim.mol=original;return -1;}
}
