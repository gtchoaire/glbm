#ifndef LBM_STATE_CUH
#define LBM_STATE_CUH

#include "globalStructs.cuh"

// With shared_host, the state uses that host buffer instead of its own; only
// the owner frees it (see releaseSharedHostMoments).
void allocateLBMState(LBMState &state, dfloat *shared_host = nullptr);
void releaseSharedHostMoments(LBMState &state);
void freeLBMState(LBMState &state);
void copyMacroscopicFieldsToHost(LBMState &state);
void initializeEquilibrium(LBMState &state, dim3 grid, dim3 block);

#endif
