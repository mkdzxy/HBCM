#include "mex.h"
#ifdef __APPLE__
#include <Accelerate/Accelerate.h>
#endif
#include <cmath>
#include <algorithm>
#include <vector>
// Deterministic double-precision Matérn-3/2 cross kernel, no RNG or fast-math.
void mexFunction(int nlhs,mxArray* plhs[],int nrhs,const mxArray* prhs[]) {
 if(nrhs!=3||nlhs!=1) mexErrMsgIdAndTxt("Cost:Args","Three inputs and one output required.");
 for(int j=0;j<3;++j) if(!mxIsDouble(prhs[j])||mxIsComplex(prhs[j])||mxIsSparse(prhs[j])) mexErrMsgIdAndTxt("Cost:Type","Real dense double inputs required.");
 const double ell=mxGetScalar(prhs[2]);
 if(mxGetNumberOfElements(prhs[2])!=1||!std::isfinite(ell)||ell<=0) mexErrMsgIdAndTxt("Cost:Ell","Positive finite scalar lengthscale required.");
 const auto n=mxGetNumberOfElements(prhs[0]), m=mxGetNumberOfElements(prhs[1]);
 const double *x=mxGetPr(prhs[0]),*k=mxGetPr(prhs[1]);
 for(size_t i=0;i<n;++i) if(!std::isfinite(x[i])) mexErrMsgIdAndTxt("Cost:X","Finite inputs required.");
 for(size_t j=0;j<m;++j) if(!std::isfinite(k[j])) mexErrMsgIdAndTxt("Cost:K","Finite knots required.");
 plhs[0]=mxCreateDoubleMatrix(n,m,mxREAL);double* out=mxGetPr(plhs[0]);
 const size_t chunk=4096;std::vector<double> r(chunk),v(chunk);
 for(size_t j=0;j<m;++j) for(size_t start=0;start<n;start+=chunk) {
  const int count=static_cast<int>(std::min(chunk,n-start));
  for(int i=0;i<count;++i) r[i]=-((std::sqrt(3.0)*std::abs(x[start+i]-k[j]))/ell);
#ifdef __APPLE__
  vvexp(v.data(),r.data(),&count);
#else
  for(int i=0;i<count;++i) v[i]=std::exp(r[i]);
#endif
  for(int i=0;i<count;++i) out[j*n+start+i]=(1-r[i])*v[i];
 }
}
