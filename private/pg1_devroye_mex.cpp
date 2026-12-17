// PG(1,c), adapted from BayesLogit PolyaGamma.cpp.
// (C) Nicholas Polson, James Scott, Jesse Windle, 2012-2019.
// Modifications 2026: MATLAB interface, std RNG, log mixture mass,
// normalized alternating terms, cancellation-free inverse Gaussian root.
// GPL-3.0-or-later; see third_party/COPYING and provenance.json.
#include "mex.h"
#include <cmath>
#include <random>
#include <stdexcept>
#include <algorithm>
#include <cstdint>
namespace {
constexpr double pi=3.141592653589793238462643383279502884, t=.64;
double logPhi(double x) {
    if (x>-10) return std::log(.5*std::erfc(-x/std::sqrt(2.)));
    // Mills expansion in the tail, stopped before terms grow.
    long double xx=x, term=1, sum=1, previous=1;
    for(int k=1;k<200;++k){
        term*=-(2*k-1)/(xx*xx);
        if(std::abs(term)>previous) break;
        sum+=term; previous=std::abs(term);
        if(previous<1e-20L*std::abs(sum)) break;
    }
    return double(-.5L*xx*xx-std::log(-xx)-.5L*std::log(2*pi)+std::log(sum));
}
double logadd(double a,double b){double m=std::max(a,b);return m+std::log1p(std::exp(-std::abs(a-b)));}
struct Sampler {
    std::mt19937_64 gen; std::normal_distribution<double> norm{0.,1.};
    explicit Sampler(uint32_t a,uint32_t b){std::seed_seq seed{a,b};gen.seed(seed);}
    double unif(){ double u; do{u=std::generate_canonical<double,53>(gen);}while(u<=0||u>=1);return u; }
    double expon(){return -std::log(unif());}
    double inverse_gauss(double z){
        if(z<1/t){
            for(int i=0;i<10000000;++i){
                double e1,e2; do{e1=expon();e2=expon();}while(e1*e1>2*e2/t);
                double x=t/std::pow(1+t*e1,2);
                if(std::log(unif())<=-.5*z*z*x) return x;
            }
        } else {
            double mu=1/z;
            for(int i=0;i<10000000;++i){
                double n=norm(gen), a=mu*n*n;
                double x=mu/(1+.5*a+std::sqrt(a+.25*a*a));
                if(unif()>mu/(mu+x)) x=mu*mu/x;
                if(x<=t&&x>0) return x;
            }
        }
        throw std::runtime_error("IG proposal exhausted safety limit (no substitute draw returned)");
    }
    double draw(double c){
        double z=std::abs(c)*.5, fz=pi*pi/8+.5*z*z;
        if(!std::isfinite(fz)) throw std::runtime_error("PG tilt exceeds floating-point range");
        double b=(t*z-1)/std::sqrt(t), a=-(t*z+1)/std::sqrt(t);
        double x0=std::log(fz)+fz*t;
        double lq=std::log(4/pi)+logadd(x0-z+logPhi(b),x0+z+logPhi(a));
        double mass=lq>0?std::exp(-lq)/(1+std::exp(-lq)):1/(1+std::exp(lq));
        if(!std::isfinite(mass)) throw std::runtime_error("Nonfinite PG proposal mass");
        for(int attempt=0;attempt<10000000;++attempt){
            double x=unif()<mass?t+expon()/fz:inverse_gauss(z);
            double sum=1., y=unif();
            for(int n=1;n<10000;++n){
                double d=double(n)*(n+1.);
                double ratio=std::exp(std::log(2*n+1.)-(x>t?.5*pi*pi*d*x:2*d/x));
                if(n%2){ sum-=ratio; if(y<=sum) return .25*x; }
                else{sum+=ratio;if(y>sum) break;}
                if(n==9999) throw std::runtime_error("PG alternating bound did not decide");
            }
        }
        throw std::runtime_error("PG rejection exhausted safety limit");
    }
};
}
void mexFunction(int nlhs,mxArray *plhs[],int nrhs,const mxArray *prhs[]){
    if(nrhs!=2||nlhs!=1||!mxIsDouble(prhs[0])||mxIsComplex(prhs[0])||mxIsSparse(prhs[0])||
       !mxIsUint32(prhs[1])||mxGetNumberOfElements(prhs[1])!=2)
        mexErrMsgIdAndTxt("HBCM:PGInput","Use omega=pg1_devroye_mex(double_tilts,uint32_seed_pair)");
    auto seeds=static_cast<const uint32_t*>(mxGetData(prhs[1]));
    auto c=mxGetPr(prhs[0]);size_t n=mxGetNumberOfElements(prhs[0]);
    for(size_t j=0;j<n;++j) if(!std::isfinite(c[j])) mexErrMsgIdAndTxt("HBCM:PGInput","Tilts must be finite");
    plhs[0]=mxCreateNumericArray(mxGetNumberOfDimensions(prhs[0]),mxGetDimensions(prhs[0]),mxDOUBLE_CLASS,mxREAL);
    double* out=mxGetPr(plhs[0]);
    try{Sampler sampler(seeds[0],seeds[1]);for(size_t j=0;j<n;++j){out[j]=sampler.draw(c[j]);
        if(!(out[j]>0)||!std::isfinite(out[j])) throw std::runtime_error("Invalid PG output");}}
    catch(const std::exception& e){mexErrMsgIdAndTxt("HBCM:PGFailure","%s",e.what());}
}
