// Both paths use the same potential and the same small-r series.
template<bool physical>
__device__ __forceinline__ void radial(double r2, double shape, double k,
        double &p, double &q, double &d) {
    const double t=0.79788456080286535588;
    double s=physical ? 0.70710678118654752440/shape : shape;
    double c=physical ? 0.44311346272637900682/(shape*shape*shape) : 0.079577471545947667884;
    double u=r2/(s*s), h=k*s, r=sqrt(r2);
    double g0=physical ? 1. : c*t/(s*s*s);
    double d2r2=physical ? shape*shape*r2 : 0.5*u;
    q=g0*exp(-d2r2);
    if(u<1.e-4){
        double p0=c*(t/s-k*exp(0.5*h*h)*erfc(h*0.7071067811865475));
        double p2=(k*k*p0-g0)/6., p4=(k*k*p2+g0/(2*s*s))/20.;
        double p6=(k*k*p4-g0/(8*s*s*s*s))/42.;
        p=p0+r2*(p2+r2*(p4+r2*p6));
        d=2*p2+r2*(4*p4+6*r2*p6);
    }else if(r>=(10.+h)*s){
        p=c*exp(0.5*h*h-k*r)/r;
        d=-(1+k*r)*p/r2;
    }else{
        double x=r/s;
        double a=exp(0.5*h*h-k*r)*erfc((h-x)*0.7071067811865475);
        double b=exp(0.5*h*h+k*r)*erfc((h+x)*0.7071067811865475);
        p=0.5*c*(a-b)/r;
        d=(q*s*s-0.5*c*k*(a+b)-p)/r2;
    }
}
__device__ __forceinline__ void basis(double r2, double s, double k,
        double &p, double &q, double &d) {
    radial<false>(r2,s,k,p,q,d);
}
