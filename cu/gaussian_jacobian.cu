extern "C" __global__ void jac(const double* x,const double* n,const double* z,
  const double* s,const double* a,double k,int rows,int count,int surface,int movable,
  double* P,double* D,double* Q){
  int i=blockIdx.x*blockDim.x+threadIdx.x;
  if(i>=rows*count)return;
  int u=i/count,j=i%count,row=3*u;
  double dx=x[row]-z[3*j],dy=x[row+1]-z[3*j+1],dz=x[row+2]-z[3*j+2];
  double r2=dx*dx+dy*dy+dz*dz,w=s[j],w2=w*w,k2=k*k;
  double p,g,d;basis(r2,w,k,p,g,d);
  double dn=surface?dx*n[row]+dy*n[row+1]+dz*n[row+2]:0.;
  P[i]=p; Q[i]=g; if(surface)D[i]=d*dn;
  if(!movable)return;
  int stride=rows*count;
  double e=0.;
  if(surface){
     if(r2<1.e-4*w2){
        const double c=0.079577471545947667884,t=0.79788456080286535588;
        double g0=c*t/(w*w2),h=k*w;
        double p0=c*(t/w-k*exp(0.5*h*h)*erfc(h*0.7071067811865475));
        double p2=(k2*p0-g0)/6.,p4=(k2*p2+g0/(2*w2))/20.;
        double p6=(k2*p4-g0/(8*w2*w2))/42.;
        e=8.*p4+24.*p6*r2;
     }else e=(k2*p-g-3.*d)/r2;
  }
  double scale=a[j]*w;
  #pragma unroll
  for(int t=0;t<3;t++){
    int l=i+(t+1)*stride;double r=t==0?dx:(t==1?dy:dz);
    P[l]=-scale*d*r;
    if(surface) D[l]=-scale*(d*n[row+t]+dn*e*r);
    Q[l]=scale*g*r/w2;
  }
  int l=i+4*stride;
  P[l]=-a[j]*w2*g;
  if(surface)D[l]=a[j]*g*dn;
  Q[l]=a[j]*(r2/w2-3.-k2*w2)*g;
}
