extern "C" __global__ void gaussian(const double* x,const double* z,const double* sig,
 double k,int n,int m,int physical,double *P,double *G,double *D){
 int i=blockIdx.x*blockDim.x+threadIdx.x;
 if(i>=n*m)return;
 int a=i/m, b=i%m;
 double u=x[a*3]-z[3*b],v=x[a*3+1]-z[3*b+1],w=x[a*3+2]-z[3*b+2];
 double p,g,d;
 if(physical) radial<true>(u*u+v*v+w*w,sig[b],k,p,g,d);
 else basis(u*u+v*v+w*w,sig[b],k,p,g,d);
 P[i]=p; G[i]=g; D[i]=d;
}
