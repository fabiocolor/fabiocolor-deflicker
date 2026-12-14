// Finite differences, residual and diffusion with integer mirror taps.
#include <metal_stdlib>
using namespace metal;
inline int mirror_index(int i,int n) { int r=i%(2*n); if(r<0)r+=2*n;return min(r,2*n-1-r); }
inline float fetch(device const float* a,int x,int y,int w,int h) { return a[mirror_index(y,h)*w+mirror_index(x,w)]; }
kernel void flow_linearize(constant int2& dims [[buffer(0)]],device const float* source [[buffer(1)]],device const float* warped [[buffer(2)]],device const float* flow [[buffer(3)]],device float* out [[buffer(4)]],uint2 p [[thread_position_in_grid]]) {
 int w=dims.x,h=dims.y,x=int(p.x),y=int(p.y);if(x>=w||y>=h)return;int n=w*h,i=y*w+x;
 float dx=fetch(warped,x-2,y,w,h);
 dx-=fetch(warped,x-1,y,w,h)*8.0f;
 dx+=fetch(warped,x+1,y,w,h)*8.0f;
 dx-=fetch(warped,x+2,y,w,h);dx/=12.0f;
 float dy=fetch(warped,x,y-2,w,h);
 dy-=fetch(warped,x,y-1,w,h)*8.0f;
 dy+=fetch(warped,x,y+1,w,h)*8.0f;
 dy-=fetch(warped,x,y+2,w,h);dy/=12.0f;
 out[i]=dx;out[n+i]=dy;
 out[2*n+i]=warped[i]-dx*flow[i]-dy*flow[n+i]-source[i];
}
kernel void flow_diffuse(constant int2& dims [[buffer(0)]],device const float* source [[buffer(1)]],device float* out [[buffer(2)]],uint2 p [[thread_position_in_grid]]) {
 int w=dims.x,h=dims.y,x=int(p.x),y=int(p.y);if(x>=w||y>=h)return;
 float dx=fetch(source,x+1,y,w,h)-fetch(source,x-1,y,w,h);
 float dy=fetch(source,x,y+1,w,h)-fetch(source,x,y-1,w,h);
 out[y*w+x]=fmax(1e-6f,exp(-sqrt(dx*dx+dy*dy)));
}
