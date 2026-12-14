#include <metal_stdlib>
using namespace metal;
// CLG-TV optical-flow scalar equations.
inline float2 solve_at(uint2 at, int3 dims, float theta,
                      device const float4* matrices, device const float4* rhs,
                      device const float* pxu, device const float* pyu,
                      device const float* pxv, device const float* pyv,
                      device const float* flowx, device const float* flowy) {
    int j=int(at.y)*dims.z+int(at.x),t=int(at.y)*dims.x+int(at.x);
    float4 a=matrices[t], b=rhs[t];
    float fx=flowx[j]-b.x,fy=flowy[j]-b.y;
    float determinant=a.x*a.y-a.z*a.z;
    float numeratorX=fx*a.y-fy*a.z;
    float numeratorY=fy*a.x-fx*a.z;
    float sx=0,sy=0;
    if (abs(determinant)>=1e-7f) {sx=numeratorX/determinant;sy=numeratorY/determinant;}
    int left=at.x==0?j:j-1,above=at.y==0?j:j-dims.z;
    float divx=(pxu[j]-pxu[left])+(pyu[j]-pyu[above]);
    float divy=(pxv[j]-pxv[left])+(pyv[j]-pyv[above]);
    float qx=sx+theta*divx+float(at.x),qy=sy+theta*divy+float(at.y);
    float limitx=float(dims.x)-1,limity=float(dims.y)-1;
    return float2(min(max(-limitx,qx),limitx)-float(at.x),
                  min(max(-limity,qy),limity)-float(at.y));
}
// Primal is deliberately materialized before the second-stage dual gradient.
kernel void clgtv_primal(constant int3& dims [[buffer(0)]], constant float2& steps [[buffer(1)]],
 device const float4* matrices [[buffer(2)]], device const float4* rhs [[buffer(3)]],
 device const float* pxu [[buffer(4)]], device const float* pyu [[buffer(5)]],
 device const float* pxv [[buffer(6)]], device const float* pyv [[buffer(7)]],
 device const float* flowx [[buffer(8)]], device const float* flowy [[buffer(9)]],
 device float* newFlow [[buffer(10)]], uint2 at [[thread_position_in_grid]]) {
 if(at.x>=uint(dims.x)||at.y>=uint(dims.y))return;
 int j=int(at.y)*dims.x+int(at.x), n=dims.y*dims.x;
 float2 result=solve_at(at,dims,steps.x,matrices,rhs,pxu,pyu,pxv,pyv,flowx,flowy);
 newFlow[j]=result.x;newFlow[n+j]=result.y;
}
// dims.z is the old-field pitch; the stored primal and output dual are dense.
kernel void clgtv_dual(constant int3& dims [[buffer(0)]], constant float2& steps [[buffer(1)]],
 device const float4* matrices [[buffer(2)]],
 device const float* pxu [[buffer(4)]], device const float* pyu [[buffer(5)]],
 device const float* pxv [[buffer(6)]], device const float* pyv [[buffer(7)]],
 device const float* u [[buffer(8)]], device const float* v [[buffer(9)]],
 device float* newDual [[buffer(11)]], uint2 at [[thread_position_in_grid]]) {
 if(at.x>=uint(dims.x)||at.y>=uint(dims.y))return;
 int j=int(at.y)*dims.x+int(at.x),oldj=int(at.y)*dims.z+int(at.x),n=dims.y*dims.x;
 int right=at.x+1<uint(dims.x)?j+1:j,below=at.y+1<uint(dims.y)?j+dims.x:j;
 float4 gradients=float4(u[right]-u[j],u[below]-u[j],v[right]-v[j],v[below]-v[j]);
 float4 old=float4(pxu[oldj],pyu[oldj],pxv[oldj],pyv[oldj]);
 float damping=1-.02f*steps.y,d=matrices[j].w;
 for(int c=0;c<4;++c){float t=damping*old[c]+steps.y*gradients[c];newDual[c*n+j]=t/max(abs(t),d)*d;}
}

// ROF dual arithmetic. Reconstruction remains a separate
// tensor stage; image and incoming dual are materialized dense planar buffers.
kernel void rof_dual_update(device const float* image [[buffer(0)]],
 device const float* oldDual [[buffer(1)]], device float* nextDual [[buffer(2)]],
 constant float& step [[buffer(3)]], constant int2& dims [[buffer(4)]],
 uint2 at [[thread_position_in_grid]]) {
 if(at.x>=uint(dims.x)||at.y>=uint(dims.y))return;
 int j=int(at.y)*dims.x+int(at.x),n=dims.x*dims.y;
 int right=at.x+1<uint(dims.x)?j+1:j;
 int below=at.y+1<uint(dims.y)?j+dims.x:j;
 float dx=image[right]-image[j],dy=image[below]-image[j];
 float denominator=1+step*sqrt(dx*dx+dy*dy);
 nextDual[j]=(oldDual[j]+step*dx)/denominator;
 nextDual[n+j]=(oldDual[n+j]+step*dy)/denominator;
}
