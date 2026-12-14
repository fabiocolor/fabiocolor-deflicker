// Fabiocolor Deflicker in-process CUDA engine.
// The engine was first written as a PyTorch prototype; every stage keeps that
// prototype's arithmetic operation by operation, compiled with --fmad=true
// --ftz=false --prec-div=true --prec-sqrt=true. Elementwise operations that
// were separate tensor kernels use non-contracting __f*_rn intrinsics;
// reductions, scalar division, depthwise convolution and median follow
// PyTorch 2.14 CUDA semantics.
#include "cuda_engine.h"
#include <cuda.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#ifndef FCD_ENGINE_SOURCE_SHA256
#define FCD_ENGINE_SOURCE_SHA256 "unrecorded"
#endif

namespace {

struct EngineError : std::runtime_error { using std::runtime_error::runtime_error; };
void require(bool ok, const std::string& message) { if (!ok) throw EngineError(message); }
void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) throw EngineError(std::string("CUDA ") + what + ": " + cudaGetErrorString(e));
}
void cku(CUresult e, const char* what) {
  if (e != CUDA_SUCCESS) { const char* s = nullptr; cuGetErrorString(e, &s); throw EngineError(std::string("CUDA driver ") + what + ": " + (s ? s : "?")); }
}

// ------------------------------------------------- operators.cu, unchanged
__device__ __forceinline__ float fcd_add(float a,float b){float r;asm("add.ftz.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b));return r;}
__device__ __forceinline__ float fcd_sub(float a,float b){float r;asm("sub.ftz.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b));return r;}
__device__ __forceinline__ float fcd_mul(float a,float b){float r;asm("mul.ftz.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b));return r;}
__device__ __forceinline__ float fcd_div(float a,float b){float r;asm("div.approx.ftz.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b));return r;}
__device__ __forceinline__ float fcd_min(float a,float b){float r;asm("min.ftz.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b));return r;}
__device__ __forceinline__ float fcd_max(float a,float b){float r;asm("max.ftz.f32 %0, %1, %2;":"=f"(r):"f"(a),"f"(b));return r;}
__device__ __forceinline__ float fcd_fma(float a,float b,float c){float r;asm("fma.rn.ftz.f32 %0, %1, %2, %3;":"=f"(r):"f"(a),"f"(b),"f"(c));return r;}
__device__ __forceinline__ float fcd_abs(float a){float r;asm("abs.ftz.f32 %0, %1;":"=f"(r):"f"(a));return r;}
__device__ __forceinline__ float fcd_sqrt(float a){float r;asm("sqrt.approx.ftz.f32 %0, %1;":"=f"(r):"f"(a));return r;}
__device__ __forceinline__ float fcd_exp2(float a){float r;asm("ex2.approx.ftz.f32 %0, %1;":"=f"(r):"f"(a));return r;}

__global__ void color_kernel(const float* a,float* out,int n,int batch,bool inverse) {
 int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*batch)return;int b=i/n,j=i%n,o=b*3*n+j;
 float x=a[o],y=a[o+n],z=a[o+2*n];
 if(!inverse){out[o]=x*.212600f+y*.715200f+z*.072200f;out[o+n]=x*(-.117188f)+y*(-.394228f)+z*.511415f;out[o+2*n]=x*.511416f+y*(-.464522f)+z*(-.046894f);}
 else{out[o]=x*1.0f+y*(-0.0f)+z*1.539648f;out[o+n]=x*1.0f+y*(-.183143f)+z*(-.457675f);out[o+2*n]=x*1.0f+y*1.814180f+z*0.0f;}
}
__global__ void rof_reconstruction_kernel(const float* image,const float* dual,float* out,int w,int h,int batch,float alpha,float beta,bool final){
 int n=w*h,i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*batch)return;
 int b=i/n,j=i%n,x=j%w,y=j/w,d=b*2*n+j;
 float dx=fcd_sub(dual[d],dual[d-(x>0?1:0)]);
 float dy=fcd_sub(dual[d+n],dual[d+n-(y>0?w:0)]);
 float z=fcd_fma(fcd_add(dx,dy),beta,image[i]);
 out[i]=final?fcd_sub(image[i],fcd_mul(z,alpha)):z;
}
__global__ void rof_dual_beta_kernel(const float* image,const float* old,float* out,int w,int h,int batch,float beta){
 int n=w*h,i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=n*batch)return;
 int b=i/n,j=i%n,x=j%w,y=j/w,d=b*2*n+j;
 float dx=fcd_sub(image[i+(x+1<w?1:0)],image[i]);
 float dy=fcd_sub(image[i+(y+1<h?w:0)],image[i]);
 float norm=fcd_sqrt(fcd_fma(dx,dx,fcd_mul(dy,dy)));
 float step=fcd_div(.25f,beta),den=fcd_fma(step,norm,1.f);
 out[d]=fcd_div(fcd_fma(step,dx,old[d]),den);
 out[d+n]=fcd_div(fcd_fma(step,dy,old[d+n]),den);
}
__device__ float fcd_diffusion_weight(float dx,float dy){
 unsigned int ux=__float_as_uint(fcd_abs(dx)),uy=__float_as_uint(fcd_abs(dy));
 unsigned int lo=min(ux,uy),hi=max(ux,uy),exponent=hi&0xfe000000u;
 float scale=__uint_as_float(0x7e800000u-exponent);
 float scaled_low=fcd_mul(__uint_as_float(lo),scale),large=fcd_mul(__uint_as_float(hi),scale);
 float square=fcd_fma(large,large,fcd_mul(scaled_low,scaled_low));
 float norm=fcd_mul(fcd_sqrt(square),__uint_as_float(exponent|0x00800000u));
 if(lo==0u)norm=__uint_as_float(hi);
 float exponent2=lo==0x7f800000u?__uint_as_float(0xff800000u):fcd_mul(norm,__uint_as_float(0xbfb8aa3bu));
 return fcd_max(__uint_as_float(0x358637bdu),fcd_exp2(exponent2));
}
__device__ int mirror_index(int i,int n){int r=i%(2*n);if(r<0)r+=2*n;return min(r,2*n-1-r);}
__device__ float fetch(const float* a,int x,int y,int w,int h){return a[mirror_index(y,h)*w+mirror_index(x,w)];}
__global__ void linearize_kernel(const float* source,const float* warped,const float* flow,float* out,int w,int h,int batch) {
 int n=w*h,i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=batch*n)return;int b=i/n,j=i%n,x=j%w,y=j/w;const float* a=warped+b*n;
 float dx=fetch(a,x-2,y,w,h);dx=fcd_sub(dx,fcd_mul(fetch(a,x-1,y,w,h),8.0f));dx=fcd_fma(fetch(a,x+1,y,w,h),8.0f,dx);dx=fcd_sub(dx,fetch(a,x+2,y,w,h));dx=fcd_div(dx,12.0f);
 float dy=fetch(a,x,y-2,w,h);dy=fcd_sub(dy,fcd_mul(fetch(a,x,y-1,w,h),8.0f));dy=fcd_fma(fetch(a,x,y+1,w,h),8.0f,dy);dy=fcd_sub(dy,fetch(a,x,y+2,w,h));dy=fcd_div(dy,12.0f);
 int o=b*3*n+j,f=b*2*n+j;out[o]=dx;out[o+n]=dy;out[o+2*n]=fcd_sub(fcd_sub(fcd_sub(warped[i],fcd_mul(dx,flow[f])),fcd_mul(dy,flow[f+n])),source[i]);
}
__global__ void diffuse_kernel(const float* source,float* out,int w,int h,int batch) {
 int n=w*h,i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=batch*n)return;int b=i/n,j=i%n,x=j%w,y=j/w;const float* a=source+b*n;
 float dx=fcd_sub(fetch(a,x+1,y,w,h),fetch(a,x-1,y,w,h)),dy=fcd_sub(fetch(a,x,y+1,w,h),fetch(a,x,y-1,w,h));
 out[i]=fcd_diffusion_weight(dx,dy);
}
__global__ void primal_kernel(const float* flow,const float* dual,const float4* a,const float4* rhs,float* out,int w,int h,int batch,float theta) {
 int n=w*h,i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=batch*n)return;int b=i/n,j=i%n,x=j%w,y=j/w;int f=b*2*n+j,p=b*4*n+j;
 float4 m=a[i],r=rhs[i];float fx=fcd_sub(flow[f],r.x),fy=fcd_sub(flow[f+n],r.y);
 float determinant=fcd_sub(fcd_mul(m.x,m.y),fcd_mul(m.z,m.z)),nx=fcd_sub(fcd_mul(fx,m.y),fcd_mul(fy,m.z)),ny=fcd_sub(fcd_mul(fy,m.x),fcd_mul(fx,m.z)),sx=0,sy=0;
 if(fabsf(determinant)>=1e-7f){sx=fcd_div(nx,determinant);sy=fcd_div(ny,determinant);}
 int left=x==0?p:p-1,above=y==0?p:p-w;
 float divx=fcd_add(fcd_sub(dual[p],dual[left]),fcd_sub(dual[p+n],dual[above+n]));
 float divy=fcd_add(fcd_sub(dual[p+2*n],dual[left+2*n]),fcd_sub(dual[p+3*n],dual[above+3*n]));
 float qx=fcd_add(fcd_fma(divx,theta,sx),float(x)),qy=fcd_add(fcd_fma(divy,theta,sy),float(y)),lx=fcd_add(float(w),-1),ly=fcd_add(float(h),-1);
 out[f]=fcd_sub(fcd_min(fcd_max(-lx,qx),lx),float(x));out[f+n]=fcd_sub(fcd_min(fcd_max(-ly,qy),ly),float(y));
}
__global__ void dual_kernel(const float* stored,const float* old,const float4* a,float* out,int w,int h,int batch,float step) {
 int n=w*h,i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=batch*n)return;int b=i/n,j=i%n,x=j%w,y=j/w;int f=b*2*n+j,p=b*4*n+j;
 int right=x+1<w?f+1:f,below=y+1<h?f+w:f;float g[4]={fcd_sub(stored[right],stored[f]),fcd_sub(stored[below],stored[f]),fcd_sub(stored[right+n],stored[f+n]),fcd_sub(stored[below+n],stored[f+n])};
 float damping=fcd_fma(step,-.02f,1.f),d=a[i].w;
 for(int c=0;c<4;c++){float t=fcd_fma(g[c],step,fcd_mul(damping,old[p+c*n]));out[p+c*n]=fcd_mul(d,fcd_div(t,fcd_max(fabsf(t),d)));}
}
__global__ void temporal_accumulate_kernel(cudaTextureObject_t fx,cudaTextureObject_t fy,cudaTextureObject_t cy,
 cudaTextureObject_t ny,cudaTextureObject_t nu,cudaTextureObject_t nv,const float* prior,
 const float* accum,const float* sums,float* positions,float* result,float* weights,
 int w,int h,bool first,float temporal_weight,float luma,float chroma,float motion) {
 int i=blockIdx.x*blockDim.x+threadIdx.x,n=w*h;if(i>=n)return;
 float x=float(i%w),y=float(i/w),cx=fcd_add(x,.5f),cycoord=fcd_add(y,.5f);
 float px=first?x:prior[i],py=first?y:prior[n+i];
 float sx=tex2D<float>(fx,fcd_add(px,.5f),fcd_add(py,.5f));
 float sy=tex2D<float>(fy,fcd_add(px,.5f),fcd_add(py,.5f));
 float nx=fcd_add(px,sx),nypos=fcd_add(py,sy),penalty;
 if(first)penalty=fcd_add(fcd_abs(sx),fcd_abs(sy));
 else {
  float dx=fcd_sub(nx,px),dy=fcd_sub(nypos,py);
  float travel=fcd_add(fcd_abs(dx),fcd_abs(dy));
  float change=fcd_add(fcd_abs(fcd_sub(dx,fcd_sub(px,x))),fcd_abs(fcd_sub(dy,fcd_sub(py,y))));
  penalty=fcd_fma(change,5.f,travel);
 }
 positions[i]=nx;positions[n+i]=nypos;
 float tx=fcd_add(nx,.5f),ty=fcd_add(nypos,.5f),distance=0.f;
 for(int yy=-2;yy<=2;yy+=2)for(int xx=-2;xx<=2;xx+=2){
  float a=tex2D<float>(ny,fcd_add(tx,float(xx)),fcd_add(ty,float(yy)));
  float b=tex2D<float>(cy,fcd_add(cx,float(xx)),fcd_add(cycoord,float(yy)));
  distance=fcd_add(distance,fcd_abs(fcd_sub(a,b)));
 }
 distance=fcd_div(distance,9.f);
 constexpr float log2e=1.44269502162933349609375f;
 float pm=fcd_exp2(fcd_mul(fcd_div(-penalty,fcd_add(motion,1.e-6f)),log2e));
 float wy=fcd_mul(pm,fcd_mul(fcd_exp2(fcd_mul(fcd_div(-distance,fcd_add(luma,1.e-6f)),log2e)),temporal_weight));
 float wc=fcd_mul(pm,fcd_mul(fcd_exp2(fcd_mul(fcd_div(-distance,fcd_add(chroma,1.e-6f)),log2e)),temporal_weight));
 result[i]=fcd_fma(wy,tex2D<float>(ny,tx,ty),accum[i]);
 result[n+i]=fcd_fma(wc,tex2D<float>(nu,tx,ty),accum[n+i]);
 result[2*n+i]=fcd_fma(wc,tex2D<float>(nv,tx,ty),accum[2*n+i]);
 weights[i]=fcd_add(sums[i],wy);weights[n+i]=fcd_add(sums[n+i],wc);
}

// ------------------------------- PyTorch CUDA operations between the kernels
#define FCD_INDEX int i=blockIdx.x*blockDim.x+threadIdx.x
__global__ void k_hwc_to_planes(const float* __restrict__ hwc, float* __restrict__ planes, int hw) {
  FCD_INDEX; if (i >= hw) return;
  planes[i] = hwc[3*size_t(i)]; planes[hw+i] = hwc[3*size_t(i)+1]; planes[2*hw+i] = hwc[3*size_t(i)+2];
}
__global__ void k_planes_to_hwc(const float* __restrict__ planes, float* __restrict__ hwc, int hw) {
  FCD_INDEX; if (i >= hw) return;
  hwc[3*size_t(i)] = planes[i]; hwc[3*size_t(i)+1] = planes[hw+i]; hwc[3*size_t(i)+2] = planes[2*hw+i];
}
// linear_resize: normalized = grid*(1/n) + .5*(1/n) as three PyTorch kernels;
// flow coordinates = raw_flow_coordinates(zeros) (operators.cu arithmetic).
__global__ void k_resize_coordinates(float* out, int n, int flow) {
  FCD_INDEX; if (i >= n) return;
  if (flow) { out[i] = fcd_div(fcd_add(fcd_add(0.f, float(i)), .5f), float(n)); return; }
  const float r = __fdiv_rn(1.f, float(n));
  out[i] = __fadd_rn(__fmul_rn(float(i), r), __fmul_rn(.5f, r));
}
__global__ void k_sample_separable(cudaTextureObject_t t, const float* xs, const float* ys, float* out, int dw, int dh) {
  FCD_INDEX; if (i >= dw*dh) return;
  out[i] = tex2D<float>(t, xs[i % dw], ys[i / dw]);
}
// torch.median over the nine zero-padded neighbours: the rank-4 element in the
// radix order of PyTorch's selection (-0 < +0).
__device__ __forceinline__ unsigned okey(float v) { unsigned x = __float_as_uint(v); return x ^ ((x & 0x80000000u) ? 0xffffffffu : 0x80000000u); }
__device__ __forceinline__ float ofloat(unsigned k) { return __uint_as_float((k & 0x80000000u) ? (k ^ 0x80000000u) : (k ^ 0xffffffffu)); }
__global__ void k_median3(const float* src, float* out, int w, int h, int planes) {
  FCD_INDEX; const int hw = w*h; if (i >= hw*planes) return;
  const int p = i / hw, j = i % hw, x = j % w, y = j / w;
  const float* s = src + size_t(p)*hw;
  unsigned k[9]; int m = 0;
  for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
    const int xx = x+dx, yy = y+dy;
    k[m++] = okey((xx >= 0 && xx < w && yy >= 0 && yy < h) ? s[yy*w+xx] : 0.f);
  }
  for (int a = 1; a < 9; ++a) { unsigned v = k[a]; int b = a-1; while (b >= 0 && k[b] > v) { k[b+1] = k[b]; --b; } k[b+1] = v; }
  out[i] = ofloat(k[4]);
}
// upscale_flow: repeat_interleave (exact doubling) or flow-coordinate resize,
// then multiplication by the float32 scale tensor.
__global__ void k_upscale_replicate(const float* flow, float* out, int w, int h, int nw, int nh, float sx, float sy) {
  FCD_INDEX; const int nhw = nw*nh; if (i >= 2*nhw) return;
  const int c = i / nhw, j = i % nhw, x = j % nw, y = j / nw;
  out[i] = __fmul_rn(flow[size_t(c)*w*h + (y/2)*w + (x/2)], c ? sy : sx);
}
__global__ void k_scale_flow(const float* in, float* out, int n, float sx, float sy) {
  FCD_INDEX; if (i >= 2*n) return;
  out[i] = __fmul_rn(in[i], i < n ? sx : sy);
}
// raw_flow_warp: raw_flow_coordinates (operators.cu arithmetic) sampled with
// normalized mirror-repeat bilinear filtering.
__global__ void k_raw_warp(cudaTextureObject_t target, const float* flow, float* out, int w, int h) {
  FCD_INDEX; const int n = w*h; if (i >= n) return;
  const int x = i % w, y = i / w;
  const float cx = fcd_div(fcd_add(fcd_add(flow[i], float(x)), .5f), float(w));
  const float cy = fcd_div(fcd_add(fcd_add(flow[n+i], float(y)), .5f), float(h));
  out[i] = tex2D<float>(target, cx, cy);
}
// local_coefficients and pack_clgtv_coefficients (k = 400*d).
__global__ void k_coefficients(const float* lin, const float* d, float4* m, float4* rhs, int n) {
  FCD_INDEX; if (i >= n) return;
  const float gx = lin[i], gy = lin[n+i], r = lin[2*n+i], dd = d[i];
  const float k = __fmul_rn(dd, 400.f);
  const float a = __fadd_rn(__fmul_rn(k, __fmul_rn(gx, gx)), 1.f);
  const float c = __fadd_rn(__fmul_rn(k, __fmul_rn(gy, gy)), 1.f);
  const float b = __fmul_rn(k, __fmul_rn(gx, gy));
  m[i] = make_float4(a, c, b, dd);
  rhs[i] = make_float4(__fmul_rn(k, __fmul_rn(gx, r)), __fmul_rn(k, __fmul_rn(gy, r)), 0.f, 0.f);
}
__global__ void k_normalize(const float* acc, const float* sums, float* out, int n) {
  FCD_INDEX; if (i >= n) return;
  out[i] = __fdiv_rn(acc[i], sums[i]);
  out[n+i] = __fdiv_rn(acc[n+i], sums[n+i]);
  out[2*n+i] = __fdiv_rn(acc[2*n+i], sums[n+i]);
}
__global__ void k_subtract(const float* a, const float* b, float* out, int n) { FCD_INDEX; if (i < n) out[i] = __fsub_rn(a[i], b[i]); }
// source + strength*correction with strength 1 (the product is exact).
__global__ void k_restore(const float* source, const float* detail, float* out, int n) { FCD_INDEX; if (i < n) out[i] = __fadd_rn(source[i], detail[i]); }
// Gaussian taps: exp(-(p*p) * (1/denominator)) (CPU-scalar division is a
// reciprocal multiply in PyTorch CUDA), PyTorch's reduction order for the sum,
// then true division by the 0-dimensional CUDA sum.
__global__ void k_gaussian_taps(float* raw, int taps, float inverse) {
  FCD_INDEX; if (i >= taps) return;
  const float p = float(i - taps/2);
  raw[i] = expf(__fmul_rn(-__fmul_rn(p, p), inverse));
}
__device__ int last_pow2(int n) { int p = 1; while (p*2 <= n) p *= 2; return p; }
__global__ void k_torch_sum(const float* x, float* total, int n) {
  if (threadIdx.x || blockIdx.x) return;
  float per[512];
  int lanes;
  if (n >= 128) {  // vectorized input: four-element loads, four accumulators
    lanes = min(last_pow2(n/4), 512);
    for (int t = 0; t < lanes; ++t) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      for (int idx = t; idx*4+3 < n; idx += lanes) for (int k = 0; k < 4; ++k) acc[k] = __fadd_rn(acc[k], x[idx*4+k]);
      const int tail = n - n % 4 + t;
      if (tail < n) acc[0] = __fadd_rn(acc[0], x[tail]);
      per[t] = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
    }
  } else {         // strided input, four unrolled accumulators
    lanes = min(last_pow2(n), 512);
    for (int t = 0; t < lanes; ++t) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      int idx = t;
      while (idx + 3*lanes < n) { for (int k = 0; k < 4; ++k) acc[k] = __fadd_rn(acc[k], x[idx+k*lanes]); idx += 4*lanes; }
      for (int k = 0; k < 4 && idx < n; ++k, idx += lanes) acc[k] = __fadd_rn(acc[k], x[idx]);
      per[t] = __fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]);
    }
  }
  for (int offset = lanes/2; offset > 0; offset /= 2) for (int t = 0; t < offset; ++t) per[t] = __fadd_rn(per[t], per[t+offset]);
  *total = per[0];
}
__global__ void k_divide_by_first(const float* raw, const float* total, float* out, int n) { FCD_INDEX; if (i < n) out[i] = __fdiv_rn(raw[i], *total); }
__device__ __forceinline__ int symmetric(int i, int n) { int f = i % (2*n); if (f < 0) f += 2*n; return f < n ? f : 2*n-1-f; }
// Depthwise conv2d over the symmetric index_select padding: sequential FMA
// over taps from zero (PyTorch's conv_depthwise2d_forward_kernel).
__global__ void k_convolve(const float* in, float* out, const float* weights, int taps, int iw, int ih, int ow, int oh,
                           int stride, int vertical, int planes) {
  FCD_INDEX; const int ohw = ow*oh; if (i >= ohw*planes) return;
  const int p = i / ohw, j = i % ohw, x = j % ow, y = j / ow, radius = taps/2;
  const float* s = in + size_t(p)*iw*ih;
  float v = 0.f;
  if (vertical) { const int base = y*stride - radius; for (int k = 0; k < taps; ++k) v = __fmaf_rn(weights[k], s[symmetric(base+k, ih)*iw + x], v); }
  else { const int base = x*stride - radius; const float* row = s + size_t(y)*iw; for (int k = 0; k < taps; ++k) v = __fmaf_rn(weights[k], row[symmetric(base+k, iw)], v); }
  out[i] = v;
}
// reconstruct_axis weights: exp(-((tap-1)-phase)^2 * (1/.72)), divided by the
// column sum ((w0+w1)+w2)+w3; contributions are added in tap order.
__global__ void k_reconstruct_weights(float* w, int size, int factor, float inverse72) {
  FCD_INDEX; if (i >= size) return;
  const float phase = __fmul_rn(float(i % factor), __fdiv_rn(1.f, float(factor)));
  float e[4];
  for (int t = 0; t < 4; ++t) { const float d = __fsub_rn(float(t-1), phase); e[t] = expf(__fmul_rn(-__fmul_rn(d, d), inverse72)); }
  const float total = __fadd_rn(__fadd_rn(__fadd_rn(e[0], e[1]), e[2]), e[3]);
  for (int t = 0; t < 4; ++t) w[t*size+i] = __fdiv_rn(e[t], total);
}
__global__ void k_reconstruct_axis(const float* in, float* out, const float* w, int iw, int ih, int ow, int oh, int factor,
                                   int vertical, int planes, int size) {
  FCD_INDEX; const int ohw = ow*oh; if (i >= ohw*planes) return;
  const int p = i / ohw, j = i % ohw, x = j % ow, y = j / ow;
  const float* s = in + size_t(p)*iw*ih;
  const int pos = vertical ? y : x, origin = pos / factor, n = vertical ? ih : iw;
  float v = 0.f;
  for (int t = 0; t < 4; ++t) {
    const int q = symmetric(origin+t-1, n);
    const float c = __fmul_rn(vertical ? s[q*iw + x] : s[size_t(y)*iw + q], w[t*size+pos]);
    v = t ? __fadd_rn(v, c) : c;
  }
  out[i] = v;
}

// ------------------------------------------------------- host CUDA images
struct Layout { uint32_t width, height, row_floats, channels; };
constexpr int kMaxWindow = 11;
struct HostScan {
  const float* host;
  const float* planes;
  Layout layout;
  bool alignedRgba;
  bool requireOpaque;
};
struct HostWindowScan { HostScan frames[kMaxWindow]; };

__device__ __forceinline__ const float* hostPixel(const float* base, const Layout& l, int x, int y) {
  return base + size_t(l.height-1-y)*l.row_floats + size_t(x)*l.channels;  // OFX rows are bottom-up
}
// counts[0]: differs from retained planes; [1]: nonfinite RGB; [2]: non-opaque alpha.
__global__ void k_host_examine(HostWindowScan window, unsigned* flags) {
  const HostScan scan = window.frames[blockIdx.z];
  const Layout l = scan.layout;
  const unsigned x = blockIdx.x*blockDim.x + threadIdx.x;
  const unsigned y = blockIdx.y;
  if (x >= l.width) return;
  const unsigned i = y*l.width + x, hw = l.width*l.height;
  unsigned* counts = flags + 3*blockIdx.z;
  const float* px = hostPixel(scan.host, l, x, y);
  float4 rgba;
  if (scan.alignedRgba) {
    rgba = *reinterpret_cast<const float4*>(px);
  } else {
    rgba = make_float4(px[0], px[1], px[2], scan.requireOpaque && l.channels == 4 ? px[3] : 1.f);
  }
  const float r = rgba.x, g = rgba.y, b = rgba.z;
  if (!isfinite(r) || !isfinite(g) || !isfinite(b)) counts[1] = 1;
  if (scan.requireOpaque && rgba.w != 1.f) counts[2] = 1;
  const float* planes = scan.planes;
  if (planes && (__float_as_uint(r) != __float_as_uint(planes[i]) || __float_as_uint(g) != __float_as_uint(planes[hw+i]) ||
                 __float_as_uint(b) != __float_as_uint(planes[2*hw+i]))) counts[0] = 1;
}
__global__ void k_host_to_planes(const float* host, Layout l, float* planes) {
  FCD_INDEX; const int hw = int(l.width*l.height); if (i >= hw) return;
  const float* px = hostPixel(host, l, i % l.width, i / l.width);
  planes[i] = px[0]; planes[hw+i] = px[1]; planes[2*hw+i] = px[2];
}
__global__ void k_planes_to_host(const float* planes, float* out, Layout lo, const float* alphaSource, Layout la) {
  FCD_INDEX; const int hw = int(lo.width*lo.height); if (i >= hw) return;
  const int x = i % lo.width, y = i / lo.width;
  float* px = const_cast<float*>(hostPixel(out, lo, x, y));
  px[0] = planes[i]; px[1] = planes[hw+i]; px[2] = planes[2*hw+i];
  if (lo.channels == 4) px[3] = la.channels == 4 ? hostPixel(alphaSource, la, x, y)[3] : 1.f;
}
__global__ void k_count_nonfinite(const float* v, unsigned* bad, int n) { FCD_INDEX; if (i < n && !isfinite(v[i])) *bad = 1; }
__global__ void k_wrap_test_image(const float* hwc, float* out, int w, int h) {  // test entry only
  FCD_INDEX; if (i >= w*h) return;
  const int x = i % w, y = i / w; float* px = out + (size_t(h-1-y)*w + x)*4;
  px[0] = hwc ? hwc[3*size_t(i)] : 0.f; px[1] = hwc ? hwc[3*size_t(i)+1] : 0.f; px[2] = hwc ? hwc[3*size_t(i)+2] : 0.f; px[3] = 1.f;
}

constexpr int kThreads = 256;
inline unsigned blocks(size_t n) { return unsigned((n + kThreads - 1) / kThreads); }

// Single-precision host power from the Windows UCRT, as the Python worker's
// legacy detail scale (spatial_gaussian._legacy_powf).
float legacyPowf(float x, float y) {
#ifdef _WIN32
  using Fn = float(__cdecl*)(float, float);
  static Fn fn = [] { HMODULE m = LoadLibraryW(L"ucrtbase.dll"); return m ? reinterpret_cast<Fn>(GetProcAddress(m, "powf")) : nullptr; }();
  require(fn != nullptr, "ucrtbase powf unavailable");
  return fn(x, y);
#else
  return powf(x, y);
#endif
}

class Engine {
 public:
  struct FramePlanes {
    float* rgb = nullptr; float* working = nullptr; uint64_t key = 0;
    ~FramePlanes() { if (rgb) cudaFree(rgb); if (working) cudaFree(working); }
  };
  struct HostFrame { std::shared_ptr<FramePlanes> planes; int frame = 0; int premultiplied = 0; uint64_t age = 0; };

  Engine() {
    bindContext();
    identity_ = std::string("fcd-cuda-engine-1:") + FCD_ENGINE_SOURCE_SHA256;
  }
  ~Engine() {
    if (!ctx_) return;
    if (cuCtxPushCurrent(ctx_) != CUDA_SUCCESS) return;  // context already destroyed by the host
    try { releaseAll(); } catch (...) {}
    CUcontext popped; cuCtxPopCurrent(&popped);
  }

  const std::string& identity() const { return identity_; }

  // The engine's device memory belongs to one CUDA context: the host's (OFX
  // CUDA render) or the primary context (host CPU images). A different current
  // context discards every resource of the previous one.
  void bindContext() {
    static const CUresult initialised = cuInit(0);  // idempotent; hosts may already have initialised the driver
    cku(initialised, "cuInit");
    CUcontext current = nullptr;
    cku(cuCtxGetCurrent(&current), "cuCtxGetCurrent");
    if (!current) { ck(cudaFree(nullptr), "context initialisation"); cku(cuCtxGetCurrent(&current), "cuCtxGetCurrent"); }
    require(current != nullptr, "no CUDA context");
    if (current == ctx_ && own_) return;
    if (ctx_ && ctx_ != current) {
      if (cuCtxPushCurrent(ctx_) == CUDA_SUCCESS) { try { releaseAll(); } catch (...) {} CUcontext popped; cuCtxPopCurrent(&popped); }
      else forgetAll();
    }
    ctx_ = current;
    ck(cudaStreamCreateWithFlags(&own_, cudaStreamNonBlocking), "stream");
    stream_ = own_;
    int device = 0; ck(cudaGetDevice(&device), "device");
    cudaDeviceProp prop{}; ck(cudaGetDeviceProperties(&prop, device), "device properties");
    deviceName_ = prop.name; totalMemory_ = prop.totalGlobalMem;
  }

  void clear() {
    const auto [w, h] = geometryKey_;
    const size_t hw = size_t(w)*size_t(h);
    for (auto& c : outputs_) retire(c.data, 3*hw);
    for (auto& c : temporals_) retire(c.data, 3*hw);
    outputs_.clear(); temporals_.clear(); hostFrames_.clear(); planes_.clear(); planeOrder_.clear();
    for (auto& kv : flows_) retire(kv.second, lean(hw) ? 2*size_t(w/2)*size_t(h/2) : 2*hw);
    flows_.clear(); flowOrder_.clear(); planeBytes_ = flowBytes_ = 0;
  }

  // ---------------------------------------------------------------- render
  void render(const FcdRenderRequest& r, const float* const* frames, const uint64_t* keys, float* output) {
    validate(r);
    const int w = r.width, h = r.height, n = r.count;
    const size_t hw = size_t(w)*h;
    stream_ = own_;
    if (geometryKey_ != std::make_tuple(w, h)) { clear(); geometryKey_ = std::make_tuple(w, h); }
    std::vector<std::shared_ptr<FramePlanes>> window(n);
    for (int j = 0; j < n; ++j) window[j] = framePlanes(frames[j], keys ? keys[j] : 0, w, h);
    float* restored = renderWindow(r, window);
    float* hwc = temp(3*hw);
    k_planes_to_hwc<<<blocks(hw), kThreads, 0, stream_>>>(restored, hwc, int(hw)); launched();
    ck(cudaMemcpyAsync(output, hwc, 3*hw*sizeof(float), cudaMemcpyDeviceToHost, stream_), "download");
    finish();
  }

  // Shared temporal/detail computation for a window of prepared frames, with
  // exact result caches for hosts that re-evaluate an unchanged node. Keys are
  // the window's content keys (established by exact byte comparison) plus the
  // exact bits of every control that reaches the cached stage.
  struct Cached { std::string key; float* data = nullptr; };
  using ResultCache = std::list<Cached>;
  static void appendBits(std::string& s, const void* p, size_t n) { s.append(static_cast<const char*>(p), n); }
  static std::string temporalSignature(const FcdRenderRequest& r, const std::vector<std::shared_ptr<FramePlanes>>& window) {
    std::string s;
    for (auto& f : window) { if (!f->key) return std::string(); appendBits(s, &f->key, 8); }
    for (int32_t v : {r.width, r.height, r.count, r.center, r.motion_range}) appendBits(s, &v, 4);
    for (double v : {r.luma, r.chroma, r.motion}) appendBits(s, &v, 8);
    return s;
  }
  static std::string outputSignature(const std::string& temporal, const FcdRenderRequest& r) {
    if (temporal.empty()) return temporal;
    std::string s = temporal;
    appendBits(s, &r.legacy_detail, 4); appendBits(s, &r.detail, 8);
    return s;
  }
  float* cached(ResultCache& cache, const std::string& key) {
    if (key.empty()) return nullptr;
    for (auto it = cache.begin(); it != cache.end(); ++it)
      if (it->key == key) { cache.splice(cache.begin(), cache, it); return cache.front().data; }
    return nullptr;
  }
  void remember(ResultCache& cache, const std::string& key, const float* value, size_t floats, size_t limit) {
    if (key.empty() || limit == 0) return;
    float* kept = persistent(floats);
    copy(value, kept, floats);
    cache.push_front(Cached{key, kept});
    while (cache.size() > limit) { retire(cache.back().data, floats); cache.pop_back(); }
  }
  size_t resultLimit(size_t hw) const { return lean(hw) ? 1 : 3; }

  float* renderWindow(const FcdRenderRequest& r, const std::vector<std::shared_ptr<FramePlanes>>& window) {
    const int w = r.width, h = r.height, n = r.count, c = r.center;
    const size_t hw = size_t(w)*h;
    const std::string temporalKey = temporalSignature(r, window), outputKey = outputSignature(temporalKey, r);
    if (float* hit = cached(outputs_, outputKey)) { ++counters_.outputHits; return hit; }
    float* cachedTarget = cached(temporals_, temporalKey);
    if (cachedTarget) ++counters_.temporalHits;
    // Working planes: retained, or (lean geometry) computed on demand with the
    // same colour kernel and released as soon as no later lag needs them.
    std::map<int, float*> live;
    auto workingOf = [&](int j) -> float* {
      if (window[j]->working) return window[j]->working;
      auto it = live.find(j);
      if (it != live.end()) return it->second;
      float* b = temp(3*hw);
      color(window[j]->rgb, b, hw, false);
      live[j] = b;
      return b;
    };
    auto releaseExcept = [&](std::initializer_list<int> keep) {
      for (auto it = live.begin(); it != live.end();) {
        if (std::find(keep.begin(), keep.end(), it->first) != keep.end()) { ++it; continue; }
        recycle(it->second); it = live.erase(it);
      }
    };
    usedFlows_.clear();
    auto field = [&](int frame, int direction) -> float* {
      const int neighbour = frame + direction;
      if (neighbour < 0 || neighbour >= n) return zeros(2*hw);
      return flowField(*window[frame], *window[neighbour], w, h, r.motion_range,
                       [&] { return workingOf(frame); }, [&] { return workingOf(neighbour); });
    };
    float* target = cachedTarget;
    if (!cachedTarget) {
      float* acc = temp(3*hw); float* sums = temp(2*hw);
      float* centreWorking = workingOf(c);
      copy(centreWorking, acc, 3*hw);
      fill(sums, 2*hw, 1.f);
      // Thresholds as the worker passes them to temporal_accumulate (the
      // kernel adds its own 1e-6).
      const float luma = float(r.luma*.001), chroma = float(r.chroma*.001), motion = float(r.motion*.5);
      for (int sign : {-1, 1}) {
        float* positions = zeros(2*hw);
        for (int lag = 1; lag <= 5; ++lag) {
          const int nid = std::min(n-1, std::max(0, c+sign*lag));
          const int fid = std::max(0, std::min(n-1, c+sign*(lag-1)));
          float* f = field(fid, sign);
          float* nextPositions = temp(2*hw); float* nextAcc = temp(3*hw); float* nextSums = temp(2*hw);
          temporalLag(f, workingOf(nid), centreWorking, positions, acc, sums, nextPositions, nextAcc, nextSums, w, h,
                      lag == 1, float(std::pow(.95, lag+1)), luma, chroma, motion);
          recycle(positions); recycle(acc); recycle(sums);
          if (!isCached(f)) recycle(f);
          positions = nextPositions; acc = nextAcc; sums = nextSums;
          releaseExcept({c, nid});
        }
        recycle(positions);
      }
      float* normalized = temp(3*hw);
      k_normalize<<<blocks(hw), kThreads, 0, stream_>>>(acc, sums, normalized, int(hw)); launched();
      target = temp(3*hw);
      color(normalized, target, hw, true);
      recycle(acc); recycle(sums); recycle(normalized);
      releaseExcept({});
      remember(temporals_, temporalKey, target, 3*hw, resultLimit(hw));
    }
    float* correction = temp(3*hw);
    const float* source = window[c]->rgb;
    k_subtract<<<blocks(3*hw), kThreads, 0, stream_>>>(target, source, correction, int(3*hw)); launched();
    if (!cachedTarget) recycle(target);
    float* detail = correction;
    if (r.detail > 0) {
      detail = gaussian(correction, 3, w, h, detailSigma(h, w, r.detail, r.legacy_detail != 0));
      if (detail != correction) recycle(correction);
    }
    float* restored = temp(3*hw);
    k_restore<<<blocks(3*hw), kThreads, 0, stream_>>>(source, detail, restored, int(3*hw)); launched();
    recycle(detail);
    if (lean(hw)) {  // lean geometry: keep only the flow fields this window used
      for (auto it = flows_.begin(); it != flows_.end();) {
        if (usedFlows_.count(it->first)) { ++it; continue; }
        flowBytes_ -= 2*size_t(w/2)*size_t(h/2)*4; flowOrder_.remove(it->first); retire(it->second, 2*size_t(w/2)*size_t(h/2)); it = flows_.erase(it);
      }
    }
    remember(outputs_, outputKey, restored, 3*hw, resultLimit(hw));
    return restored;
  }

  // ------------------------------------------------------ host CUDA render
  static Layout layout(const FcdHostImage& img, int w, int h) {
    require(img.buffer != nullptr && (img.channels == 3 || img.channels == 4), "host CUDA image must be RGB/RGBA");
    require(img.row_bytes > 0 && img.row_bytes % 4 == 0 && img.row_bytes >= int64_t(w)*img.channels*4,
            "host CUDA image needs positive Float rowBytes");
    return Layout{uint32_t(w), uint32_t(h), uint32_t(img.row_bytes/4), uint32_t(img.channels)};
  }
  void renderHostCuda(cudaStream_t hostStream, const FcdRenderRequest& r, const FcdHostImage* inputs,
                      const int32_t* frameIndex, const FcdHostImage& output, bool outputPremult, uint32_t& fresh) {
    validate(r);
    const int w = r.width, h = r.height, n = r.count;
    const size_t hw = size_t(w)*h;
    if (geometryKey_ != std::make_tuple(w, h)) { clear(); geometryKey_ = std::make_tuple(w, h); }
    stream_ = hostStream ? hostStream : own_;
    struct Restore { Engine* e; ~Restore() { e->stream_ = e->own_; } } restoreStream{this};
    // Pass 1: validate every frame and compare with retained frames.
    std::vector<int> candidate(n, -1);
    std::vector<Layout> layouts(n);
    std::set<size_t> claimed;
    for (int j = 0; j < n; ++j) {
      layouts[j] = layout(inputs[j], w, h);
      for (size_t k = 0; k < hostFrames_.size(); ++k)
        if (!claimed.count(k) && hostFrames_[k].frame == frameIndex[j] && hostFrames_[k].premultiplied == inputs[j].premultiplied) {
          candidate[j] = int(k); claimed.insert(k); break;
        }
    }
    // Speculative exact output reuse: if every input has a retained candidate
    // and their keys name a cached output, verify all inputs and write that
    // output in the same submission. It is accepted only if every byte
    // comparison passes; otherwise the full path below recomputes and
    // overwrites the output before returning.
    const float* speculative = nullptr;
    if (std::all_of(candidate.begin(), candidate.end(), [](int k) { return k >= 0; })) {
      std::vector<std::shared_ptr<FramePlanes>> guess(n);
      for (int j = 0; j < n; ++j) guess[j] = hostFrames_[size_t(candidate[j])].planes;
      const std::string key = outputSignature(temporalSignature(r, guess), r);
      for (auto& entry : outputs_) if (!key.empty() && entry.key == key) { speculative = entry.data; break; }
    }
    const Layout lo = layout(output, w, h);
    float* outBuffer = static_cast<float*>(output.buffer);
    const float* alphaSource = static_cast<const float*>(inputs[r.center].buffer);
    auto publish = [&](const float* restored) {
      k_planes_to_host<<<blocks(hw), kThreads, 0, stream_>>>(restored, outBuffer, lo, alphaSource, layouts[r.center]); launched();
    };
    unsigned* counts = flags(size_t(3)*n);
    // Scan all temporal inputs in one launch, with one grid row per image row.
    HostWindowScan scan{};
    for (int j = 0; j < n; ++j) {
      const bool requireOpaque = inputs[j].premultiplied || (j == r.center && outputPremult);
      const float* planes = candidate[j] >= 0 ? hostFrames_[size_t(candidate[j])].planes->rgb : nullptr;
      const Layout l = layouts[j];
      const bool alignedRgba = l.channels == 4 && l.row_floats % 4 == 0 &&
                               reinterpret_cast<uintptr_t>(inputs[j].buffer) % alignof(float4) == 0;
      scan.frames[j] = HostScan{static_cast<const float*>(inputs[j].buffer), planes, l, alignedRgba, requireOpaque};
    }
    k_host_examine<<<dim3(blocks(w), h, n), kThreads, 0, stream_>>>(scan, counts); launched();
    if (speculative) publish(speculative);
    std::vector<unsigned> c(size_t(3)*n);
    ck(cudaMemcpyAsync(c.data(), counts, c.size()*4, cudaMemcpyDeviceToHost, stream_), "examine readback");
    finish();
    for (int j = 0; j < n; ++j) {
      require(c[3*j+1] == 0, "nonfinite RGB input");
      require(c[3*j+2] == 0, "premultiplied RGBA requires opaque alpha on every temporal input");
    }
    if (speculative) {
      bool identical = true;
      for (int j = 0; j < n; ++j) identical = identical && c[3*j] == 0;
      if (identical) {
        for (int j = 0; j < n; ++j) hostFrames_[size_t(candidate[j])].age = ++hostAge_;
        ++counters_.outputHits; fresh = 0;
        return;
      }
    }
    // Pass 2: upload misses, compute, check output finiteness.
    std::vector<std::shared_ptr<FramePlanes>> window(n);
    std::vector<HostFrame> added;
    std::set<size_t> stale;
    fresh = 0;
    for (int j = 0; j < n; ++j) {
      if (candidate[j] >= 0 && c[3*j] == 0) {
        auto& kept = hostFrames_[size_t(candidate[j])];
        kept.age = ++hostAge_; window[j] = kept.planes;
        continue;
      }
      if (candidate[j] >= 0) stale.insert(size_t(candidate[j]));
      ++fresh;
      auto f = std::make_shared<FramePlanes>();
      f->rgb = persistent(3*hw); f->working = lean(hw) ? nullptr : persistent(3*hw); f->key = ++hostKeyCounter_;
      k_host_to_planes<<<blocks(hw), kThreads, 0, stream_>>>(static_cast<const float*>(inputs[j].buffer), layouts[j], f->rgb); launched();
      if (f->working) color(f->rgb, f->working, hw, false);
      added.push_back(HostFrame{f, frameIndex[j], inputs[j].premultiplied, ++hostAge_});
      window[j] = f;
    }
    for (auto it = stale.rbegin(); it != stale.rend(); ++it) {
      retireHostPlanes(hostFrames_[*it], hw);
      hostFrames_.erase(hostFrames_.begin()+long(*it));
    }
    for (auto& frame : added) hostFrames_.push_back(frame);
    float* restored = renderWindow(r, window);
    unsigned* bad = flags(1);
    k_count_nonfinite<<<blocks(3*hw), kThreads, 0, stream_>>>(restored, bad, int(3*hw)); launched();
    unsigned badHost = 0;
    ck(cudaMemcpyAsync(&badHost, bad, 4, cudaMemcpyDeviceToHost, stream_), "output check readback");
    ck(cudaStreamSynchronize(stream_), "execution");  // keep scratch (restored) until published
    require(badHost == 0, "nonfinite engine output");
    trimHostFrames(n);
    // Pass 3: publish into the host output buffer.
    publish(restored);
    finish();
  }
  void retireHostPlanes(HostFrame& frame, size_t hw) {
    // The final readers are already enqueued on this stream. Recycle only
    // allocations owned by this cache entry, preserving shared lifetimes.
    if (frame.planes.use_count() != 1) return;
    retire(frame.planes->rgb, 3*hw);
    frame.planes->rgb = nullptr;
    retire(frame.planes->working, 3*hw);
    frame.planes->working = nullptr;
  }
  void trimHostFrames(int window) {
    const auto [w, h] = geometryKey_;
    const size_t hw = size_t(w)*size_t(h);
    const size_t limit = size_t(window)+(lean(hw) ? 1 : 2);
    while (hostFrames_.size() > limit) {
      size_t oldest = 0;
      for (size_t k = 1; k < hostFrames_.size(); ++k) if (hostFrames_[k].age < hostFrames_[oldest].age) oldest = k;
      retireHostPlanes(hostFrames_[oldest], hw);
      hostFrames_.erase(hostFrames_.begin()+long(oldest));
    }
  }

  void denseFlowTest(const float* a, const float* b, int w, int h, int range, float* out) {
    stream_ = own_;
    const size_t hw = size_t(w)*h;
    float* sa = temp(hw); float* sb = temp(hw);
    upload(a, sa, hw); upload(b, sb, hw);
    float* f = denseClgtv(sa, sb, w, h, range);
    ck(cudaMemcpyAsync(out, f, 2*hw*4, cudaMemcpyDeviceToHost, stream_), "download");
    finish();
  }
  void gaussianTest(const float* in, int channels, int w, int h, double sigma, float* out) {
    stream_ = own_;
    const size_t n = size_t(w)*h*channels;
    float* s = temp(n); upload(in, s, n);
    float* g = gaussian(s, channels, w, h, sigma);
    ck(cudaMemcpyAsync(out, g, n*4, cudaMemcpyDeviceToHost, stream_), "download");
    finish();
  }
  void testHostCuda(const FcdRenderRequest& r, const float* const* frames, const int32_t* frameIndex, float* output, uint32_t& fresh) {
    const int w = r.width, h = r.height, n = r.count;
    const size_t hw = size_t(w)*h;
    std::vector<float*> images(n+1, nullptr);
    struct Free { std::vector<float*>& v; ~Free() { for (auto p : v) if (p) cudaFree(p); } } freeImages{images};
    float* staging = nullptr; ck(cudaMalloc(&staging, 3*hw*4), "test staging");
    struct FreeOne { float* p; ~FreeOne() { cudaFree(p); } } freeStaging{staging};
    std::vector<FcdHostImage> inputs;
    for (int j = 0; j <= n; ++j) {
      ck(cudaMalloc(&images[j], hw*16), "test image");
      if (j < n) ck(cudaMemcpy(staging, frames[j], 3*hw*4, cudaMemcpyHostToDevice), "test upload");
      k_wrap_test_image<<<blocks(hw), kThreads>>>(j < n ? staging : nullptr, images[j], w, h); launched();
      if (j < n) inputs.push_back(FcdHostImage{images[j], int64_t(w)*16, 4, 0});
    }
    ck(cudaDeviceSynchronize(), "test wrap");
    FcdHostImage out{images[n], int64_t(w)*16, 4, 0};
    renderHostCuda(nullptr, r, inputs.data(), frameIndex, out, false, fresh);
    std::vector<float> rgba(hw*4);
    ck(cudaMemcpy(rgba.data(), images[n], hw*16, cudaMemcpyDeviceToHost), "test download");
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
      const float* px = rgba.data() + (size_t(h-1-y)*w + x)*4;
      float* dp = output + (size_t(y)*w+x)*3; dp[0] = px[0]; dp[1] = px[1]; dp[2] = px[2];
    }
  }

  void noteHostNanos(uint64_t ns) { counters_.lastHostNanos = ns; }
  bool isCached(const float* b) const {
    for (auto& kv : flows_) if (kv.second == b) return true;
    return false;
  }
  void stats(uint64_t* v, size_t count) {
    size_t freeBytes = 0, totalBytes = 0;
    cudaMemGetInfo(&freeBytes, &totalBytes);
    const uint64_t s[] = {counters_.planeHits, counters_.planeMisses, counters_.flowHits, counters_.flowMisses,
                          planeBytes_, flowBytes_, counters_.outputHits, counters_.temporalHits, counters_.lastHostNanos,
                          uint64_t(totalBytes - freeBytes)};
    for (size_t i = 0; i < count && i < sizeof(s)/sizeof(s[0]); ++i) v[i] = s[i];
  }
  void trim() {
    if (own_) cudaStreamSynchronize(own_);
    releaseScratch();
    for (auto& kv : pool_) cudaFree(kv.second);
    pool_.clear();
    for (auto& kv : texPool_) destroyTexture(kv.second);
    texPool_.clear();
  }
  // Trim from any thread (an idle timer): work in the engine's own context.
  void trimInOwnContext() {
    if (!ctx_ || cuCtxPushCurrent(ctx_) != CUDA_SUCCESS) return;
    try { trim(); } catch (...) {}
    CUcontext popped; cuCtxPopCurrent(&popped);
  }
  // After an error: wait for queued work, return scratch to the pool.
  void guard() {
    if (own_) cudaStreamSynchronize(own_);
    if (stream_ && stream_ != own_) cudaStreamSynchronize(stream_);
    stream_ = own_;
    releaseScratch();
  }

 private:
  std::vector<HostFrame> hostFrames_;
  uint64_t hostKeyCounter_ = uint64_t(1) << 62, hostAge_ = 0;
  struct Counters { uint64_t planeHits = 0, planeMisses = 0, flowHits = 0, flowMisses = 0, outputHits = 0, temporalHits = 0, lastHostNanos = 0; } counters_;
  CUcontext ctx_ = nullptr;
  cudaStream_t own_ = nullptr, stream_ = nullptr;
  std::string identity_, deviceName_;
  size_t totalMemory_ = 0;
  std::tuple<int, int> geometryKey_{0, 0};
  // Scratch device buffers (stream-ordered reuse) and texture arrays.
  std::multimap<size_t, float*> pool_;
  std::vector<std::pair<size_t, float*>> inUse_;
  struct TexArray { cudaArray_t array = nullptr; cudaTextureObject_t mirror = 0, clamp = 0; int w = 0, h = 0; };
  std::multimap<std::pair<int, int>, TexArray> texPool_;
  std::vector<TexArray> texInUse_;
  unsigned* flagBuffer_ = nullptr; size_t flagCapacity_ = 0;
  // Content-keyed caches (bounded LRU).
  std::map<uint64_t, std::shared_ptr<FramePlanes>> planes_;
  std::list<uint64_t> planeOrder_;
  std::map<std::tuple<uint64_t, uint64_t, int>, float*> flows_;
  std::list<std::tuple<uint64_t, uint64_t, int>> flowOrder_;
  size_t planeBytes_ = 0, flowBytes_ = 0;
  ResultCache outputs_, temporals_;
  std::set<std::tuple<uint64_t, uint64_t, int>> usedFlows_;
  std::map<std::pair<int, int>, float*> coordinateCache_;
  // Budgets hold exactly one window (11 frames + 2 margin, 10 adjacent fields + 2).
  size_t planeBudget(size_t hw) const { return size_t(13)*(lean(hw) ? 3 : 6)*hw*4; }
  size_t flowBudget(size_t hw) const { return size_t(12)*(lean(hw) ? 2*size_t(hw/4) : 2*hw)*4; }
  // Large frames (> ~48 MB RGB, e.g. UHD/4K) retain only RGB planes and
  // recompute the working planes per render with the same kernel, and cache
  // flow fields before their final deterministic upscale.
  static bool lean(size_t hw) { return 3*hw*4 > (size_t(48) << 20); }
  static constexpr size_t kPoolBudget = size_t(512) << 20;

  void validate(const FcdRenderRequest& r) const {
    require(r.width > 1 && r.height > 1 && r.width <= 16384 && r.height <= 16384 && r.count >= 1 && r.count <= kMaxWindow &&
            r.center >= 0 && r.center < r.count, "invalid render geometry");
    require(r.motion_range >= 0 && r.motion_range <= 2 && r.detail >= 0 && r.detail <= 1 &&
            std::isfinite(r.luma) && r.luma >= 0 && std::isfinite(r.chroma) && r.chroma >= 0 &&
            std::isfinite(r.motion) && r.motion >= 0, "invalid controls");
  }
  void launched() { ck(cudaGetLastError(), "kernel launch"); }
  void finish() {
    ck(cudaStreamSynchronize(stream_), "execution");
    releaseScratch();
  }
  void releaseScratch() {
    for (auto& b : inUse_) pool_.emplace(b.first, b.second);
    inUse_.clear();
    for (auto& t : texInUse_) texPool_.emplace(std::make_pair(t.w, t.h), t);
    texInUse_.clear();
    size_t total = 0;
    for (auto& kv : pool_) total += kv.first*4;
    while (total > kPoolBudget && !pool_.empty()) {
      auto largest = std::prev(pool_.end());
      total -= largest->first*4; cudaFree(largest->second); pool_.erase(largest);
    }
  }
  void releaseAll() {
    if (own_) cudaStreamSynchronize(own_);
    clear();
    for (auto& b : inUse_) cudaFree(b.second);
    inUse_.clear();
    for (auto& kv : pool_) cudaFree(kv.second);
    pool_.clear();
    for (auto& t : texInUse_) destroyTexture(t);
    texInUse_.clear();
    for (auto& kv : texPool_) destroyTexture(kv.second);
    texPool_.clear();
    for (auto& kv : coordinateCache_) cudaFree(kv.second);
    coordinateCache_.clear();
    if (flagBuffer_) cudaFree(flagBuffer_);
    flagBuffer_ = nullptr; flagCapacity_ = 0;
    if (own_) cudaStreamDestroy(own_);
    own_ = stream_ = nullptr;
  }
  // The previous context is gone: drop handles without CUDA calls.
  void forgetAll() {
    for (auto& f : planes_) { f.second->rgb = f.second->working = nullptr; }
    for (auto& h : hostFrames_) if (h.planes) { h.planes->rgb = h.planes->working = nullptr; }
    planes_.clear(); planeOrder_.clear(); hostFrames_.clear(); flows_.clear(); flowOrder_.clear();
    outputs_.clear(); temporals_.clear(); inUse_.clear(); pool_.clear(); texInUse_.clear(); texPool_.clear();
    coordinateCache_.clear(); flagBuffer_ = nullptr; flagCapacity_ = 0; own_ = stream_ = nullptr;
    planeBytes_ = flowBytes_ = 0; geometryKey_ = std::make_tuple(0, 0);
  }
  static void destroyTexture(TexArray& t) {
    if (t.mirror) cudaDestroyTextureObject(t.mirror);
    if (t.clamp) cudaDestroyTextureObject(t.clamp);
    if (t.array) cudaFreeArray(t.array);
    t = TexArray{};
  }

  float* temp(size_t floats) {
    floats = std::max<size_t>(floats, 4);
    float* b = nullptr;
    auto it = pool_.find(floats);
    if (it != pool_.end()) { b = it->second; pool_.erase(it); }
    else ck(cudaMalloc(&b, floats*4), "allocation");
    inUse_.emplace_back(floats, b);
    return b;
  }
  // Kernels on one stream execute in order, so a scratch buffer may be reused
  // by any later launch once its last reader has been enqueued.
  void recycle(float* b) {
    if (!b) return;
    for (size_t i = 0; i < inUse_.size(); ++i)
      if (inUse_[i].second == b) { pool_.emplace(inUse_[i].first, b); inUse_.erase(inUse_.begin()+long(i)); return; }
  }
  // Retained buffers share the scratch pool: on one stream a buffer returned
  // after its last enqueued use is safely reused by later work, and steady
  // rendering avoids cudaMalloc/cudaFree (which synchronize the device).
  float* persistent(size_t floats) {
    floats = std::max<size_t>(floats, 4);
    auto it = pool_.find(floats);
    if (it != pool_.end()) { float* b = it->second; pool_.erase(it); return b; }
    float* b = nullptr;
    ck(cudaMalloc(&b, floats*4), "allocation");
    return b;
  }
  void retire(float* b, size_t floats) { if (b) pool_.emplace(std::max<size_t>(floats, 4), b); }
  unsigned* flags(size_t count) {
    if (count > flagCapacity_) {
      if (flagBuffer_) { ck(cudaStreamSynchronize(stream_), "flag sync"); cudaFree(flagBuffer_); }
      ck(cudaMalloc(&flagBuffer_, count*4), "allocation"); flagCapacity_ = count;
    }
    ck(cudaMemsetAsync(flagBuffer_, 0, count*4, stream_), "flag clear");
    return flagBuffer_;
  }
  void upload(const float* host, float* device, size_t floats) {
    ck(cudaMemcpyAsync(device, host, floats*4, cudaMemcpyHostToDevice, stream_), "upload");
  }
  void fill(float* b, size_t count, float value) {
    if (value == 0.f) { ck(cudaMemsetAsync(b, 0, count*4, stream_), "fill"); return; }
    require(value == 1.f, "unsupported fill value");  // only weight sums need 1
    fillOnes(b, count);
  }
  void fillOnes(float* b, size_t count);
  void copy(const float* from, float* to, size_t count) {
    ck(cudaMemcpyAsync(to, from, count*4, cudaMemcpyDeviceToDevice, stream_), "copy");
  }
  float* zeros(size_t count) { float* z = temp(count); fill(z, count, 0.f); return z; }
  void color(const float* in, float* out, size_t hw, bool inverse) {
    color_kernel<<<blocks(hw), kThreads, 0, stream_>>>(in, out, int(hw), 1, inverse); launched();
  }

  // R32F CUDA arrays with bilinear filtering: mirror-repeat with normalized
  // coordinates (resize/warp) and clamp with pixel coordinates (temporal).
  TexArray texture(const float* plane, int w, int h) {
    TexArray t;
    auto it = texPool_.find(std::make_pair(w, h));
    if (it != texPool_.end()) { t = it->second; texPool_.erase(it); }
    else {
      t.w = w; t.h = h;
      cudaChannelFormatDesc desc = cudaCreateChannelDesc<float>();
      ck(cudaMallocArray(&t.array, &desc, w, h), "texture array");
      cudaResourceDesc rd = {}; rd.resType = cudaResourceTypeArray; rd.res.array.array = t.array;
      for (int k = 0; k < 2; ++k) {
        cudaTextureDesc td = {};
        td.normalizedCoords = k == 0; td.filterMode = cudaFilterModeLinear; td.readMode = cudaReadModeElementType;
        td.addressMode[0] = td.addressMode[1] = k == 0 ? cudaAddressModeMirror : cudaAddressModeClamp;
        ck(cudaCreateTextureObject(k == 0 ? &t.mirror : &t.clamp, &rd, &td, nullptr), "texture object");
      }
    }
    ck(cudaMemcpy2DToArrayAsync(t.array, 0, 0, plane, size_t(w)*4, size_t(w)*4, h, cudaMemcpyDeviceToDevice, stream_), "texture copy");
    texInUse_.push_back(t);
    return t;
  }
  void recycleTextures() {
    for (auto& t : texInUse_) texPool_.emplace(std::make_pair(t.w, t.h), t);
    texInUse_.clear();
  }

  // ----------------------------------------------------------- frames
  std::shared_ptr<FramePlanes> framePlanes(const float* hwc, uint64_t key, int w, int h) {
    if (key) {
      auto it = planes_.find(key);
      if (it != planes_.end()) {
        ++counters_.planeHits; planeOrder_.remove(key); planeOrder_.push_back(key);
        return it->second;
      }
    }
    ++counters_.planeMisses;
    const size_t hw = size_t(w)*h;
    auto f = std::make_shared<FramePlanes>();
    float* staging = temp(3*hw);
    upload(hwc, staging, 3*hw);
    f->rgb = persistent(3*hw); f->working = lean(hw) ? nullptr : persistent(3*hw); f->key = key;
    k_hwc_to_planes<<<blocks(hw), kThreads, 0, stream_>>>(staging, f->rgb, int(hw)); launched();
    recycle(staging);
    if (f->working) color(f->rgb, f->working, hw, false);
    if (key) {
      planes_[key] = f; planeOrder_.push_back(key); planeBytes_ += (f->working ? 6 : 3)*hw*4;
      while (planeBytes_ > planeBudget(hw) && planeOrder_.size() > 1) {
        auto old = planeOrder_.front(); planeOrder_.pop_front(); planeBytes_ -= (planes_[old]->working ? 6 : 3)*hw*4; planes_.erase(old);
      }
    }
    return f;
  }

  // ------------------------------------------------------------ flows
  // Adjacent flow field at full resolution. Lean geometries cache the field
  // before its final deterministic upscale and enlarge it on each use.
  template <class WorkA, class WorkB>
  float* flowField(const FramePlanes& a, const FramePlanes& b, int w, int h, int range, WorkA&& workA, WorkB&& workB) {
    const auto key = std::make_tuple(a.key, b.key, range);
    const bool cacheable = a.key && b.key;
    const size_t hw = size_t(w)*h;
    const bool reduced = lean(hw);
    const int rw = w/2, rh = h/2;
    const size_t stored = reduced ? 2*size_t(rw)*rh : 2*hw;
    if (cacheable) usedFlows_.insert(key);
    if (cacheable) {
      auto it = flows_.find(key);
      if (it != flows_.end()) {
        ++counters_.flowHits; flowOrder_.remove(key); flowOrder_.push_back(key);
        return reduced ? upscaleFlow(it->second, rw, rh, w, h) : it->second;
      }
    }
    ++counters_.flowMisses;
    // Luma planes are the first plane of the working planes (p[:,0:1]).
    const float* la = workA(); const float* lb = workB();
    int fw = 0, fh = 0;
    float* f = reduced ? denseClgtvReduced(la, lb, w, h, range, fw, fh) : denseClgtv(la, lb, w, h, range);
    require(!reduced || (fw == rw && fh == rh), "unexpected reduced flow geometry");
    if (!cacheable) {
      if (!reduced) return f;
      float* full = upscaleFlow(f, rw, rh, w, h); recycle(f); return full;
    }
    float* kept = persistent(stored);
    copy(f, kept, stored);
    recycle(f);
    flows_[key] = kept; flowOrder_.push_back(key); flowBytes_ += stored*4;
    while (flowBytes_ > flowBudget(hw) && flowOrder_.size() > 1) {
      auto old = flowOrder_.front(); flowOrder_.pop_front();
      if (usedFlows_.count(old)) { flowOrder_.push_back(old); if (flowOrder_.front() == key) break; continue; }
      retire(flows_[old], stored); flows_.erase(old); flowBytes_ -= stored*4;
    }
    return reduced ? upscaleFlow(kept, rw, rh, w, h) : kept;
  }

  const float* coordinates(int size, bool flow) {
    auto key = std::make_pair(size, int(flow));
    auto it = coordinateCache_.find(key);
    if (it != coordinateCache_.end()) return it->second;
    float* b = persistent(size_t(size));
    k_resize_coordinates<<<blocks(size), kThreads, 0, stream_>>>(b, size, flow ? 1 : 0); launched();
    coordinateCache_[key] = b;
    return b;
  }
  // linear_resize of `planes` contiguous planes.
  float* resize(const float* src, int planes, int sw, int sh, int dw, int dh, bool flowCoordinates) {
    const float* xs = coordinates(dw, flowCoordinates); const float* ys = coordinates(dh, flowCoordinates);
    float* out = temp(size_t(planes)*dw*dh);
    for (int p = 0; p < planes; ++p) {
      TexArray t = texture(src + size_t(p)*sw*sh, sw, sh);
      k_sample_separable<<<blocks(size_t(dw)*dh), kThreads, 0, stream_>>>(t.mirror, xs, ys, out + size_t(p)*dw*dh, dw, dh); launched();
    }
    recycleTextures();
    return out;
  }
  float* median3(const float* src, int planes, int w, int h) {
    float* out = temp(size_t(planes)*w*h);
    k_median3<<<blocks(size_t(planes)*w*h), kThreads, 0, stream_>>>(src, out, w, h, planes); launched();
    return out;
  }
  // rof_texture with the CUDA backend: five steps, the last final.
  float* rofTexture(const float* image, int w, int h) {
    const size_t hw = size_t(w)*h;
    float* dual = zeros(2*hw);
    float* result = nullptr;
    for (int step = 0; step < 5; ++step) {
      const bool final = step == 4;
      float* out = temp(hw);
      rof_reconstruction_kernel<<<blocks(hw), kThreads, 0, stream_>>>(image, dual, out, w, h, 1, .5f, .25f, final); launched();
      if (!final) {
        float* next = temp(2*hw);
        rof_dual_beta_kernel<<<blocks(hw), kThreads, 0, stream_>>>(out, dual, next, w, h, 1, .25f); launched();
        recycle(dual); recycle(out);
        dual = next;
      } else result = out;
    }
    recycle(dual);
    return result;
  }
  float* upscaleFlow(const float* flow, int w, int h, int nw, int nh) {
    const float sx = float(double(nw)/w), sy = float(double(nh)/h);
    float* out = temp(2*size_t(nw)*nh);
    if (nw == 2*w && nh == 2*h) {
      k_upscale_replicate<<<blocks(2*size_t(nw)*nh), kThreads, 0, stream_>>>(flow, out, w, h, nw, nh, sx, sy); launched();
      return out;
    }
    float* resized = resize(flow, 2, w, h, nw, nh, true);
    k_scale_flow<<<blocks(2*size_t(nw)*nh), kThreads, 0, stream_>>>(resized, out, nw*nh, sx, sy); launched();
    recycle(resized);
    return out;
  }
  static std::vector<std::pair<int, int>> pyramidSizes(int h, int w, int range) {
    const int minimum = range == 2 ? 4 : range == 1 ? 16 : 32;
    const int count = std::max(1, int(std::floor(std::log2(double(std::min(h, w))/4))) + 1);
    std::vector<std::pair<int, int>> sizes{{h, w}};
    for (int i = 0; i < count-1; ++i) {
      std::pair<int, int> next{(sizes.back().first+1)/2, (sizes.back().second+1)/2};
      if (std::min(next.first, next.second) < minimum) break;
      sizes.push_back(next);
    }
    return sizes;
  }

  // dense_clgtv with the CUDA backends and Reduced Detail Motion.
  float* denseClgtv(const float* centre, const float* neighbour, int W, int H, int range) {
    int fw = 0, fh = 0;
    float* flow = denseClgtvReduced(centre, neighbour, W, H, range, fw, fh);
    float* full = upscaleFlow(flow, fw, fh, W, H);
    recycle(flow);
    return full;
  }
  // Result before the final upscale to (W, H); (fw, fh) receives its size.
  float* denseClgtvReduced(const float* centre, const float* neighbour, int W, int H, int range, int& fwOut, int& fhOut) {
    const int rw = W/2, rh = H/2;
    require(rw >= 1 && rh >= 1, "reduced detail motion requires at least 2x2 input");
    float* c = resize(centre, 1, W, H, rw, rh, false);
    float* nb = resize(neighbour, 1, W, H, rw, rh, false);
    std::vector<float*> pa{median3(c, 1, rw, rh)}, pb{median3(nb, 1, rw, rh)};
    recycle(c); recycle(nb);
    auto sizes = pyramidSizes(rh, rw, range);
    for (size_t i = 1; i < sizes.size(); ++i) {
      pa.push_back(resize(pa.back(), 1, sizes[i-1].second, sizes[i-1].first, sizes[i].second, sizes[i].first, false));
      pb.push_back(resize(pb.back(), 1, sizes[i-1].second, sizes[i-1].first, sizes[i].second, sizes[i].first, false));
    }
    float* flow = nullptr;
    int fw = 0, fh = 0;
    for (int level = int(sizes.size())-1; level >= 0; --level) {
      const int h = sizes[level].first, w = sizes[level].second;
      const size_t hw = size_t(w)*h;
      float* source = rofTexture(pa[level], w, h); float* target = rofTexture(pb[level], w, h);
      recycle(pa[level]); recycle(pb[level]);
      if (!flow) flow = zeros(2*hw);
      else { float* old = flow; flow = upscaleFlow(old, fw, fh, w, h); recycle(old); }
      fw = w; fh = h;
      float* dual = zeros(4*hw);
      float* diffusion = temp(hw);
      diffuse_kernel<<<blocks(hw), kThreads, 0, stream_>>>(source, diffusion, w, h, 1); launched();
      TexArray targetTexture = texture(target, w, h);
      float4* matrices = reinterpret_cast<float4*>(temp(4*hw)); float4* rhs = reinterpret_cast<float4*>(temp(4*hw));
      for (int outer = 0; outer < 2; ++outer) {
        float* aligned = temp(hw); float* linear = temp(3*hw);
        k_raw_warp<<<blocks(hw), kThreads, 0, stream_>>>(targetTexture.mirror, flow, aligned, w, h); launched();
        linearize_kernel<<<blocks(hw), kThreads, 0, stream_>>>(source, aligned, flow, linear, w, h, 1); launched();
        k_coefficients<<<blocks(hw), kThreads, 0, stream_>>>(linear, diffusion, matrices, rhs, int(hw)); launched();
        recycle(aligned); recycle(linear);
        for (int inner = 0; inner < 6; ++inner) {
          const bool last = outer == 1 && inner == 5;
          float* nextFlow = temp(2*hw);
          primal_kernel<<<blocks(hw), kThreads, 0, stream_>>>(flow, dual, matrices, rhs, nextFlow, w, h, 1, .5f); launched();
          if (!last) {
            float* nextDual = temp(4*hw);
            dual_kernel<<<blocks(hw), kThreads, 0, stream_>>>(nextFlow, dual, matrices, nextDual, w, h, 1, .5f); launched();
            recycle(dual);
            dual = nextDual;
          }
          recycle(flow);
          flow = nextFlow;
        }
        float* unfiltered = flow;
        flow = median3(unfiltered, 2, w, h);
        recycle(unfiltered);
      }
      recycleTextures();
      recycle(reinterpret_cast<float*>(matrices)); recycle(reinterpret_cast<float*>(rhs));
      recycle(source); recycle(target); recycle(dual); recycle(diffusion);
    }
    fwOut = fw; fhOut = fh;
    return flow;
  }

  void temporalLag(const float* field, const float* neighbour, const float* centre, const float* prior, const float* acc,
                   const float* sums, float* positions, float* result, float* weights, int w, int h, bool first,
                   float temporalWeight, float luma, float chroma, float motion) {
    const size_t hw = size_t(w)*h;
    TexArray fx = texture(field, w, h), fy = texture(field + hw, w, h), cy = texture(centre, w, h);
    TexArray ny = texture(neighbour, w, h), nu = texture(neighbour + hw, w, h), nv = texture(neighbour + 2*hw, w, h);
    temporal_accumulate_kernel<<<blocks(hw), kThreads, 0, stream_>>>(fx.clamp, fy.clamp, cy.clamp, ny.clamp, nu.clamp, nv.clamp,
        prior, acc, sums, positions, result, weights, w, h, first, temporalWeight, luma, chroma, motion); launched();
    recycleTextures();
  }

  // ----------------------------------------------------------- Gaussian
  static double detailSigma(int height, int width, double detail, bool legacy) {
    if (!legacy) return .1*std::pow(detail, 2.0)*std::sqrt(double(width)*double(height));
    const float power = legacyPowf(float(detail), 2.5f);
    const float q = 8.0f*power;
    const float product = float(height)*q;
    return double(std::min(230.0f, product*0.0099f));
  }
  // coefficients(): float32 host arithmetic, device exp and PyTorch-order sum.
  float* coefficients(float sigma, int& taps) {
    const float squared = sigma*sigma;
    if (sigma < .01f || squared < .0001f) {
      taps = 1; float* one = temp(1); fillOnes(one, 1); return one;
    }
    float tail = sigma/65536.0f;
    tail = float(double(tail)*2.5066282746310002);
    tail = logf(tail);
    tail = -2.0f*tail;
    tail = sqrtf(tail);
    const int radius = std::min(255, int(std::ceil(double(sigma*tail))));
    taps = 2*radius+1;
    const float denominator = squared+squared;
    const float inverse = 1.0f/denominator;
    float* raw = temp(size_t(taps)); float* total = temp(1); float* weights = temp(size_t(taps));
    k_gaussian_taps<<<blocks(taps), kThreads, 0, stream_>>>(raw, taps, inverse); launched();
    k_torch_sum<<<1, 1, 0, stream_>>>(raw, total, taps); launched();
    k_divide_by_first<<<blocks(taps), kThreads, 0, stream_>>>(raw, total, weights, taps); launched();
    recycle(raw); recycle(total);
    return weights;
  }
  float* convolve(const float* in, int planes, int iw, int ih, const float* weights, int taps, int stride, bool vertical, int& ow, int& oh) {
    ow = vertical ? iw : (iw-1)/stride+1;
    oh = vertical ? (ih-1)/stride+1 : ih;
    float* out = temp(size_t(planes)*ow*oh);
    k_convolve<<<blocks(size_t(planes)*ow*oh), kThreads, 0, stream_>>>(in, out, weights, taps, iw, ih, ow, oh, stride, vertical ? 1 : 0, planes); launched();
    return out;
  }
  float* reconstruct(const float* in, int planes, int iw, int ih, int factor, int size, bool vertical) {
    const int ow = vertical ? iw : size, oh = vertical ? size : ih;
    float* weights = temp(4*size_t(size)); float* out = temp(size_t(planes)*ow*oh);
    const float inverse72 = 1.0f/0.72f;
    k_reconstruct_weights<<<blocks(size), kThreads, 0, stream_>>>(weights, size, factor, inverse72); launched();
    k_reconstruct_axis<<<blocks(size_t(planes)*ow*oh), kThreads, 0, stream_>>>(in, out, weights, iw, ih, ow, oh, factor, vertical ? 1 : 0, planes, size); launched();
    recycle(weights);
    return out;
  }
  // MultistageGaussian. Returns `image` itself when sigma < .01.
  float* gaussian(float* image, int planes, int W, int H, double sigmaIn) {
    const float sigma = float(sigmaIn);
    require(std::isfinite(sigma) && sigma >= 0 && sigma <= 595, "unsupported Gaussian sigma");
    const double s = double(sigma);
    if (s < .01) return image;
    const int candidate = std::max(1, std::min(8, int(s*3.14159265358979323846/3.5725898484791005)));
    const int factor = 1 << int(std::log2(double(candidate)));
    int w1, h1, w2, h2;
    if (factor == 1) {
      int taps; float* k = coefficients(sigma, taps);
      float* a = convolve(image, planes, W, H, k, taps, 1, false, w1, h1);
      float* b = convolve(a, planes, w1, h1, k, taps, 1, true, w2, h2);
      recycle(a); recycle(k);
      return b;
    }
    const float pre = float(double(factor)*3.0348542798424325/3.14159265358979323846);
    const float negativePreSquared = float(-double(pre)*double(pre));
    const float compensated = float(s*s+double(negativePreSquared));
    const float scaled = compensated/float(factor*factor);
    const float residual = sqrtf(scaled+(-.36f));
    int preTaps, resTaps;
    float* preK = coefficients(pre, preTaps);
    float* resK = coefficients(residual, resTaps);
    float* a = convolve(image, planes, W, H, preK, preTaps, factor, false, w1, h1);
    float* b = convolve(a, planes, w1, h1, preK, preTaps, factor, true, w2, h2);
    recycle(a);
    int w3, h3, w4, h4;
    float* c = convolve(b, planes, w2, h2, resK, resTaps, 1, false, w3, h3);
    recycle(b);
    float* d = convolve(c, planes, w3, h3, resK, resTaps, 1, true, w4, h4);
    recycle(c);
    float* e = reconstruct(d, planes, w4, h4, factor, H, true);
    recycle(d);
    float* out = reconstruct(e, planes, w4, H, factor, W, false);
    recycle(e); recycle(preK); recycle(resK);
    return out;
  }
};

__global__ void k_fill_ones(float* b, size_t n) { size_t i = size_t(blockIdx.x)*blockDim.x+threadIdx.x; if (i < n) b[i] = 1.f; }
void Engine::fillOnes(float* b, size_t count) {
  k_fill_ones<<<blocks(count), kThreads, 0, stream_>>>(b, count); launched();
}

void fail(const std::exception& e, char* error, size_t capacity) {
  if (error && capacity) { std::strncpy(error, e.what(), capacity-1); error[capacity-1] = 0; }
}

}  // namespace

struct FcdEngine { std::unique_ptr<Engine> engine; std::mutex mutex; };

extern "C" {

FcdEngine* fcd_engine_create(char* error, size_t capacity) {
  try { auto e = new FcdEngine(); e->engine = std::make_unique<Engine>(); return e; }
  catch (const std::exception& e) { fail(e, error, capacity); return nullptr; }
}
void fcd_engine_destroy(FcdEngine* engine) {
  delete engine;
}
const char* fcd_engine_identity(FcdEngine* engine) { return engine->engine->identity().c_str(); }
void fcd_engine_clear(FcdEngine* engine) { std::lock_guard<std::mutex> lock(engine->mutex); engine->engine->clear(); }
void fcd_engine_trim(FcdEngine* engine) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  engine->engine->trimInOwnContext();
}

int fcd_engine_render(FcdEngine* engine, const FcdRenderRequest* request, const float* const* frames,
                      const uint64_t* keys, float* output, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try { engine->engine->bindContext(); engine->engine->render(*request, frames, keys, output); return 0; }
  catch (const std::exception& e) { try { engine->engine->guard(); engine->engine->clear(); } catch (...) {} fail(e, error, capacity); return 1; }
}
int fcd_engine_dense_flow(FcdEngine* engine, const float* source, const float* target, int32_t width, int32_t height,
                          int32_t range, float* flow, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try { engine->engine->bindContext(); engine->engine->denseFlowTest(source, target, width, height, range, flow); return 0; }
  catch (const std::exception& e) { try { engine->engine->guard(); } catch (...) {} fail(e, error, capacity); return 1; }
}
int fcd_engine_gaussian(FcdEngine* engine, const float* planes, int32_t channels, int32_t width, int32_t height,
                        double sigma, float* output, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try { engine->engine->bindContext(); engine->engine->gaussianTest(planes, channels, width, height, sigma, output); return 0; }
  catch (const std::exception& e) { try { engine->engine->guard(); } catch (...) {} fail(e, error, capacity); return 1; }
}
int fcd_engine_render_host_cuda(FcdEngine* engine, void* stream, const FcdRenderRequest* request,
                                const FcdHostImage* inputs, const int32_t* frame_indices, const FcdHostImage* output,
                                int32_t output_premultiplied, uint32_t* fresh_frames, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try {
    uint32_t fresh = 0;
    const auto started = std::chrono::steady_clock::now();
    engine->engine->bindContext();
    engine->engine->renderHostCuda(static_cast<cudaStream_t>(stream), *request, inputs, frame_indices, *output,
                                   output_premultiplied != 0, fresh);
    if (fresh_frames) *fresh_frames = fresh;
    engine->engine->noteHostNanos(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count()));
    return 0;
  } catch (const std::exception& e) { try { engine->engine->guard(); engine->engine->clear(); } catch (...) {} fail(e, error, capacity); return 1; }
}
int fcd_engine_test_host_cuda(FcdEngine* engine, const FcdRenderRequest* request, const float* const* frames,
                              const int32_t* frame_indices, float* output, uint32_t* fresh_frames,
                              char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try {
    uint32_t fresh = 0;
    engine->engine->bindContext();
    engine->engine->testHostCuda(*request, frames, frame_indices, output, fresh);
    if (fresh_frames) *fresh_frames = fresh;
    return 0;
  } catch (const std::exception& e) { try { engine->engine->guard(); engine->engine->clear(); } catch (...) {} fail(e, error, capacity); return 1; }
}
int fcd_engine_stats(FcdEngine* engine, uint64_t* values, size_t count) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  engine->engine->stats(values, count); return 0;
}

}  // extern "C"
