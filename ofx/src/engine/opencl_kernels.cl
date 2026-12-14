// Fabiocolor Deflicker OpenCL engine kernels.
// Kernel-for-kernel translation of cuda_engine.cu (the flow stages and the
// tensor elementwise operations between them). Products are never
// contracted into FMAs unless the reference does so explicitly.
//
// The CUDA flow stages use approximate PTX instructions on NVIDIA. Their
// OpenCL equivalents are selected at build time for each vendor:
//   FCD_APPROX_DIV  0: IEEE division  1: native_divide
//   FCD_APPROX_SQRT 0: IEEE sqrt      1: native_sqrt
//   FCD_APPROX_EXP2 0: exp2           1: native_exp2
// The PyTorch divisions between those stages are IEEE in the CUDA reference;
// FCD_TORCH_DIV 1 makes them native_divide too.
// FCD_CONTRACT 1 leaves OpenCL's default contraction (a*b+c may fuse).
#ifndef FCD_CONTRACT
#pragma OPENCL FP_CONTRACT OFF
#endif
#ifndef FCD_APPROX_DIV
#define FCD_APPROX_DIV 0
#endif
#ifndef FCD_APPROX_SQRT
#define FCD_APPROX_SQRT 0
#endif
#ifndef FCD_APPROX_EXP2
#define FCD_APPROX_EXP2 0
#endif

inline float fcd_div(float a, float b) {
#if FCD_APPROX_DIV
  return native_divide(a, b);
#else
  return a / b;
#endif
}
// Per-kernel override of the operators.cu division (default FCD_APPROX_DIV).
#define FCD_DIVK(sel, a, b) ((sel) ? native_divide((a), (b)) : (a) / (b))
#define FCD_SITE(name) FCD_DIV_##name
#ifndef FCD_DIV_ROF
#define FCD_DIV_ROF FCD_APPROX_DIV
#endif
#ifndef FCD_DIV_LIN
#define FCD_DIV_LIN FCD_APPROX_DIV
#endif
#ifndef FCD_DIV_PRIMAL
#define FCD_DIV_PRIMAL FCD_APPROX_DIV
#endif
#ifndef FCD_DIV_DUAL
#define FCD_DIV_DUAL FCD_APPROX_DIV
#endif
#ifndef FCD_DIV_TEMP
#define FCD_DIV_TEMP FCD_APPROX_DIV
#endif
#ifndef FCD_DIV_WARP
#define FCD_DIV_WARP FCD_APPROX_DIV
#endif
#ifndef FCD_DIV_COORD
#define FCD_DIV_COORD FCD_APPROX_DIV
#endif
#ifndef FCD_TORCH_DIV
#define FCD_TORCH_DIV 0
#endif
inline float fcd_tdiv(float a, float b) {
#if FCD_TORCH_DIV
  return native_divide(a, b);
#else
  return a / b;
#endif
}
inline float fcd_sqrt(float a) {
#if FCD_APPROX_SQRT
  return native_sqrt(a);
#else
  return sqrt(a);
#endif
}
inline float fcd_exp2(float a) {
#if FCD_APPROX_EXP2
  return native_exp2(a);
#else
  return exp2(a);
#endif
}

// Bilinear sampling. FCD_SOFT_SAMPLER 0 uses the device's filtering hardware;
// 1 and 2 filter in software with weights quantized to 8 fractional bits as
// CUDA texture units do (1: round to nearest, 2: truncate), 3 with unquantized
// weights, from texels read with nearest filtering.
#ifndef FCD_SOFT_SAMPLER
#define FCD_SOFT_SAMPLER 0
#endif
#define FCD_MIRROR 0
#define FCD_CLAMP 1
#if FCD_SOFT_SAMPLER
__constant sampler_t kTexel = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_NONE | CLK_FILTER_NEAREST;
inline int texel_index(int i, int n, int mode) {
  if (mode == FCD_CLAMP) return clamp(i, 0, n-1);
  int r = i % (2*n); if (r < 0) r += 2*n; return min(r, 2*n-1-r);
}
inline float quantize_weight(float a) {
#if FCD_SOFT_SAMPLER == 1
  return rint(a*256.f)*(1.f/256.f);
#elif FCD_SOFT_SAMPLER == 2
  return floor(a*256.f)*(1.f/256.f);
#else
  return a;
#endif
}
inline float tex(read_only image2d_t t, int mode, float x, float y) {
  const int w = get_image_width(t), h = get_image_height(t);
  const float u = (mode == FCD_MIRROR ? x*(float)w : x) - .5f, v = (mode == FCD_MIRROR ? y*(float)h : y) - .5f;
  const float fu = floor(u), fv = floor(v);
  const float a = quantize_weight(u - fu), b = quantize_weight(v - fv);
  const int i0 = (int)fu, j0 = (int)fv;
  const int x0 = texel_index(i0, w, mode), x1 = texel_index(i0+1, w, mode);
  const int y0 = texel_index(j0, h, mode), y1 = texel_index(j0+1, h, mode);
  const float t00 = read_imagef(t, kTexel, (int2)(x0, y0)).x, t10 = read_imagef(t, kTexel, (int2)(x1, y0)).x;
  const float t01 = read_imagef(t, kTexel, (int2)(x0, y1)).x, t11 = read_imagef(t, kTexel, (int2)(x1, y1)).x;
  return (1.f-a)*(1.f-b)*t00 + a*(1.f-b)*t10 + (1.f-a)*b*t01 + a*b*t11;
}
#define kMirror FCD_MIRROR
#define kClamp FCD_CLAMP
#else
__constant sampler_t kMirrorSampler = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_MIRRORED_REPEAT | CLK_FILTER_LINEAR;
#ifndef FCD_CLAMP_NORMALIZED
#define FCD_CLAMP_NORMALIZED 0
#endif
#if FCD_CLAMP_NORMALIZED
// Pixel-coordinate (clamp) lookups through a normalized sampler: 1 divides
// by the size, 2 multiplies by its reciprocal.
__constant sampler_t kClampSampler = CLK_NORMALIZED_COORDS_TRUE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
#define kMirror 1
#define kClamp 0
inline float tex(read_only image2d_t t, int mirror, float x, float y) {
  if (mirror) return read_imagef(t, kMirrorSampler, (float2)(x, y)).x;
  const float w = (float)get_image_width(t), h = (float)get_image_height(t);
#if FCD_CLAMP_NORMALIZED == 1
  return read_imagef(t, kClampSampler, (float2)(x / w, y / h)).x;
#else
  return read_imagef(t, kClampSampler, (float2)(x * (1.f / w), y * (1.f / h))).x;
#endif
}
#else
#define kMirror kMirrorSampler
__constant sampler_t kClamp = CLK_NORMALIZED_COORDS_FALSE | CLK_ADDRESS_CLAMP_TO_EDGE | CLK_FILTER_LINEAR;
inline float tex(read_only image2d_t t, sampler_t s, float x, float y) { return read_imagef(t, s, (float2)(x, y)).x; }
#endif
#endif

#define FCD_INDEX const int i = (int)get_global_id(0)

// ------------------------------------------------------------- operators.cu
// operators.cu writes these as plain expressions and nvcc --fmad=true contracts
// them; the FMAs below are nvcc's contraction (PTX for sm_86, CUDA 13.0).
__kernel void color_kernel(__global const float* a, __global float* out, int n, int inverse) {
  FCD_INDEX; if (i >= n) return;
  const float x = a[i], y = a[i+n], z = a[i+2*n];
  if (!inverse) {
    out[i] = fma(z, .072200f, fma(x, .212600f, y*.715200f));
    out[i+n] = fma(z, .511415f, fma(y, -.394228f, x*(-.117188f)));
    out[i+2*n] = fma(z, -.046894f, fma(x, .511416f, y*(-.464522f)));
  } else {
    out[i] = fma(z, 1.539648f, x - y*0.0f);
    out[i+n] = fma(z, -.457675f, fma(y, -.183143f, x));
    out[i+2*n] = fma(z, 0.0f, fma(y, 1.814180f, x));
  }
}
__kernel void rof_reconstruction_kernel(__global const float* image, __global const float* dual, __global float* out,
                                        int w, int h, float alpha, float beta, int final_) {
  const int n = w*h; FCD_INDEX; if (i >= n) return;
  const int x = i % w, y = i / w;
  const float dx = dual[i] - dual[i - (x > 0 ? 1 : 0)];
  const float dy = dual[i+n] - dual[i+n - (y > 0 ? w : 0)];
  const float z = fma(dx + dy, beta, image[i]);
  out[i] = final_ ? image[i] - z*alpha : z;
}
__kernel void rof_dual_beta_kernel(__global const float* image, __global const float* old, __global float* out,
                                   int w, int h, float beta) {
  const int n = w*h; FCD_INDEX; if (i >= n) return;
  const int x = i % w, y = i / w;
  const float dx = image[i + (x+1 < w ? 1 : 0)] - image[i];
  const float dy = image[i + (y+1 < h ? w : 0)] - image[i];
  const float norm = fcd_sqrt(fma(dx, dx, dy*dy));
  const float step = FCD_DIVK(FCD_DIV_ROF, .25f, beta), den = fma(step, norm, 1.f);
  out[i] = FCD_DIVK(FCD_DIV_ROF, fma(step, dx, old[i]), den);
  out[i+n] = FCD_DIVK(FCD_DIV_ROF, fma(step, dy, old[i+n]), den);
}
inline float fcd_diffusion_weight(float dx, float dy) {
  const uint ux = as_uint(fabs(dx)), uy = as_uint(fabs(dy));
  const uint lo = min(ux, uy), hi = max(ux, uy), exponent = hi & 0xfe000000u;
  const float scale = as_float(0x7e800000u - exponent);
  const float scaled_low = as_float(lo)*scale, large = as_float(hi)*scale;
  const float square = fma(large, large, scaled_low*scaled_low);
  float norm = fcd_sqrt(square)*as_float(exponent | 0x00800000u);
  if (lo == 0u) norm = as_float(hi);
  const float exponent2 = lo == 0x7f800000u ? as_float(0xff800000u) : norm*as_float(0xbfb8aa3bu);
  return fmax(as_float(0x358637bdu), fcd_exp2(exponent2));
}
inline int mirror_index(int i, int n) { int r = i % (2*n); if (r < 0) r += 2*n; return min(r, 2*n-1-r); }
inline float fetch(__global const float* a, int x, int y, int w, int h) { return a[mirror_index(y, h)*w + mirror_index(x, w)]; }
__kernel void linearize_kernel(__global const float* source, __global const float* warped, __global const float* flow,
                               __global float* out, int w, int h) {
  const int n = w*h; FCD_INDEX; if (i >= n) return;
  const int x = i % w, y = i / w;
  __global const float* a = warped;
  float dx = fetch(a, x-2, y, w, h); dx = dx - fetch(a, x-1, y, w, h)*8.0f; dx = fma(fetch(a, x+1, y, w, h), 8.0f, dx); dx = dx - fetch(a, x+2, y, w, h); dx = FCD_DIVK(FCD_DIV_LIN, dx, 12.0f);
  float dy = fetch(a, x, y-2, w, h); dy = dy - fetch(a, x, y-1, w, h)*8.0f; dy = fma(fetch(a, x, y+1, w, h), 8.0f, dy); dy = dy - fetch(a, x, y+2, w, h); dy = FCD_DIVK(FCD_DIV_LIN, dy, 12.0f);
  out[i] = dx; out[i+n] = dy;
  out[i+2*n] = ((warped[i] - dx*flow[i]) - dy*flow[i+n]) - source[i];
}
__kernel void diffuse_kernel(__global const float* source, __global float* out, int w, int h) {
  const int n = w*h; FCD_INDEX; if (i >= n) return;
  const int x = i % w, y = i / w;
  const float dx = fetch(source, x+1, y, w, h) - fetch(source, x-1, y, w, h);
  const float dy = fetch(source, x, y+1, w, h) - fetch(source, x, y-1, w, h);
  out[i] = fcd_diffusion_weight(dx, dy);
}
__kernel void primal_kernel(__global const float* flow, __global const float* dual, __global const float4* a,
                            __global const float4* rhs, __global float* out, int w, int h, float theta) {
  const int n = w*h; FCD_INDEX; if (i >= n) return;
  const int x = i % w, y = i / w, p = i;
  const float4 m = a[i], r = rhs[i];
  const float fx = flow[i] - r.x, fy = flow[i+n] - r.y;
  const float determinant = m.x*m.y - m.z*m.z, nx = fx*m.y - fy*m.z, ny = fy*m.x - fx*m.z;
  float sx = 0.f, sy = 0.f;
  if (fabs(determinant) >= 1e-7f) { sx = FCD_DIVK(FCD_DIV_PRIMAL, nx, determinant); sy = FCD_DIVK(FCD_DIV_PRIMAL, ny, determinant); }
  const int left = x == 0 ? p : p-1, above = y == 0 ? p : p-w;
  const float divx = (dual[p] - dual[left]) + (dual[p+n] - dual[above+n]);
  const float divy = (dual[p+2*n] - dual[left+2*n]) + (dual[p+3*n] - dual[above+3*n]);
  const float qx = fma(divx, theta, sx) + (float)x, qy = fma(divy, theta, sy) + (float)y;
  const float lx = (float)w + -1.f, ly = (float)h + -1.f;
  out[i] = fmin(fmax(-lx, qx), lx) - (float)x;
  out[i+n] = fmin(fmax(-ly, qy), ly) - (float)y;
}
__kernel void dual_kernel(__global const float* stored, __global const float* old, __global const float4* a,
                          __global float* out, int w, int h, float step) {
  const int n = w*h; FCD_INDEX; if (i >= n) return;
  const int x = i % w, y = i / w, f = i, p = i;
  const int right = x+1 < w ? f+1 : f, below = y+1 < h ? f+w : f;
  float g[4] = {stored[right] - stored[f], stored[below] - stored[f], stored[right+n] - stored[f+n], stored[below+n] - stored[f+n]};
  const float damping = fma(step, -.02f, 1.f), d = a[i].w;
  for (int c = 0; c < 4; c++) {
    const float t = fma(g[c], step, damping*old[p+c*n]);
    out[p+c*n] = d*FCD_DIVK(FCD_DIV_DUAL, t, fmax(fabs(t), d));
  }
}
__kernel void temporal_accumulate_kernel(read_only image2d_t fx, read_only image2d_t fy, read_only image2d_t cy,
    read_only image2d_t ny, read_only image2d_t nu, read_only image2d_t nv, __global const float* prior,
    __global const float* accum, __global const float* sums, __global float* positions, __global float* result,
    __global float* weights, int w, int h, int first, float temporal_weight, float luma, float chroma, float motion) {
  const int n = w*h; FCD_INDEX; if (i >= n) return;
  const float x = (float)(i % w), y = (float)(i / w), cx = x + .5f, cycoord = y + .5f;
  const float px = first ? x : prior[i], py = first ? y : prior[n+i];
  const float sx = tex(fx, kClamp, px + .5f, py + .5f);
  const float sy = tex(fy, kClamp, px + .5f, py + .5f);
  const float nx = px + sx, nypos = py + sy;
  float penalty;
  if (first) penalty = fabs(sx) + fabs(sy);
  else {
    const float dx = nx - px, dy = nypos - py;
    const float travel = fabs(dx) + fabs(dy);
    const float change = fabs(dx - (px - x)) + fabs(dy - (py - y));
    penalty = fma(change, 5.f, travel);
  }
  positions[i] = nx; positions[n+i] = nypos;
  const float tx = nx + .5f, ty = nypos + .5f;
  float distance = 0.f;
  for (int yy = -2; yy <= 2; yy += 2) for (int xx = -2; xx <= 2; xx += 2) {
    const float va = tex(ny, kClamp, tx + (float)xx, ty + (float)yy);
    const float vb = tex(cy, kClamp, cx + (float)xx, cycoord + (float)yy);
    distance = distance + fabs(va - vb);
  }
  distance = FCD_DIVK(FCD_DIV_TEMP, distance, 9.f);
  const float log2e = 1.44269502162933349609375f;
  const float pm = fcd_exp2(FCD_DIVK(FCD_DIV_TEMP, -penalty, motion + 1.e-6f)*log2e);
  const float wy = pm*(fcd_exp2(FCD_DIVK(FCD_DIV_TEMP, -distance, luma + 1.e-6f)*log2e)*temporal_weight);
  const float wc = pm*(fcd_exp2(FCD_DIVK(FCD_DIV_TEMP, -distance, chroma + 1.e-6f)*log2e)*temporal_weight);
  result[i] = fma(wy, tex(ny, kClamp, tx, ty), accum[i]);
  result[n+i] = fma(wc, tex(nu, kClamp, tx, ty), accum[n+i]);
  result[2*n+i] = fma(wc, tex(nv, kClamp, tx, ty), accum[2*n+i]);
  weights[i] = sums[i] + wy; weights[n+i] = sums[n+i] + wc;
}
// The five lags of one direction in a single pass: temporal_accumulate_kernel
// chained five times (and k_normalize after the second direction), with the
// same operations per pixel, so the result is bit-identical. Positions,
// accumulators and weights stay in registers between lags, and the centre
// samples of the patch distance, which do not depend on the lag, are read once.
inline void fcd_lag(read_only image2d_t fx, read_only image2d_t fy, read_only image2d_t ny, read_only image2d_t nu,
                    read_only image2d_t nv, int first, float x, float y, float* px, float* py, const float* vb,
                    float temporal_weight, float luma, float chroma, float motion,
                    float* a0, float* a1, float* a2, float* s0, float* s1) {
  const float sx = tex(fx, kClamp, *px + .5f, *py + .5f);
  const float sy = tex(fy, kClamp, *px + .5f, *py + .5f);
  const float nx = *px + sx, nypos = *py + sy;
  float penalty;
  if (first) penalty = fabs(sx) + fabs(sy);
  else {
    const float dx = nx - *px, dy = nypos - *py;
    const float travel = fabs(dx) + fabs(dy);
    const float change = fabs(dx - (*px - x)) + fabs(dy - (*py - y));
    penalty = fma(change, 5.f, travel);
  }
  const float tx = nx + .5f, ty = nypos + .5f;
  float distance = 0.f;
  int k = 0;
  for (int yy = -2; yy <= 2; yy += 2) for (int xx = -2; xx <= 2; xx += 2) {
    const float va = tex(ny, kClamp, tx + (float)xx, ty + (float)yy);
    distance = distance + fabs(va - vb[k++]);
  }
  distance = FCD_DIVK(FCD_DIV_TEMP, distance, 9.f);
  const float log2e = 1.44269502162933349609375f;
  const float pm = fcd_exp2(FCD_DIVK(FCD_DIV_TEMP, -penalty, motion + 1.e-6f)*log2e);
  const float wy = pm*(fcd_exp2(FCD_DIVK(FCD_DIV_TEMP, -distance, luma + 1.e-6f)*log2e)*temporal_weight);
  const float wc = pm*(fcd_exp2(FCD_DIVK(FCD_DIV_TEMP, -distance, chroma + 1.e-6f)*log2e)*temporal_weight);
  *a0 = fma(wy, tex(ny, kClamp, tx, ty), *a0);
  *a1 = fma(wc, tex(nu, kClamp, tx, ty), *a1);
  *a2 = fma(wc, tex(nv, kClamp, tx, ty), *a2);
  *s0 = *s0 + wy; *s1 = *s1 + wc;
  *px = nx; *py = nypos;
}
#define FCD_LAG_IMAGES(k) read_only image2d_t f##k##x, read_only image2d_t f##k##y, read_only image2d_t n##k##y, \
                          read_only image2d_t n##k##u, read_only image2d_t n##k##v
#define FCD_LAG(k) fcd_lag(f##k##x, f##k##y, n##k##y, n##k##u, n##k##v, k == 1, x, y, &px, &py, vb, tw##k, luma, chroma, motion, \
                           &a0, &a1, &a2, &s0, &s1)
__kernel void temporal_direction_kernel(read_only image2d_t cy, FCD_LAG_IMAGES(1), FCD_LAG_IMAGES(2), FCD_LAG_IMAGES(3),
    FCD_LAG_IMAGES(4), FCD_LAG_IMAGES(5), __global const float* accum, __global const float* sums, __global float* result,
    __global float* weights, int normalize, int w, int h, float tw1, float tw2, float tw3, float tw4, float tw5,
    float luma, float chroma, float motion) {
  const int n = w*h; FCD_INDEX; if (i >= n) return;
  const float x = (float)(i % w), y = (float)(i / w), cx = x + .5f, cycoord = y + .5f;
  float vb[9];
  int k = 0;
  for (int yy = -2; yy <= 2; yy += 2) for (int xx = -2; xx <= 2; xx += 2) vb[k++] = tex(cy, kClamp, cx + (float)xx, cycoord + (float)yy);
  float a0 = accum[i], a1 = accum[n+i], a2 = accum[2*n+i], s0 = sums[i], s1 = sums[n+i], px = x, py = y;
  FCD_LAG(1); FCD_LAG(2); FCD_LAG(3); FCD_LAG(4); FCD_LAG(5);
  if (normalize) {
    result[i] = fcd_tdiv(a0, s0); result[n+i] = fcd_tdiv(a1, s1); result[2*n+i] = fcd_tdiv(a2, s1);
  } else {
    result[i] = a0; result[n+i] = a1; result[2*n+i] = a2; weights[i] = s0; weights[n+i] = s1;
  }
}

// ----------------------------------------------------- host OpenCL images
// Float RGB/RGBA rows of row_floats floats, OFX bottom-up order.
inline size_t fcd_host_index(int w, int h, int row_floats, int channels, int i) {
  return (size_t)(h-1-i/w)*(size_t)row_floats + (size_t)(i%w)*(size_t)channels;
}
// counts[3*slot+0]: differs from retained planes; +1: nonfinite RGB; +2: non-opaque alpha.
__kernel void k_host_examine(__global const float* host, int w, int h, int row_floats, int channels, __global const float* planes,
                             __global uint* counts, int slot, int compare, int require_opaque) {
  FCD_INDEX; const int hw = w*h; if (i >= hw) return;
  __global const float* px = host + fcd_host_index(w, h, row_floats, channels, i);
  __global uint* c = counts + 3*slot;
  const float r = px[0], g = px[1], b = px[2];
  if (!isfinite(r) || !isfinite(g) || !isfinite(b)) c[1] = 1;
  if (require_opaque && channels == 4 && px[3] != 1.f) c[2] = 1;
  if (compare && (as_uint(r) != as_uint(planes[i]) || as_uint(g) != as_uint(planes[hw+i]) || as_uint(b) != as_uint(planes[2*hw+i]))) c[0] = 1;
}
__kernel void k_host_to_planes(__global const float* host, int w, int h, int row_floats, int channels, __global float* planes) {
  FCD_INDEX; const int hw = w*h; if (i >= hw) return;
  __global const float* px = host + fcd_host_index(w, h, row_floats, channels, i);
  planes[i] = px[0]; planes[hw+i] = px[1]; planes[2*hw+i] = px[2];
}
__kernel void k_planes_to_host(__global const float* planes, __global float* out, int w, int h, int row_floats, int channels,
                               __global const float* alpha_source, int alpha_row_floats, int alpha_channels) {
  FCD_INDEX; const int hw = w*h; if (i >= hw) return;
  __global float* px = out + fcd_host_index(w, h, row_floats, channels, i);
  px[0] = planes[i]; px[1] = planes[hw+i]; px[2] = planes[2*hw+i];
  if (channels == 4) px[3] = alpha_channels == 4 ? alpha_source[fcd_host_index(w, h, alpha_row_floats, alpha_channels, i) + 3] : 1.f;
}
__kernel void k_count_nonfinite(__global const float* v, __global uint* bad, int n) { FCD_INDEX; if (i < n && !isfinite(v[i])) *bad = 1; }
__kernel void k_wrap_test_image(__global const float* hwc, __global float* out, int w, int h, int has_source) {  // test entry only
  FCD_INDEX; if (i >= w*h) return;
  __global float* px = out + ((size_t)(h-1-i/w)*w + (size_t)(i%w))*4;
  px[0] = has_source ? hwc[3*(size_t)i] : 0.f; px[1] = has_source ? hwc[3*(size_t)i+1] : 0.f;
  px[2] = has_source ? hwc[3*(size_t)i+2] : 0.f; px[3] = 1.f;
}

// Development: fills an R16F texture (FCD_OPENCL_HALF_TEXTURES) from a float plane.
__kernel void k_buffer_to_image(__global const float* src, int offset, write_only image2d_t img, int w, int h) {
  FCD_INDEX; if (i >= w*h) return;
  write_imagef(img, (int2)(i % w, i / w), (float4)(src[offset + i], 0.f, 0.f, 1.f));
}

// --------------------------------- PyTorch operations between the kernels
__kernel void k_hwc_to_planes(__global const float* hwc, __global float* planes, int hw) {
  FCD_INDEX; if (i >= hw) return;
  planes[i] = hwc[3*(size_t)i]; planes[hw+i] = hwc[3*(size_t)i+1]; planes[2*hw+i] = hwc[3*(size_t)i+2];
}
__kernel void k_planes_to_hwc(__global const float* planes, __global float* hwc, int hw) {
  FCD_INDEX; if (i >= hw) return;
  hwc[3*(size_t)i] = planes[i]; hwc[3*(size_t)i+1] = planes[hw+i]; hwc[3*(size_t)i+2] = planes[2*hw+i];
}

__kernel void k_resize_coordinates(__global float* out, int n, int flow) {
  FCD_INDEX; if (i >= n) return;
  if (flow) { out[i] = FCD_DIVK(FCD_DIV_COORD, (0.f + (float)i) + .5f, (float)n); return; }
  const float r = fcd_tdiv(1.f, (float)n);
  out[i] = (float)i*r + .5f*r;
}
__kernel void k_sample_separable(read_only image2d_t t, __global const float* xs, __global const float* ys,
                                 __global float* out, int dw, int dh) {
  FCD_INDEX; if (i >= dw*dh) return;
  out[i] = tex(t, kMirror, xs[i % dw], ys[i / dw]);
}
inline uint okey(float v) { const uint x = as_uint(v); return x ^ ((x & 0x80000000u) ? 0xffffffffu : 0x80000000u); }
inline float ofloat(uint k) { return as_float((k & 0x80000000u) ? (k ^ 0x80000000u) : (k ^ 0xffffffffu)); }
__kernel void k_median3(__global const float* src, __global float* out, int w, int h, int planes) {
  const int hw = w*h; FCD_INDEX; if (i >= hw*planes) return;
  const int p = i / hw, j = i % hw, x = j % w, y = j / w;
  __global const float* s = src + (size_t)p*hw;
  uint k[9]; int m = 0;
  for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
    const int xx = x+dx, yy = y+dy;
    k[m++] = okey((xx >= 0 && xx < w && yy >= 0 && yy < h) ? s[yy*w+xx] : 0.f);
  }
  for (int a = 1; a < 9; ++a) { const uint v = k[a]; int b = a-1; while (b >= 0 && k[b] > v) { k[b+1] = k[b]; --b; } k[b+1] = v; }
  out[i] = ofloat(k[4]);
}
__kernel void k_upscale_replicate(__global const float* flow, __global float* out, int w, int h, int nw, int nh, float sx, float sy) {
  const int nhw = nw*nh; FCD_INDEX; if (i >= 2*nhw) return;
  const int c = i / nhw, j = i % nhw, x = j % nw, y = j / nw;
  out[i] = flow[(size_t)c*w*h + (y/2)*w + (x/2)]*(c ? sy : sx);
}
__kernel void k_scale_flow(__global const float* in, __global float* out, int n, float sx, float sy) {
  FCD_INDEX; if (i >= 2*n) return;
  out[i] = in[i]*(i < n ? sx : sy);
}
__kernel void k_raw_warp(read_only image2d_t target, __global const float* flow, __global float* out, int w, int h) {
  const int n = w*h; FCD_INDEX; if (i >= n) return;
  const int x = i % w, y = i / w;
  const float cx = FCD_DIVK(FCD_DIV_WARP, (flow[i] + (float)x) + .5f, (float)w);
  const float cy = FCD_DIVK(FCD_DIV_WARP, (flow[n+i] + (float)y) + .5f, (float)h);
  out[i] = tex(target, kMirror, cx, cy);
}
__kernel void k_coefficients(__global const float* lin, __global const float* d, __global float4* m, __global float4* rhs, int n) {
  FCD_INDEX; if (i >= n) return;
  const float gx = lin[i], gy = lin[n+i], r = lin[2*n+i], dd = d[i];
  const float k = dd*400.f;
  const float a = k*(gx*gx) + 1.f;
  const float c = k*(gy*gy) + 1.f;
  const float b = k*(gx*gy);
  m[i] = (float4)(a, c, b, dd);
  rhs[i] = (float4)(k*(gx*r), k*(gy*r), 0.f, 0.f);
}
__kernel void k_normalize(__global const float* acc, __global const float* sums, __global float* out, int n) {
  FCD_INDEX; if (i >= n) return;
  out[i] = fcd_tdiv(acc[i], sums[i]);
  out[n+i] = fcd_tdiv(acc[n+i], sums[n+i]);
  out[2*n+i] = fcd_tdiv(acc[2*n+i], sums[n+i]);
}
__kernel void k_subtract(__global const float* a, __global const float* b, __global float* out, int n) { FCD_INDEX; if (i < n) out[i] = a[i] - b[i]; }
__kernel void k_restore(__global const float* source, __global const float* detail, __global float* out, int n) { FCD_INDEX; if (i < n) out[i] = source[i] + detail[i]; }
__kernel void k_fill(__global float* b, int n, float value) { FCD_INDEX; if (i < n) b[i] = value; }
__kernel void k_gaussian_taps(__global float* raw, int taps, float inverse) {
  FCD_INDEX; if (i >= taps) return;
  const float p = (float)(i - taps/2);
  raw[i] = exp(-(p*p)*inverse);
}
inline int last_pow2(int n) { int p = 1; while (p*2 <= n) p *= 2; return p; }
__kernel void k_torch_sum(__global const float* x, __global float* total, int n) {
  if (get_global_id(0)) return;
  float per[512];
  int lanes;
  if (n >= 128) {
    lanes = min(last_pow2(n/4), 512);
    for (int t = 0; t < lanes; ++t) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      for (int idx = t; idx*4+3 < n; idx += lanes) for (int k = 0; k < 4; ++k) acc[k] = acc[k] + x[idx*4+k];
      const int tail = n - n % 4 + t;
      if (tail < n) acc[0] = acc[0] + x[tail];
      per[t] = ((acc[0] + acc[1]) + acc[2]) + acc[3];
    }
  } else {
    lanes = min(last_pow2(n), 512);
    for (int t = 0; t < lanes; ++t) {
      float acc[4] = {0.f, 0.f, 0.f, 0.f};
      int idx = t;
      while (idx + 3*lanes < n) { for (int k = 0; k < 4; ++k) acc[k] = acc[k] + x[idx+k*lanes]; idx += 4*lanes; }
      for (int k = 0; k < 4 && idx < n; ++k, idx += lanes) acc[k] = acc[k] + x[idx];
      per[t] = ((acc[0] + acc[1]) + acc[2]) + acc[3];
    }
  }
  for (int offset = lanes/2; offset > 0; offset /= 2) for (int t = 0; t < offset; ++t) per[t] = per[t] + per[t+offset];
  *total = per[0];
}
__kernel void k_divide_by_first(__global const float* raw, __global const float* total, __global float* out, int n) { FCD_INDEX; if (i < n) out[i] = fcd_tdiv(raw[i], *total); }
inline int symmetric(int i, int n) { int f = i % (2*n); if (f < 0) f += 2*n; return f < n ? f : 2*n-1-f; }
__kernel void k_convolve(__global const float* in, __global float* out, __global const float* weights, int taps, int iw, int ih,
                         int ow, int oh, int stride, int vertical, int planes) {
  const int ohw = ow*oh; FCD_INDEX; if (i >= ohw*planes) return;
  const int p = i / ohw, j = i % ohw, x = j % ow, y = j / ow, radius = taps/2;
  __global const float* s = in + (size_t)p*iw*ih;
  float v = 0.f;
  if (vertical) { const int base = y*stride - radius; for (int k = 0; k < taps; ++k) v = fma(weights[k], s[symmetric(base+k, ih)*iw + x], v); }
  else { const int base = x*stride - radius; __global const float* row = s + (size_t)y*iw; for (int k = 0; k < taps; ++k) v = fma(weights[k], row[symmetric(base+k, iw)], v); }
  out[i] = v;
}
__kernel void k_reconstruct_weights(__global float* w, int size, int factor, float inverse72) {
  FCD_INDEX; if (i >= size) return;
  const float phase = (float)(i % factor)*fcd_tdiv(1.f, (float)factor);
  float e[4];
  for (int t = 0; t < 4; ++t) { const float d = (float)(t-1) - phase; e[t] = exp(-(d*d)*inverse72); }
  const float total = ((e[0] + e[1]) + e[2]) + e[3];
  for (int t = 0; t < 4; ++t) w[t*size+i] = fcd_tdiv(e[t], total);
}
__kernel void k_reconstruct_axis(__global const float* in, __global float* out, __global const float* w, int iw, int ih, int ow,
                                 int oh, int factor, int vertical, int planes, int size) {
  const int ohw = ow*oh; FCD_INDEX; if (i >= ohw*planes) return;
  const int p = i / ohw, j = i % ohw, x = j % ow, y = j / ow;
  __global const float* s = in + (size_t)p*iw*ih;
  const int pos = vertical ? y : x, origin = pos / factor, n = vertical ? ih : iw;
  float v = 0.f;
  for (int t = 0; t < 4; ++t) {
    const int q = symmetric(origin+t-1, n);
    const float c = (vertical ? s[q*iw + x] : s[(size_t)y*iw + q])*w[t*size+pos];
    v = t ? v + c : c;
  }
  out[i] = v;
}
