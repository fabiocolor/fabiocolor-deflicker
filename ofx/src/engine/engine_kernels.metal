#include <metal_stdlib>
using namespace metal;
// Fabiocolor Deflicker Metal engine kernels.
// Compiled with fastMathEnabled=NO. Each kernel keeps the evaluation order of
// the tensor prototype: every product is rounded in its own statement before
// any addition, exp is precise::exp and division is IEEE.

struct Dims { uint width, height, planes, extra; };

// THWC float RGB frame -> three contiguous planes.
kernel void hwc_to_planes(device const float* hwc [[buffer(0)]], device float* planes [[buffer(1)]],
                          constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    planes[i] = hwc[3*i]; planes[count+i] = hwc[3*i+1]; planes[2*count+i] = hwc[3*i+2];
}

kernel void planes_to_hwc(device const float* planes [[buffer(0)]], device float* hwc [[buffer(1)]],
                          constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    hwc[3*i] = planes[i]; hwc[3*i+1] = planes[count+i]; hwc[3*i+2] = planes[2*count+i];
}

kernel void fill_value(device float* out [[buffer(0)]], constant float& value [[buffer(1)]],
                       constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = value;
}

kernel void copy_values(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                        constant uint& count [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = in[i];
}

// divergence(px, py) = ((px - left) + py) - above; left/above repeat the edge.
inline float divergence_at(device const float* px, device const float* py, uint x, uint y, uint w) {
    const uint i = y*w+x;
    const float left = px[x == 0 ? i : i-1];
    const float above = py[y == 0 ? i : i-w];
    const float a = px[i]-left;
    const float b = a+py[i];
    return b-above;
}

// rof_texture (Metal route) reconstruction: image + beta*divergence(px, py).
kernel void rof_reconstruct(device const float* image [[buffer(0)]], device const float* dual [[buffer(1)]],
                            device float* out [[buffer(2)]], constant Dims& d [[buffer(3)]],
                            constant float& beta [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= d.width || at.y >= d.height) return;
    const uint n = d.width*d.height, i = at.y*d.width+at.x;
    const float div = divergence_at(dual, dual+n, at.x, at.y, d.width);
    const float scaled = beta*div;
    out[i] = image[i]+scaled;
}

// Final ROF texture: image - alpha*(image + beta*divergence).
kernel void rof_final(device const float* image [[buffer(0)]], device const float* dual [[buffer(1)]],
                      device float* out [[buffer(2)]], constant Dims& d [[buffer(3)]],
                      constant float2& ab [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= d.width || at.y >= d.height) return;
    const uint n = d.width*d.height, i = at.y*d.width+at.x;
    const float div = divergence_at(dual, dual+n, at.x, at.y, d.width);
    const float scaled = ab.y*div;
    const float reconstruction = image[i]+scaled;
    const float weighted = ab.x*reconstruction;
    out[i] = image[i]-weighted;
}

// k = 400*d (float32(2*lambda*theta)); local_coefficients + packing:
// matrices = (1+k*gx^2, 1+k*gy^2, k*(gx*gy), d), rhs = (k*(gx*r), k*(gy*r), 0, 0).
kernel void clgtv_coefficients(device const float* linearized [[buffer(0)]], device const float* diffusion [[buffer(1)]],
                               device float4* matrices [[buffer(2)]], device float4* rhs [[buffer(3)]],
                               constant uint& count [[buffer(4)]], constant float& kscale [[buffer(5)]],
                               uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    const float gx = linearized[i], gy = linearized[count+i], r = linearized[2*count+i], dd = diffusion[i];
    const float k = kscale*dd;
    const float gx2 = gx*gx, gy2 = gy*gy;
    const float kgx2 = k*gx2, kgy2 = k*gy2;
    const float a = 1.0f+kgx2, c = 1.0f+kgy2;
    const float gxy = gx*gy, gxr = gx*r, gyr = gy*r;
    const float b = k*gxy, bx = k*gxr, by = k*gyr;
    matrices[i] = float4(a, c, b, dd);
    rhs[i] = float4(bx, by, 0.0f, 0.0f);
}

// upscale_flow exact-2x branch: repeat_interleave then multiply by the axis ratio.
kernel void upscale_replicate(device const float* flow [[buffer(0)]], device float* out [[buffer(1)]],
                              constant Dims& d [[buffer(2)]], constant float2& scale [[buffer(3)]],
                              uint3 at [[thread_position_in_grid]]) {
    // d.width/height: destination; extra: source width.
    if (at.x >= d.width || at.y >= d.height || at.z >= 2) return;
    const uint sw = d.extra, sh = d.height/2;
    const float v = flow[at.z*sw*sh + (at.y/2)*sw + at.x/2];
    out[at.z*d.width*d.height + at.y*d.width + at.x] = v*(at.z == 0 ? scale.x : scale.y);
}

// Channel scaling after the general flow resize.
kernel void scale_flow(device const float* flow [[buffer(0)]], device float* out [[buffer(1)]],
                       constant uint& count [[buffer(2)]], constant float2& scale [[buffer(3)]],
                       uint i [[thread_position_in_grid]]) {
    if (i >= 2*count) return;
    out[i] = flow[i]*(i < count ? scale.x : scale.y);
}

// linear_resize separable coordinates: (i+.5)*(1/size) for both the image
// resize and general flow upscale. A contracted i*r+.5*r FMA and a reciprocal
// multiply both round to this value. True 2K
// (2048x1556) needs it: 195->389 flow row 311 and 389->195 image row 105.
kernel void resize_coordinates(device float* out [[buffer(0)]], constant uint2& sizeflag [[buffer(1)]],
                               uint i [[thread_position_in_grid]]) {
    const uint size = sizeflag.x;
    if (i >= size) return;
    const float r = 1.0f/float(size);
    out[i] = (float(i)+0.5f)*r;
}

// CLGTV warp reciprocal: the Metal fast-math reciprocal of the
// texture size, 1 ulp above the rounded 1/n for 714 of n = 1..8192 (e.g. 41,
// 61, 82, 115, 122; NTSC 720x486, 1828x1332). Keep fast::divide isolated: a
// neighbouring 1.0f/n on the same operand can be merged into the precise one.
kernel void reciprocal_pair(device float* out [[buffer(0)]], constant uint2& size [[buffer(1)]], uint i [[thread_position_in_grid]]) {
    if (i < 2) out[i] = fast::divide(1.0f, float(i == 0 ? size.x : size.y));
}

// Temporal normalization: (acc0/zy, acc1/zc, acc2/zc).
kernel void normalize_planes(device const float* acc [[buffer(0)]], device const float* sums [[buffer(1)]],
                             device float* out [[buffer(2)]], constant uint& count [[buffer(3)]],
                             uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    out[i] = acc[i]/sums[i];
    out[count+i] = acc[count+i]/sums[count+i];
    out[2*count+i] = acc[2*count+i]/sums[count+i];
}

kernel void subtract_values(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                            device float* out [[buffer(2)]], constant uint& count [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = a[i]-b[i];
}

// output = source + strength*correction.
kernel void restore_detail(device const float* source [[buffer(0)]], device const float* correction [[buffer(1)]],
                           device float* out [[buffer(2)]], constant uint& count [[buffer(3)]],
                           constant float& strength [[buffer(4)]], uint i [[thread_position_in_grid]]) {
    if (i >= count) return;
    const float scaled = strength*correction[i];
    out[i] = source[i]+scaled;
}

inline int symmetric_index(int i, int n) {
    int folded = i % (2*n);
    if (folded < 0) folded += 2*n;
    return folded < n ? folded : 2*n-1-folded;
}

// Depthwise 1xK / Kx1 convolution of a symmetric-padded axis with stride, as
// conv2d on MPS: sequential fused multiply-add over taps in index order.
kernel void convolve_axis(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                          device const float* weights [[buffer(2)]], constant uint4& g [[buffer(3)]],
                          constant uint4& h2 [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
    // g: (in_width, in_height, out_width, out_height); h2: (taps, stride, vertical, planes)
    const uint iw = g.x, ih = g.y, ow = g.z, oh = g.w, taps = h2.x, stride = h2.y, vertical = h2.z, planes = h2.w;
    if (at.x >= ow || at.y >= oh || at.z >= planes) return;
    const int radius = int(taps/2);
    device const float* plane = in + ulong(at.z)*iw*ih;
    float acc = 0.0f;
    if (vertical) {
        const int base = int(at.y*stride)-radius;
        for (uint k = 0; k < taps; ++k) acc = fma(weights[k], plane[uint(symmetric_index(base+int(k), int(ih)))*iw + at.x], acc);
    } else {
        const int base = int(at.x*stride)-radius;
        device const float* row = plane + at.y*iw;
        for (uint k = 0; k < taps; ++k) acc = fma(weights[k], row[symmetric_index(base+int(k), int(iw))], acc);
    }
    out[ulong(at.z)*ow*oh + at.y*ow + at.x] = acc;
}

// Gaussian taps before normalization: exp(-(p*p)/denominator), p = i - radius.
kernel void gaussian_taps(device float* out [[buffer(0)]], constant uint& taps [[buffer(1)]],
                          constant float& denominator [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= taps) return;
    const float p = float(int(i)-int(taps/2));
    const float sq = p*p;
    const float neg = -sq;
    out[i] = precise::exp(neg/denominator);
}

kernel void divide_by_first(device const float* values [[buffer(0)]], device const float* total [[buffer(1)]],
                            device float* out [[buffer(2)]], constant uint& count [[buffer(3)]],
                            uint i [[thread_position_in_grid]]) {
    if (i < count) out[i] = values[i]/total[0];
}

// Same order as the torch 2.14 MPS single-pass full sum (8 chains per thread,
// chains collapsed in order, simd_sum tree). Dispatch one threadgroup of
// min(1024, round_up(count, 32)) threads.
kernel void torch_full_sum(device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
                           constant uint& rsize [[buffer(2)]],
                           uint tid [[thread_position_in_threadgroup]], uint tptg [[threads_per_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint sgsize [[threads_per_simdgroup]]) {
    float acc[8];
    for (uint j = 0; j < 8; j++) acc[j] = 0;
    const uint stride = tptg*8;
    uint base = tid*8;
    for (; base+8 <= rsize; base += stride) { for (uint j = 0; j < 8; j++) acc[j] += input[base+j]; }
    for (uint idx = base; idx < rsize; idx++) acc[idx%8] += input[idx];
    float v = acc[0];
    for (uint j = 1; j < 8; j++) v += acc[j];
    uint remaining = tptg;
    threadgroup float shared[1024];
    while (remaining > 1) {
        v = simd_sum(v);
        remaining = (remaining+sgsize-1)/sgsize;
        if (remaining > 1) {
            if (lane == 0) shared[sg] = v;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid < remaining) v = shared[tid]; else return;
        }
    }
    if (tid == 0) output[0] = v;
}

// reconstruct_axis weights [4, size]: exp(-((offset-phase)^2)/.72), normalized
// by the column sum in torch's reduction order for this size.
kernel void reconstruct_weights(device float* out [[buffer(0)]], constant uint3& p [[buffer(1)]],
                                uint i [[thread_position_in_grid]]) {
    const uint size = p.x, factor = p.y, sequential = p.z;
    if (i >= size) return;
    const float phase = float(i % factor)/float(factor);
    float w[4];
    for (int t = 0; t < 4; ++t) {
        const float diff = float(t-1)-phase;
        const float sq = diff*diff;
        const float neg = -sq;
        w[t] = precise::exp(neg/0.72f);
    }
    float total;
    if (sequential) { const float a = w[0]+w[1]; const float b = a+w[2]; total = b+w[3]; }
    else { const float a = w[0]+w[2]; const float b = w[1]+w[3]; total = a+b; }
    for (int t = 0; t < 4; ++t) out[t*size+i] = w[t]/total;
}

// reconstruct_axis: ((c0+c1)+c2)+c3, c_t = image[sym(origin+t-1)] * weight_t.
kernel void reconstruct_axis(device const float* in [[buffer(0)]], device float* out [[buffer(1)]],
                             device const float* weights [[buffer(2)]], constant uint4& g [[buffer(3)]],
                             constant uint4& h2 [[buffer(4)]], uint3 at [[thread_position_in_grid]]) {
    // g: (in_width, in_height, out_width, out_height); h2: (factor, vertical, planes, size)
    const uint iw = g.x, ih = g.y, ow = g.z, oh = g.w, factor = h2.x, vertical = h2.y, planes = h2.z, size = h2.w;
    if (at.x >= ow || at.y >= oh || at.z >= planes) return;
    device const float* plane = in + ulong(at.z)*iw*ih;
    const uint loc = vertical ? at.y : at.x;
    const int origin = int(loc/factor);
    float result = 0.0f;
    for (int t = 0; t < 4; ++t) {
        const int src = symmetric_index(origin+t-1, int(vertical ? ih : iw));
        const float v = vertical ? plane[uint(src)*iw + at.x] : plane[at.y*iw + uint(src)];
        const float c = v*weights[t*size+loc];
        result = t == 0 ? c : result+c;
    }
    out[ulong(at.z)*ow*oh + at.y*ow + at.x] = result;
}

// ---- Host Metal images (OFX bottom-up rows; top-down row y lives at H-1-y).
struct HostLayout { uint width, height, row_floats, channels; };

// Validates one host frame and optionally compares it with retained RGB planes.
// counts: [mismatching samples, nonfinite RGB samples, non-opaque alpha samples]
kernel void host_examine(device const float* host [[buffer(0)]], constant HostLayout& l [[buffer(1)]],
                         device const float* planes [[buffer(2)]], device atomic_uint* counts [[buffer(3)]],
                         constant uint2& flags [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    // flags.x: compare with planes; flags.y: require opaque alpha (premultiplied input)
    if (at.x >= l.width || at.y >= l.height) return;
    device const float* px = host + ulong(l.height-1-at.y)*l.row_floats + at.x*l.channels;
    const uint n = l.width*l.height, i = at.y*l.width+at.x;
    uint mismatch = 0, nonfinite = 0;
    for (uint c = 0; c < 3; ++c) {
        const float v = px[c];
        nonfinite += isfinite(v) ? 0u : 1u;
        if (flags.x) mismatch += as_type<uint>(v) == as_type<uint>(planes[c*n+i]) ? 0u : 1u;
    }
    if (mismatch) atomic_fetch_add_explicit(&counts[0], mismatch, memory_order_relaxed);
    if (nonfinite) atomic_fetch_add_explicit(&counts[1], nonfinite, memory_order_relaxed);
    if (flags.y && l.channels == 4 && px[3] != 1.0f) atomic_fetch_add_explicit(&counts[2], 1u, memory_order_relaxed);
}

kernel void host_to_planes(device const float* host [[buffer(0)]], constant HostLayout& l [[buffer(1)]],
                           device float* planes [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= l.width || at.y >= l.height) return;
    device const float* px = host + ulong(l.height-1-at.y)*l.row_floats + at.x*l.channels;
    const uint n = l.width*l.height, i = at.y*l.width+at.x;
    planes[i] = px[0]; planes[n+i] = px[1]; planes[2*n+i] = px[2];
}

kernel void count_nonfinite(device const float* values [[buffer(0)]], device atomic_uint* count [[buffer(1)]],
                            constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < n && !isfinite(values[i])) atomic_fetch_add_explicit(count, 1u, memory_order_relaxed);
}

// Publication: RGB from planes; alpha copied bit-exactly from the source frame.
kernel void planes_to_host(device const float* planes [[buffer(0)]], device float* host [[buffer(1)]],
                           constant HostLayout& l [[buffer(2)]], device const float* alpha_source [[buffer(3)]],
                           constant HostLayout& a [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= l.width || at.y >= l.height) return;
    device float* px = host + ulong(l.height-1-at.y)*l.row_floats + at.x*l.channels;
    const uint n = l.width*l.height, i = at.y*l.width+at.x;
    px[0] = planes[i]; px[1] = planes[n+i]; px[2] = planes[2*n+i];
    if (l.channels == 4) px[3] = a.channels == 4 ? alpha_source[ulong(a.height-1-at.y)*a.row_floats + at.x*4 + 3] : 1.0f;
}
