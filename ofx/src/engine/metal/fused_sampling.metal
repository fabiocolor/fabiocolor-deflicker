#include <metal_stdlib>
using namespace metal;
// Fused dispatch for the tensor expressions.
// Compiled with fastMathEnabled=NO: coordinate arithmetic is the same ordered
// IEEE add/multiply sequence the tensor route evaluates, hardware sampling uses
// the same samplers, and the median is a pure selection.

// Pads P planes of W floats per row into rows of `pitch` floats for R32Float views.
kernel void fused_pack(device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
                       constant uint3& dims [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i < dims.x*dims.y) output[(i/dims.x)*dims.z+i%dims.x] = input[i];
}

// Zero-halo 3x3 median of each plane. Selects the stable-sort rank-4 sample,
// identical to stacking the nine shifted views and taking torch.median: ties
// (including +/-0) keep the earlier row-major neighbour; any NaN yields NaN.
kernel void median3_planes(device const float* input [[buffer(0)]], device float* output [[buffer(1)]],
                           constant uint3& dims [[buffer(2)]], uint3 at [[thread_position_in_grid]]) {
    const int w = int(dims.x), h = int(dims.y);
    if (int(at.x) >= w || int(at.y) >= h || at.z >= dims.z) return;
    device const float* plane = input + ulong(at.z)*ulong(w)*ulong(h);
    float v[9];
    bool nan_seen = false;
    int k = 0;
    for (int dy = -1; dy <= 1; ++dy) {
        for (int dx = -1; dx <= 1; ++dx) {
            const int y = int(at.y)+dy, x = int(at.x)+dx;
            const float value = (y < 0 || y >= h || x < 0 || x >= w) ? 0.0f : plane[y*w+x];
            nan_seen = nan_seen || isnan(value);
            v[k++] = value;
        }
    }
    float selected = NAN;
    if (!nan_seen) {
        for (int i = 0; i < 9; ++i) {
            int rank = 0;
            for (int j = 0; j < 9; ++j) rank += (v[j] < v[i] || (j < i && v[j] == v[i])) ? 1 : 0;
            if (rank == 4) selected = v[i];
        }
    }
    output[ulong(at.z)*ulong(w)*ulong(h)+ulong(at.y)*ulong(w)+at.x] = selected;
}

// Normalized MirrorRepeat at separable precomputed coordinates (linear resize).
kernel void sample_separable(texture2d<float, access::sample> image [[texture(0)]],
                             device const float* xs [[buffer(0)]], device const float* ys [[buffer(1)]],
                             device float* output [[buffer(2)]], constant uint2& dims [[buffer(3)]],
                             uint2 at [[thread_position_in_grid]]) {
    if (at.x >= dims.x || at.y >= dims.y) return;
    constexpr sampler mirror(coord::normalized, address::mirrored_repeat, filter::linear);
    output[at.y*dims.x+at.x] = image.sample(mirror, float2(xs[at.x], ys[at.y])).r;
}

// raw_flow_warp: ((x+.5)+flow)*reciprocal, normalized MirrorRepeat.
kernel void sample_raw_flow(texture2d<float, access::sample> image [[texture(0)]],
                            device const float* fx [[buffer(0)]], device const float* fy [[buffer(1)]],
                            device const float* reciprocal [[buffer(2)]], device float* output [[buffer(3)]],
                            constant uint2& dims [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= dims.x || at.y >= dims.y) return;
    constexpr sampler mirror(coord::normalized, address::mirrored_repeat, filter::linear);
    const uint i = at.y*dims.x+at.x;
    const float px = (float(at.x)+0.5f)+fx[i];
    const float py = (float(at.y)+0.5f)+fy[i];
    output[i] = image.sample(mirror, float2(px*reciprocal[0], py*reciprocal[1])).r;
}

// pixel_clamp_warp: (positions+delta)+.5, unnormalized ClampToEdge.
kernel void sample_pixel_clamp(texture2d<float, access::sample> image [[texture(0)]],
                               device const float* px [[buffer(0)]], device const float* py [[buffer(1)]],
                               device float* output [[buffer(2)]], constant uint2& dims [[buffer(3)]],
                               uint2 at [[thread_position_in_grid]]) {
    if (at.x >= dims.x || at.y >= dims.y) return;
    constexpr sampler clamp_pixel(coord::pixel, address::clamp_to_edge, filter::linear);
    const uint i = at.y*dims.x+at.x;
    output[i] = image.sample(clamp_pixel, float2(px[i]+0.5f, py[i]+0.5f)).r;
}

// motion_patch_distance: nine taps at {-2,0,2}^2 (row-major, y outer), each
// sampled at (positions+delta)+.5 against the edge-replicated centre value;
// accumulated as distance + |sample-centre|/9 in the tensor route's order.
kernel void patch_distance(texture2d<float, access::sample> image [[texture(0)]],
                           device const float* px [[buffer(0)]], device const float* py [[buffer(1)]],
                           device const float* centre [[buffer(2)]], device float* output [[buffer(3)]],
                           constant uint2& dims [[buffer(4)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= dims.x || at.y >= dims.y) return;
    constexpr sampler clamp_pixel(coord::pixel, address::clamp_to_edge, filter::linear);
    const int w = int(dims.x), h = int(dims.y);
    const uint i = at.y*dims.x+at.x;
    const float x = px[i], y = py[i];
    float distance = 0.0f;
    for (int yy = -2; yy <= 2; yy += 2) {
        for (int xx = -2; xx <= 2; xx += 2) {
            const float sample = image.sample(clamp_pixel, float2((x+float(xx))+0.5f, (y+float(yy))+0.5f)).r;
            const int cy = clamp(int(at.y)+yy, 0, h-1), cx = clamp(int(at.x)+xx, 0, w-1);
            distance = distance + abs(sample-centre[cy*w+cx])/9.0f;
        }
    }
    output[i] = distance;
}

// One motion-aware temporal lag, in the tensor route's exact operation order:
//   step = pixel-clamp sample of the adjacent field at prev+.5; new = prev+step
//   motion = |sx|+|sy| (+ 5*(|sx-(px-x)|+|sy-(py-y)|) after the first lag)
//   distance = nine-tap patch distance of the neighbour luma at new
//   neighbour = pixel-clamp samples of the three working planes at new
//   P = exp(-motion/cm); ay = (wj*exp(-distance/cy))*P; ac = (wj*exp(-distance/cc))*P
//   acc0 += ay*n0; acc1 += ac*n1; acc2 += ac*n2; zy += ay; zc += ac
// exp is precise::exp and division is IEEE (both verified bit-identical to the
// tensor route on MPS); products are rounded before each addition.
struct TemporalLagParams { uint width, height, first, later; float wj, cm, cy, cc; };

kernel void temporal_lag(texture2d<float, access::sample> fx [[texture(0)]],
                         texture2d<float, access::sample> fy [[texture(1)]],
                         texture2d<float, access::sample> n0 [[texture(2)]],
                         texture2d<float, access::sample> n1 [[texture(3)]],
                         texture2d<float, access::sample> n2 [[texture(4)]],
                         device const float* prevx [[buffer(0)]], device const float* prevy [[buffer(1)]],
                         device const float* centre [[buffer(2)]],
                         device float* acc0 [[buffer(3)]], device float* acc1 [[buffer(4)]], device float* acc2 [[buffer(5)]],
                         device float* zy [[buffer(6)]], device float* zc [[buffer(7)]],
                         device float* outx [[buffer(8)]], device float* outy [[buffer(9)]],
                         constant TemporalLagParams& q [[buffer(10)]], uint2 at [[thread_position_in_grid]]) {
    if (at.x >= q.width || at.y >= q.height) return;
    constexpr sampler clamp_pixel(coord::pixel, address::clamp_to_edge, filter::linear);
    const int w = int(q.width), h = int(q.height);
    const uint i = at.y*q.width+at.x;
    const float bx = float(at.x), by = float(at.y);
    const float px = q.first ? bx : prevx[i], py = q.first ? by : prevy[i];
    const float sx = fx.sample(clamp_pixel, float2(px+0.5f, py+0.5f)).r;
    const float sy = fy.sample(clamp_pixel, float2(px+0.5f, py+0.5f)).r;
    const float nx = px+sx, ny = py+sy;
    float motion = abs(sx)+abs(sy);
    if (q.later) {
        const float ux = sx-(px-bx), uy = sy-(py-by);
        const float scaled = 5.0f*(abs(ux)+abs(uy));
        motion = motion+scaled;
    }
    float distance = 0.0f;
    for (int yy = -2; yy <= 2; yy += 2) {
        for (int xx = -2; xx <= 2; xx += 2) {
            const float sample = n0.sample(clamp_pixel, float2((nx+float(xx))+0.5f, (ny+float(yy))+0.5f)).r;
            const int cy = clamp(int(at.y)+yy, 0, h-1), cx = clamp(int(at.x)+xx, 0, w-1);
            distance = distance + abs(sample-centre[cy*w+cx])/9.0f;
        }
    }
    const float2 c = float2(nx+0.5f, ny+0.5f);
    const float v0 = n0.sample(clamp_pixel, c).r, v1 = n1.sample(clamp_pixel, c).r, v2 = n2.sample(clamp_pixel, c).r;
    const float penalty = precise::exp((-motion)/q.cm);
    const float ay = (q.wj*precise::exp((-distance)/q.cy))*penalty;
    const float ac = (q.wj*precise::exp((-distance)/q.cc))*penalty;
    const float t0 = ay*v0, t1 = ac*v1, t2 = ac*v2;
    acc0[i] = acc0[i]+t0; acc1[i] = acc1[i]+t1; acc2[i] = acc2[i]+t2;
    zy[i] = zy[i]+ay; zc[i] = zc[i]+ac;
    outx[i] = nx; outy[i] = ny;
}
