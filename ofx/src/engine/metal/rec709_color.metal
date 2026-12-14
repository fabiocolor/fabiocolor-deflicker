// Literal-matrix Rec.709 evaluation; no transfer function, range clamp or
// chroma bias.
#include <metal_stdlib>
using namespace metal;
kernel void rec709_forward(device const float* rgb [[buffer(0)]],
                          device float* yuv [[buffer(1)]],
                          constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float r=rgb[i], g=rgb[n+i], b=rgb[2*n+i];
    yuv[i] = r*0.212600f + g*0.715200f + b*0.072200f;
    yuv[n+i] = r*(-0.117188f) + g*(-0.394228f) + b*0.511415f;
    yuv[2*n+i] = r*0.511416f + g*(-0.464522f) + b*(-0.046894f);
}
kernel void rec709_inverse(device const float* yuv [[buffer(0)]],
                          device float* rgb [[buffer(1)]],
                          constant uint& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (i >= n) return;
    float y=yuv[i], u=yuv[n+i], v=yuv[2*n+i];
    rgb[i] = y*1.0f + u*(-0.0f) + v*1.539648f;
    rgb[n+i] = y*1.0f + u*(-0.183143f) + v*(-0.457675f);
    rgb[2*n+i] = y*1.0f + u*1.814180f + v*0.0f;
}
