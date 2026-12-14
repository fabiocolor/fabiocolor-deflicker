// Fabiocolor Deflicker in-process OpenCL engine (AMD and other OpenCL GPUs).
// Reproduces the CUDA engine (cuda_engine.h) stage for stage.
// CPU images (frames in, centre frame out) or host
// OpenCL buffers.
// Development: FCD_OPENCL_OPTIONS (build options), FCD_OPENCL_DEVICE (GPU
// index) and FCD_OPENCL_SOURCE_FILE (kernel source) override the defaults.
#pragma once
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct FcdEngine FcdEngine;

typedef struct FcdRenderRequest {
  int32_t width, height;   // frame geometry
  int32_t count, center;   // window frames (all inside one shot) and output index
  int32_t motion_range;    // 0 small, 1 medium, 2 large
  int32_t legacy_detail;   // 0 modern, 1 legacy detail model
  double detail;           // 0..1
  double luma, chroma, motion; // thresholds 0..100
} FcdRenderRequest;

FcdEngine* fcd_engine_create(char* error, size_t capacity);
void fcd_engine_destroy(FcdEngine* engine);
// Stable identity of the engine kernels and compile options.
const char* fcd_engine_identity(FcdEngine* engine);
// Drops every cached frame and flow field.
void fcd_engine_clear(FcdEngine* engine);
// Returns scratch buffers and images to the device (retained frames, flow
// fields and result caches are kept). Called when rendering goes idle so the
// engine holds only what reuse needs inside the host's GPU budget.
void fcd_engine_trim(FcdEngine* engine);

// frames[i]: THWC float RGB (width*height*3). keys[i] != 0 promises that equal
// keys denote byte-identical frames (enables plane/flow reuse); 0 disables it.
// output: THWC float RGB of the centre. Returns 0 on success.
int fcd_engine_render(FcdEngine* engine, const FcdRenderRequest* request, const float* const* frames,
                      const uint64_t* keys, float* output, char* error, size_t capacity);

// Host OpenCL images (OFX OpenCL render with buffers): cl_mem buffers of Float
// RGB/RGBA rows in OFX bottom-up order with positive row_bytes, in the context
// of the host's command queue.
typedef struct FcdHostImage {
  void* buffer;            // cl_mem
  int64_t row_bytes;
  int32_t channels;        // 3 or 4
  int32_t premultiplied;   // requires opaque alpha
} FcdHostImage;

// Renders inputs[center] into output. queue is the host's cl_command_queue;
// the engine moves to its context (dropping caches of another context), waits
// for the queue, and works on its own in-order queue there. Frames are matched
// to retained frames by GPU byte comparison at the same frame index
// (frame_indices), validated (finite RGB, opaque premultiplied alpha), and the
// output is written only after its own finiteness check. Returns after the
// work has completed.
int fcd_engine_render_host_opencl(FcdEngine* engine, void* queue, const FcdRenderRequest* request,
                                  const FcdHostImage* inputs, const int32_t* frame_indices, const FcdHostImage* output,
                                  int32_t output_premultiplied, uint32_t* fresh_frames, char* error, size_t capacity);
// Test entry for the host route: a separate context on the engine's device
// stands in for the host; THWC RGB frames become OFX bottom-up RGBA buffers.
int fcd_engine_test_host_opencl(FcdEngine* engine, const FcdRenderRequest* request, const float* const* frames,
                                const int32_t* frame_indices, float* output, uint32_t* fresh_frames,
                                char* error, size_t capacity);

// Diagnostics for bit-exact stage tests.
int fcd_engine_dense_flow(FcdEngine* engine, const float* source, const float* target, int32_t width,
                          int32_t height, int32_t motion_range, float* flow, char* error, size_t capacity);
int fcd_engine_gaussian(FcdEngine* engine, const float* planes, int32_t channels, int32_t width, int32_t height,
                        double sigma, float* output, char* error, size_t capacity);
int fcd_engine_stats(FcdEngine* engine, uint64_t* values, size_t count);

#ifdef __cplusplus
}
#endif
