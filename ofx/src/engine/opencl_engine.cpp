// Fabiocolor Deflicker in-process OpenCL engine (AMD and other OpenCL GPUs).
// Host logic mirrors cuda_engine.cu stage for stage:
// the same window, flow pyramid, temporal accumulation, detail Gaussian,
// exact-content frame/flow caches and result caches. Kernels are in
// opencl_kernels.cl. The C interface is cuda_engine.h's CPU-image subset.
// OpenCL is loaded at runtime (OpenCL.dll / libOpenCL / OpenCL.framework), so
// loading the plugin never requires an OpenCL runtime.
#define CL_TARGET_OPENCL_VERSION 120
#ifdef _MSC_VER
#define _CRT_SECURE_NO_WARNINGS
#endif
#include "opencl_engine.h"
#include <CL/cl.h>
#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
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
#else
#include <dlfcn.h>
#endif
#include "opencl_sources.h"  // fcd_opencl_source, fcd_opencl_source_sha256 (generated)

namespace {

struct EngineError : std::runtime_error { using std::runtime_error::runtime_error; };
void require(bool ok, const std::string& message) { if (!ok) throw EngineError(message); }

// ------------------------------------------------------- runtime loading
#define FCD_CL_FUNCTIONS(X) \
  X(clGetPlatformIDs) X(clGetPlatformInfo) X(clGetDeviceIDs) X(clGetDeviceInfo) X(clCreateContext) X(clReleaseContext) \
  X(clCreateCommandQueue) X(clReleaseCommandQueue) X(clCreateBuffer) X(clReleaseMemObject) X(clCreateImage) \
  X(clGetSupportedImageFormats) X(clCreateProgramWithSource) X(clBuildProgram) X(clGetProgramBuildInfo) X(clReleaseProgram) \
  X(clCreateKernel) X(clReleaseKernel) X(clSetKernelArg) X(clEnqueueNDRangeKernel) X(clEnqueueWriteBuffer) \
  X(clEnqueueReadBuffer) X(clEnqueueCopyBuffer) X(clEnqueueCopyBufferToImage) X(clEnqueueFillBuffer) X(clFinish) \
  X(clRetainContext) X(clGetCommandQueueInfo) X(clGetEventProfilingInfo) X(clReleaseEvent)
struct ClApi {
#define FCD_DECLARE(name) decltype(&::name) name = nullptr;
  FCD_CL_FUNCTIONS(FCD_DECLARE)
#undef FCD_DECLARE
  bool load() {
#ifdef _WIN32
    HMODULE m = LoadLibraryW(L"OpenCL.dll");
    if (!m) return false;
    auto sym = [&](const char* n) { return reinterpret_cast<void*>(GetProcAddress(m, n)); };
#elif defined(__APPLE__)
    void* m = dlopen("/System/Library/Frameworks/OpenCL.framework/OpenCL", RTLD_NOW | RTLD_LOCAL);
    if (!m) return false;
    auto sym = [&](const char* n) { return dlsym(m, n); };
#else
    void* m = dlopen("libOpenCL.so.1", RTLD_NOW | RTLD_LOCAL);
    if (!m) return false;
    auto sym = [&](const char* n) { return dlsym(m, n); };
#endif
#define FCD_LOAD(name) name = reinterpret_cast<decltype(name)>(sym(#name)); if (!name) return false;
    FCD_CL_FUNCTIONS(FCD_LOAD)
#undef FCD_LOAD
    return true;
  }
};
ClApi& cl() {
  static ClApi api;
  static const bool loaded = api.load();
  require(loaded, "OpenCL runtime unavailable");
  return api;
}
void ck(cl_int e, const char* what) { if (e != CL_SUCCESS) throw EngineError(std::string("OpenCL ") + what + ": error " + std::to_string(e)); }

constexpr size_t kGroup = 256;

// Build options select the arithmetic of the approximate operators.cu
// instructions (see opencl_kernels.cl); FCD_OPENCL_OPTIONS overrides them.
// The default, measured on an RX 5700 XT: approximate division in the
// flow stages and OpenCL's default multiply-add contraction.
std::string buildOptions() {
  if (const char* o = std::getenv("FCD_OPENCL_OPTIONS")) return o;
  return "-cl-fp32-correctly-rounded-divide-sqrt -cl-denorms-are-zero -DFCD_APPROX_DIV=1 -DFCD_CONTRACT=1";
}

// A discrete GPU (no unified host memory) before integrated ones, then the
// most global memory: an APU's shared memory can exceed a discrete card's.
// FCD_OPENCL_DEVICE=k picks the k-th GPU in platform order.
cl_device_id chooseDevice() {
  auto& c = cl();
  cl_uint platforms = 0;
  ck(c.clGetPlatformIDs(0, nullptr, &platforms), "platforms");
  require(platforms > 0, "no OpenCL platform");
  std::vector<cl_platform_id> ids(platforms);
  ck(c.clGetPlatformIDs(platforms, ids.data(), nullptr), "platforms");
  std::vector<cl_device_id> gpus;
  for (auto p : ids) {
    cl_uint n = 0;
    if (c.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, 0, nullptr, &n) != CL_SUCCESS || !n) continue;
    std::vector<cl_device_id> d(n);
    ck(c.clGetDeviceIDs(p, CL_DEVICE_TYPE_GPU, n, d.data(), nullptr), "devices");
    gpus.insert(gpus.end(), d.begin(), d.end());
  }
  require(!gpus.empty(), "no OpenCL GPU");
  if (const char* k = std::getenv("FCD_OPENCL_DEVICE")) return gpus.at(size_t(std::atoi(k)));
  cl_device_id chosen = nullptr;
  std::pair<int, cl_ulong> best{-1, 0};
  for (auto d : gpus) {
    cl_ulong m = 0; cl_bool unified = CL_FALSE;
    c.clGetDeviceInfo(d, CL_DEVICE_GLOBAL_MEM_SIZE, sizeof(m), &m, nullptr);
    c.clGetDeviceInfo(d, CL_DEVICE_HOST_UNIFIED_MEMORY, sizeof(unified), &unified, nullptr);
    const std::pair<int, cl_ulong> score{unified ? 0 : 1, m};
    if (score > best) { best = score; chosen = d; }
  }
  return chosen;
}

// One built program per OpenCL context, shared by every engine on it (the
// plugin keeps engines per frame geometry and effect instance; each would
// otherwise build the kernels). The engines' own context is shared alike.
struct Program {
  cl_context ctx = nullptr; cl_device_id device = nullptr; bool own = false;
  cl_program program = nullptr; std::string identity; int users = 0;
};
std::mutex programsMutex;
std::list<Program> programs;

void build(Program& p) {
  auto& c = cl();
  char name[256] = {0}, driver[256] = {0}, version[256] = {0};
  c.clGetDeviceInfo(p.device, CL_DEVICE_NAME, sizeof(name)-1, name, nullptr);
  c.clGetDeviceInfo(p.device, CL_DRIVER_VERSION, sizeof(driver)-1, driver, nullptr);
  c.clGetDeviceInfo(p.device, CL_DEVICE_VERSION, sizeof(version)-1, version, nullptr);
  // R32F images with linear filtering are required for the samplers.
  cl_uint formats = 0;
  ck(c.clGetSupportedImageFormats(p.ctx, CL_MEM_READ_ONLY, CL_MEM_OBJECT_IMAGE2D, 0, nullptr, &formats), "image formats");
  std::vector<cl_image_format> f(formats);
  ck(c.clGetSupportedImageFormats(p.ctx, CL_MEM_READ_ONLY, CL_MEM_OBJECT_IMAGE2D, formats, f.data(), nullptr), "image formats");
  require(std::any_of(f.begin(), f.end(), [](const cl_image_format& x) { return x.image_channel_order == CL_R && x.image_channel_data_type == CL_FLOAT; }),
          std::string("OpenCL device lacks R32F images: ") + name);
  const std::string options = buildOptions();
  // Development only: FCD_OPENCL_SOURCE_FILE replaces the embedded kernels
  // (the identity then records the file's text length, not the embedded hash).
  std::string fileSource;
  if (const char* path = std::getenv("FCD_OPENCL_SOURCE_FILE")) {
    FILE* file = std::fopen(path, "rb");
    require(file != nullptr, std::string("cannot read ") + path);
    char chunk[4096]; size_t got;
    while ((got = std::fread(chunk, 1, sizeof(chunk), file)) > 0) fileSource.append(chunk, got);
    std::fclose(file);
  }
  const char* src = fileSource.empty() ? fcd_opencl_source : fileSource.c_str();
  cl_int e = 0;
  p.program = c.clCreateProgramWithSource(p.ctx, 1, &src, nullptr, &e); ck(e, "program");
  if (c.clBuildProgram(p.program, 1, &p.device, options.c_str(), nullptr, nullptr) != CL_SUCCESS) {
    size_t n = 0; c.clGetProgramBuildInfo(p.program, p.device, CL_PROGRAM_BUILD_LOG, 0, nullptr, &n);
    std::string log(n, '\0'); c.clGetProgramBuildInfo(p.program, p.device, CL_PROGRAM_BUILD_LOG, n, &log[0], nullptr);
    throw EngineError("OpenCL build failed: " + log.substr(0, 2000));
  }
  p.identity = std::string("fcd-opencl-engine-1:") + (fileSource.empty() ? std::string(fcd_opencl_source_sha256) : "file-" + std::to_string(fileSource.size())) +
               ":" + options + ":" + name + ":" + driver + ":" + version;
}
// hostCtx null: the engines' own context on `device`.
Program* acquireProgram(cl_context hostCtx, cl_device_id device) {
  std::lock_guard<std::mutex> lock(programsMutex);
  for (auto& p : programs)
    if (p.device == device && (hostCtx ? !p.own && p.ctx == hostCtx : p.own)) { ++p.users; return &p; }
  auto& c = cl();
  Program p; p.device = device; p.own = !hostCtx;
  if (hostCtx) { ck(c.clRetainContext(hostCtx), "host context"); p.ctx = hostCtx; }  // the reference keeps its address unique
  else { cl_int e = 0; p.ctx = c.clCreateContext(nullptr, 1, &device, nullptr, nullptr, &e); ck(e, "context"); }
  try { build(p); }
  catch (...) { if (p.program) c.clReleaseProgram(p.program); c.clReleaseContext(p.ctx); throw; }
  p.users = 1;
  programs.push_back(p);
  return &programs.back();
}
void releaseProgram(Program* p) {
  std::lock_guard<std::mutex> lock(programsMutex);
  if (--p->users > 0) return;
  cl().clReleaseProgram(p->program); cl().clReleaseContext(p->ctx);
  programs.remove_if([&](const Program& q) { return &q == p; });
}

class Engine {
 public:
  struct Buf { cl_mem m = nullptr; size_t floats = 0; };
  struct FramePlanes {
    Buf rgb, working; uint64_t key = 0; Engine* owner = nullptr;
    ~FramePlanes() { if (owner) { owner->retire(rgb); owner->retire(working); } }
  };
  struct HostFrame { std::shared_ptr<FramePlanes> planes; int frame = 0; int premultiplied = 0; uint64_t age = 0; };

  // Builds on the engines' own context; creation fails if the device cannot
  // run the kernels. Host OpenCL renders move the engine to the host's context.
  Engine() : ownDevice_(chooseDevice()) { bind(nullptr, ownDevice_); }
  ~Engine() { unbind(); testHost_.reset(); writeProfile(); }
  const std::string& identity() const { return identity_; }

  // The engine's memory, kernels and queue belong to one context: its own
  // (host CPU images) or the host's (OFX OpenCL render). Moving to another
  // context discards every resource of the previous one.
  void bind(cl_context hostCtx, cl_device_id device) {
    Program* p = acquireProgram(hostCtx, device);
    unbind();
    program_ = p; ctx_ = p->ctx; device_ = device; identity_ = p->identity;
    cl_int e = 0;
    queue_ = cl().clCreateCommandQueue(ctx_, device_, profile_ ? CL_QUEUE_PROFILING_ENABLE : 0, &e);  // in order
    if (e != CL_SUCCESS) { queue_ = nullptr; unbind(); ck(e, "queue"); }
  }
  void unbind() {
    if (!program_) return;
    try { releaseAll(); } catch (...) {}
    for (auto& k : kernels_) cl().clReleaseKernel(k.second);
    kernels_.clear();
    if (queue_) cl().clReleaseCommandQueue(queue_);
    queue_ = nullptr;
    releaseProgram(program_);
    program_ = nullptr; ctx_ = nullptr; geometryKey_ = std::make_tuple(0, 0);
  }
  void bindOwn() { if (!program_ || !program_->own) bind(nullptr, ownDevice_); }
  void bindHost(cl_command_queue queue) {
    cl_context ctx = nullptr; cl_device_id device = nullptr;
    ck(cl().clGetCommandQueueInfo(queue, CL_QUEUE_CONTEXT, sizeof(ctx), &ctx, nullptr), "host queue context");
    ck(cl().clGetCommandQueueInfo(queue, CL_QUEUE_DEVICE, sizeof(device), &device, nullptr), "host queue device");
    if (program_ && !program_->own && ctx_ == ctx && device_ == device) return;
    bind(ctx, device);
  }

  void clear() {
    outputs_.clear(); temporals_.clear(); hostFrames_.clear(); planes_.clear(); planeOrder_.clear();
    for (auto& kv : flows_) retire(kv.second);
    flows_.clear(); flowOrder_.clear(); planeBytes_ = flowBytes_ = 0;
  }

  void render(const FcdRenderRequest& r, const float* const* frames, const uint64_t* keys, float* output) {
    validate(r);
    bindOwn();
    const int w = r.width, h = r.height, n = r.count;
    const size_t hw = size_t(w)*h;
    if (geometryKey_ != std::make_tuple(w, h)) { clear(); geometryKey_ = std::make_tuple(w, h); }
    std::vector<std::shared_ptr<FramePlanes>> window(n);
    for (int j = 0; j < n; ++j) window[j] = framePlanes(frames[j], keys ? keys[j] : 0, w, h);
    Buf restored = renderWindow(r, window);
    Buf hwc = temp(3*hw);
    launch("k_planes_to_hwc", hw, restored, hwc, int(hw));
    ck(cl().clEnqueueReadBuffer(queue_, hwc.m, CL_TRUE, 0, 3*hw*4, output, 0, nullptr, nullptr), "download");
    finish();
  }

  void denseFlowTest(const float* a, const float* b, int w, int h, int range, float* out) {
    bindOwn();
    const size_t hw = size_t(w)*h;
    Buf sa = temp(hw), sb = temp(hw);
    upload(a, sa, hw); upload(b, sb, hw);
    Buf f = denseClgtv(sa, sb, w, h, range);
    ck(cl().clEnqueueReadBuffer(queue_, f.m, CL_TRUE, 0, 2*hw*4, out, 0, nullptr, nullptr), "download");
    finish();
  }
  void gaussianTest(const float* in, int channels, int w, int h, double sigma, float* out) {
    bindOwn();
    const size_t n = size_t(w)*h*channels;
    Buf s = temp(n); upload(in, s, n);
    Buf g = gaussian(s, channels, w, h, sigma);
    ck(cl().clEnqueueReadBuffer(queue_, g.m, CL_TRUE, 0, n*4, out, 0, nullptr, nullptr), "download");
    finish();
  }
  // ---------------------------------------------------- host OpenCL render
  // Mirrors the CUDA engine's host route (renderHostCuda): frames are matched
  // to retained frames by exact GPU byte comparison at the same frame index,
  // validated, and the output is written only after its finiteness check.
  struct Layout { int width, height, rowFloats, channels; };
  static Layout layout(const FcdHostImage& img, int w, int h) {
    require(img.buffer != nullptr && (img.channels == 3 || img.channels == 4), "host OpenCL image must be RGB/RGBA");
    require(img.row_bytes > 0 && img.row_bytes % 4 == 0 && img.row_bytes >= int64_t(w)*img.channels*4 && img.row_bytes/4 <= int64_t(INT_MAX),
            "host OpenCL image needs positive Float rowBytes");
    return Layout{w, h, int(img.row_bytes/4), img.channels};
  }
  static cl_mem mem(const FcdHostImage& img) { return static_cast<cl_mem>(img.buffer); }
  Buf flags(size_t count) {
    Buf b = temp(count);
    const cl_uint zero = 0;
    ck(cl().clEnqueueFillBuffer(queue_, b.m, &zero, sizeof(zero), 0, count*4, 0, nullptr, nullptr), "flag fill");
    return b;
  }
  void renderHostOpenCL(cl_command_queue hostQueue, const FcdRenderRequest& r, const FcdHostImage* inputs,
                        const int32_t* frameIndex, const FcdHostImage& output, bool outputPremult, uint32_t& fresh) {
    validate(r);
    bindHost(hostQueue);
    // The engine works on its own in-order queue in the host's context; the
    // host's queue may still be producing the inputs.
    ck(cl().clFinish(hostQueue), "host queue");
    const int w = r.width, h = r.height, n = r.count;
    const size_t hw = size_t(w)*h;
    if (geometryKey_ != std::make_tuple(w, h)) { clear(); geometryKey_ = std::make_tuple(w, h); }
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
    // Speculative exact output reuse, accepted only if every byte comparison
    // passes; otherwise the full path below overwrites the output.
    Buf speculative;
    if (std::all_of(candidate.begin(), candidate.end(), [](int k) { return k >= 0; })) {
      std::vector<std::shared_ptr<FramePlanes>> guess(n);
      for (int j = 0; j < n; ++j) guess[j] = hostFrames_[size_t(candidate[j])].planes;
      const std::string key = outputSignature(temporalSignature(r, guess), r);
      for (auto& entry : outputs_) if (!key.empty() && entry.key == key) { speculative = entry.data; break; }
    }
    const Layout lo = layout(output, w, h), la = layouts[r.center];
    auto publish = [&](const Buf& restored) {
      launch("k_planes_to_host", hw, restored, mem(output), lo.width, lo.height, lo.rowFloats, lo.channels,
             mem(inputs[r.center]), la.rowFloats, la.channels);
    };
    Buf counts = flags(size_t(3)*n);
    for (int j = 0; j < n; ++j) {
      const bool requireOpaque = inputs[j].premultiplied || (j == r.center && outputPremult);
      const Buf planes = candidate[j] >= 0 ? hostFrames_[size_t(candidate[j])].planes->rgb : counts;
      const Layout& l = layouts[j];
      launch("k_host_examine", hw, mem(inputs[j]), l.width, l.height, l.rowFloats, l.channels, planes, counts, j,
             candidate[j] >= 0 ? 1 : 0, requireOpaque ? 1 : 0);
    }
    if (speculative.m) publish(speculative);
    std::vector<cl_uint> c(size_t(3)*n);
    ck(cl().clEnqueueReadBuffer(queue_, counts.m, CL_TRUE, 0, c.size()*4, c.data(), 0, nullptr, nullptr), "examine readback");
    finish();
    for (int j = 0; j < n; ++j) {
      require(c[3*j+1] == 0, "nonfinite RGB input");
      require(c[3*j+2] == 0, "premultiplied RGBA requires opaque alpha on every temporal input");
    }
    if (speculative.m) {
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
      f->rgb = persistent(3*hw); if (!lean(hw)) f->working = persistent(3*hw); f->key = ++hostKeyCounter_; f->owner = this;
      const Layout& l = layouts[j];
      launch("k_host_to_planes", hw, mem(inputs[j]), l.width, l.height, l.rowFloats, l.channels, f->rgb);
      if (f->working.m) color(f->rgb, f->working, hw, false);
      added.push_back(HostFrame{f, frameIndex[j], inputs[j].premultiplied, ++hostAge_});
      window[j] = f;
    }
    for (auto it = stale.rbegin(); it != stale.rend(); ++it) hostFrames_.erase(hostFrames_.begin()+long(*it));
    for (auto& frame : added) hostFrames_.push_back(frame);
    Buf restored = renderWindow(r, window);
    Buf bad = flags(1);
    launch("k_count_nonfinite", 3*hw, restored, bad, int(3*hw));
    cl_uint badHost = 0;  // blocking read; scratch (restored) stays reserved until published
    ck(cl().clEnqueueReadBuffer(queue_, bad.m, CL_TRUE, 0, 4, &badHost, 0, nullptr, nullptr), "output check readback");
    require(badHost == 0, "nonfinite engine output");
    // Pass 3: publish into the host output buffer.
    publish(restored);
    finish();
    trimHostFrames(n);
  }
  void trimHostFrames(int window) {
    const auto [w, h] = geometryKey_;
    const size_t limit = size_t(window)+(lean(size_t(w)*size_t(h)) ? 1 : 2);
    while (hostFrames_.size() > limit) {
      size_t oldest = 0;
      for (size_t k = 1; k < hostFrames_.size(); ++k) if (hostFrames_[k].age < hostFrames_[oldest].age) oldest = k;
      hostFrames_.erase(hostFrames_.begin()+long(oldest));
    }
  }
  // Test entry: a separate context and queue on the engine's device, kept for
  // the engine's lifetime, stand in for the host; THWC RGB frames become OFX
  // bottom-up RGBA buffers there.
  struct TestHost {
    cl_context ctx = nullptr; cl_command_queue queue = nullptr;
    ~TestHost() { if (queue) cl().clReleaseCommandQueue(queue); if (ctx) cl().clReleaseContext(ctx); }
  };
  std::unique_ptr<TestHost> testHost_;
  void testHostOpenCL(const FcdRenderRequest& r, const float* const* frames, const int32_t* frameIndex, float* output, uint32_t& fresh) {
    validate(r);
    auto& c = cl();
    const int w = r.width, h = r.height, n = r.count;
    const size_t hw = size_t(w)*h;
    cl_int e = 0;
    if (!testHost_) {
      auto t = std::make_unique<TestHost>();
      t->ctx = c.clCreateContext(nullptr, 1, &ownDevice_, nullptr, nullptr, &e); ck(e, "test context");
      t->queue = c.clCreateCommandQueue(t->ctx, ownDevice_, 0, &e); ck(e, "test queue");
      testHost_ = std::move(t);
    }
    cl_context hostCtx = testHost_->ctx;
    cl_command_queue hostQueue = testHost_->queue;
    std::vector<cl_mem> images;
    struct Images { std::vector<cl_mem>& v; ~Images() { for (auto m : v) cl().clReleaseMemObject(m); } } releaseImages{images};
    for (int j = 0; j <= n+1; ++j) {  // n inputs, the output, staging
      images.push_back(c.clCreateBuffer(hostCtx, CL_MEM_READ_WRITE, j <= n ? hw*16 : 3*hw*4, nullptr, &e)); ck(e, "test image");
    }
    bindHost(hostQueue);
    const Buf staging{images[size_t(n)+1], 3*hw};
    for (int j = 0; j <= n; ++j) {
      if (j < n) upload(frames[j], staging, 3*hw);
      launch("k_wrap_test_image", hw, staging, images[size_t(j)], w, h, j < n ? 1 : 0);
    }
    ck(c.clFinish(queue_), "test wrap");
    std::vector<FcdHostImage> inputs;
    for (int j = 0; j < n; ++j) inputs.push_back(FcdHostImage{images[size_t(j)], int64_t(w)*16, 4, 0});
    const FcdHostImage out{images[size_t(n)], int64_t(w)*16, 4, 0};
    renderHostOpenCL(hostQueue, r, inputs.data(), frameIndex, out, false, fresh);
    std::vector<float> rgba(hw*4);
    ck(c.clEnqueueReadBuffer(queue_, images[size_t(n)], CL_TRUE, 0, hw*16, rgba.data(), 0, nullptr, nullptr), "test download");
    for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
      const float* px = rgba.data() + (size_t(h-1-y)*w + x)*4;
      float* dp = output + (size_t(y)*w+x)*3; dp[0] = px[0]; dp[1] = px[1]; dp[2] = px[2];
    }
  }

  void stats(uint64_t* v, size_t count) {
    const uint64_t s[] = {counters_.planeHits, counters_.planeMisses, counters_.flowHits, counters_.flowMisses,
                          planeBytes_, flowBytes_, counters_.outputHits, counters_.temporalHits, 0, 0};
    for (size_t i = 0; i < count && i < sizeof(s)/sizeof(s[0]); ++i) v[i] = s[i];
  }
  void trim() {
    if (!queue_) return;
    cl().clFinish(queue_);
    releaseScratch();
    for (auto& kv : pool_) cl().clReleaseMemObject(kv.second);
    pool_.clear();
    for (auto& kv : texPool_) cl().clReleaseMemObject(kv.second);
    texPool_.clear();
  }
  void guard() { if (queue_) cl().clFinish(queue_); releaseScratch(); }

 private:
  cl_device_id ownDevice_ = nullptr, device_ = nullptr;
  cl_context ctx_ = nullptr;
  cl_command_queue queue_ = nullptr;
  Program* program_ = nullptr;
  std::map<std::string, cl_kernel> kernels_;
  std::string identity_;
  std::tuple<int, int> geometryKey_{0, 0};
  struct Counters { uint64_t planeHits = 0, planeMisses = 0, flowHits = 0, flowMisses = 0, outputHits = 0, temporalHits = 0; } counters_;
  // Scratch buffers: an in-order queue lets a buffer be reused by any later
  // command once its last reader has been enqueued.
  std::multimap<size_t, cl_mem> pool_;
  std::vector<Buf> inUse_;
  std::multimap<std::pair<int, int>, cl_mem> texPool_;
  std::vector<std::tuple<int, int, cl_mem>> texInUse_;
  std::map<uint64_t, std::shared_ptr<FramePlanes>> planes_;
  std::vector<HostFrame> hostFrames_;
  uint64_t hostAge_ = 0, hostKeyCounter_ = 0;
  std::list<uint64_t> planeOrder_;
  std::map<std::tuple<uint64_t, uint64_t, int>, Buf> flows_;
  std::list<std::tuple<uint64_t, uint64_t, int>> flowOrder_;
  std::set<std::tuple<uint64_t, uint64_t, int>> usedFlows_;
  std::map<std::pair<int, int>, Buf> coordinateCache_;
  size_t planeBytes_ = 0, flowBytes_ = 0;
  struct Cached { std::string key; Buf data; };
  using ResultCache = std::list<Cached>;
  ResultCache outputs_, temporals_;
  static constexpr size_t kPoolBudget = size_t(512) << 20;
  static bool lean(size_t hw) { return 3*hw*4 > (size_t(48) << 20); }
  size_t planeBudget(size_t hw) const { return size_t(13)*(lean(hw) ? 3 : 6)*hw*4; }
  size_t flowBudget(size_t hw) const { return size_t(12)*(lean(hw) ? 2*size_t(hw/4) : 2*hw)*4; }
  size_t resultLimit(size_t hw) const { return lean(hw) ? 1 : 3; }

  void validate(const FcdRenderRequest& r) const {
    require(r.width > 1 && r.height > 1 && r.width <= 16384 && r.height <= 16384 && r.count >= 1 && r.count <= 11 &&
            r.center >= 0 && r.center < r.count, "invalid render geometry");
    require(r.motion_range >= 0 && r.motion_range <= 2 && r.detail >= 0 && r.detail <= 1 &&
            std::isfinite(r.luma) && r.luma >= 0 && std::isfinite(r.chroma) && r.chroma >= 0 &&
            std::isfinite(r.motion) && r.motion >= 0, "invalid controls");
  }

  // --------------------------------------------------------- profiling
  // Development: FCD_OPENCL_PROFILE=<file> times every kernel and copy on the
  // device and appends the totals per name to the file when the engine ends.
  const char* profile_ = std::getenv("FCD_OPENCL_PROFILE");
  // Development: FCD_OPENCL_SEPARATE_LAGS=1 runs the temporal lags as separate
  // passes (temporal_accumulate_kernel), the CUDA engine's structure.
  const bool separateLags_ = std::getenv("FCD_OPENCL_SEPARATE_LAGS") != nullptr;
  std::vector<std::pair<const char*, cl_event>> events_;
  std::map<std::string, std::pair<uint64_t, uint64_t>> profileTotals_;  // name: count, ns
  cl_event* event(const char* name) {
    if (!profile_) return nullptr;
    events_.emplace_back(name, nullptr);
    return &events_.back().second;
  }
  void collectProfile() {
    for (auto& [name, ev] : events_) {
      if (!ev) continue;
      cl_ulong start = 0, end = 0;
      cl().clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_START, sizeof(start), &start, nullptr);
      cl().clGetEventProfilingInfo(ev, CL_PROFILING_COMMAND_END, sizeof(end), &end, nullptr);
      auto& t = profileTotals_[name]; ++t.first; t.second += end - start;
      cl().clReleaseEvent(ev);
    }
    events_.clear();
  }
  void writeProfile() {
    if (!profile_ || profileTotals_.empty()) return;
    FILE* f = std::fopen(profile_, "ab");
    if (!f) return;
    for (auto& [name, t] : profileTotals_) std::fprintf(f, "%s\t%llu\t%.3f\n", name.c_str(), (unsigned long long)t.first, double(t.second)*1e-6);
    std::fclose(f);
  }

  // ---------------------------------------------------------- launching
  cl_kernel kernel(const char* name) {
    auto it = kernels_.find(name);
    if (it != kernels_.end()) return it->second;
    cl_int e = 0; cl_kernel k = cl().clCreateKernel(program_->program, name, &e); ck(e, name);
    kernels_[name] = k;
    return k;
  }
  void setArg(cl_kernel k, cl_uint i, const Buf& b) { ck(cl().clSetKernelArg(k, i, sizeof(cl_mem), &b.m), "argument"); }
  void setArg(cl_kernel k, cl_uint i, cl_mem m) { ck(cl().clSetKernelArg(k, i, sizeof(cl_mem), &m), "argument"); }
  void setArg(cl_kernel k, cl_uint i, int v) { ck(cl().clSetKernelArg(k, i, sizeof(int), &v), "argument"); }
  void setArg(cl_kernel k, cl_uint i, float v) { ck(cl().clSetKernelArg(k, i, sizeof(float), &v), "argument"); }
  void setArgs(cl_kernel, cl_uint) {}
  template <class T, class... R> void setArgs(cl_kernel k, cl_uint i, const T& v, const R&... rest) { setArg(k, i, v); setArgs(k, i+1, rest...); }
  template <class... A> void launch(const char* name, size_t n, const A&... args) {
    cl_kernel k = kernel(name);
    setArgs(k, 0, args...);
    enqueue(k, name, n);
  }
  void enqueue(cl_kernel k, const char* name, size_t n) {
    const size_t global = std::max<size_t>(kGroup, (n + kGroup - 1)/kGroup*kGroup), local = kGroup;
    ck(cl().clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &global, &local, 0, nullptr, event(name)), name);
  }
  void launchSingle(const char* name, const Buf& x, const Buf& total, int n) {
    cl_kernel k = kernel(name);
    setArgs(k, 0, x, total, n);
    const size_t one = 1;
    ck(cl().clEnqueueNDRangeKernel(queue_, k, 1, nullptr, &one, &one, 0, nullptr, event(name)), name);
  }

  // ------------------------------------------------------------ memory
  cl_mem allocate(size_t floats) {
    cl_int e = 0; cl_mem m = cl().clCreateBuffer(ctx_, CL_MEM_READ_WRITE, floats*4, nullptr, &e); ck(e, "allocation");
    return m;
  }
  Buf temp(size_t floats) {
    floats = std::max<size_t>(floats, 4);
    Buf b{nullptr, floats};
    auto it = pool_.find(floats);
    if (it != pool_.end()) { b.m = it->second; pool_.erase(it); } else b.m = allocate(floats);
    inUse_.push_back(b);
    return b;
  }
  void recycle(const Buf& b) {
    if (!b.m) return;
    for (size_t i = 0; i < inUse_.size(); ++i)
      if (inUse_[i].m == b.m) { pool_.emplace(inUse_[i].floats, b.m); inUse_.erase(inUse_.begin()+long(i)); return; }
  }
  Buf persistent(size_t floats) {
    floats = std::max<size_t>(floats, 4);
    auto it = pool_.find(floats);
    if (it != pool_.end()) { Buf b{it->second, floats}; pool_.erase(it); return b; }
    return Buf{allocate(floats), floats};
  }
  void retire(Buf& b) { if (b.m) pool_.emplace(b.floats, b.m); b = Buf{}; }
  void releaseScratch() {
    for (auto& b : inUse_) pool_.emplace(b.floats, b.m);
    inUse_.clear();
    for (auto& t : texInUse_) texPool_.emplace(std::make_pair(std::get<0>(t), std::get<1>(t)), std::get<2>(t));
    texInUse_.clear();
    size_t total = 0;
    for (auto& kv : pool_) total += kv.first*4;
    while (total > kPoolBudget && !pool_.empty()) {
      auto largest = std::prev(pool_.end());
      total -= largest->first*4; cl().clReleaseMemObject(largest->second); pool_.erase(largest);
    }
  }
  void releaseAll() {
    if (queue_) cl().clFinish(queue_);
    clear();
    for (auto& kv : coordinateCache_) retire(kv.second);
    coordinateCache_.clear();
    releaseScratch();
    for (auto& kv : pool_) cl().clReleaseMemObject(kv.second);
    pool_.clear();
    for (auto& kv : texPool_) cl().clReleaseMemObject(kv.second);
    texPool_.clear();
  }
  void finish() { ck(cl().clFinish(queue_), "execution"); collectProfile(); releaseScratch(); }
  void upload(const float* host, const Buf& b, size_t floats) {
    ck(cl().clEnqueueWriteBuffer(queue_, b.m, CL_TRUE, 0, floats*4, host, 0, nullptr, nullptr), "upload");
  }
  void copy(const Buf& from, const Buf& to, size_t floats) {
    ck(cl().clEnqueueCopyBuffer(queue_, from.m, to.m, 0, 0, floats*4, 0, nullptr, event("buffer copy")), "copy");
  }
  void fill(const Buf& b, size_t count, float value) { launch("k_fill", count, b, int(count), value); }
  Buf zeros(size_t count) { Buf z = temp(count); fill(z, count, 0.f); return z; }
  void color(const Buf& in, const Buf& out, size_t hw, bool inverse) { launch("color_kernel", hw, in, out, int(hw), inverse ? 1 : 0); }
  // R32F image of plane `offset` floats into `src`, sampled with linear filtering.
  // Development: FCD_OPENCL_HALF_TEXTURES (bits: 1 frame planes, 2 flow fields,
  // 4 pyramid/warp images) stores those textures as R16F instead.
  const int halfTextures_ = std::getenv("FCD_OPENCL_HALF_TEXTURES") ? std::atoi(std::getenv("FCD_OPENCL_HALF_TEXTURES")) : 0;
  cl_mem texture(const Buf& src, size_t offset, int w, int h, int kind = 0) {
    const bool half = (halfTextures_ & kind) != 0;
    const int key = half ? -w : w;  // pool key: negative width for R16F
    cl_mem img = nullptr;
    auto it = texPool_.find(std::make_pair(key, h));
    if (it != texPool_.end()) { img = it->second; texPool_.erase(it); }
    else {
      cl_image_format f{CL_R, half ? cl_channel_type(CL_HALF_FLOAT) : cl_channel_type(CL_FLOAT)};
      cl_image_desc d{}; d.image_type = CL_MEM_OBJECT_IMAGE2D; d.image_width = size_t(w); d.image_height = size_t(h);
      cl_int e = 0; img = cl().clCreateImage(ctx_, half ? CL_MEM_READ_WRITE : CL_MEM_READ_ONLY, &f, &d, nullptr, &e); ck(e, "image");
    }
    if (half) launch("k_buffer_to_image", size_t(w)*h, src, int(offset), img, w, h);
    else {
      const size_t origin[3] = {0, 0, 0}, region[3] = {size_t(w), size_t(h), 1};
      ck(cl().clEnqueueCopyBufferToImage(queue_, src.m, img, offset*4, origin, region, 0, nullptr, event("image copy")), "image copy");
    }
    texInUse_.emplace_back(key, h, img);
    return img;
  }
  void recycleTextures() {
    for (auto& t : texInUse_) texPool_.emplace(std::make_pair(std::get<0>(t), std::get<1>(t)), std::get<2>(t));
    texInUse_.clear();
  }

  // ------------------------------------------------------------ caches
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
  Buf cached(ResultCache& cache, const std::string& key) {
    if (key.empty()) return Buf{};
    for (auto it = cache.begin(); it != cache.end(); ++it)
      if (it->key == key) { cache.splice(cache.begin(), cache, it); return cache.front().data; }
    return Buf{};
  }
  void remember(ResultCache& cache, const std::string& key, const Buf& value, size_t floats, size_t limit) {
    if (key.empty() || limit == 0) return;
    Buf kept = persistent(floats);
    copy(value, kept, floats);
    cache.push_front(Cached{key, kept});
    while (cache.size() > limit) { retire(cache.back().data); cache.pop_back(); }
  }
  bool isCached(const Buf& b) const {
    for (auto& kv : flows_) if (kv.second.m == b.m) return true;
    return false;
  }

  std::shared_ptr<FramePlanes> framePlanes(const float* hwc, uint64_t key, int w, int h) {
    if (key) {
      auto it = planes_.find(key);
      if (it != planes_.end()) { ++counters_.planeHits; planeOrder_.remove(key); planeOrder_.push_back(key); return it->second; }
    }
    ++counters_.planeMisses;
    const size_t hw = size_t(w)*h;
    auto f = std::make_shared<FramePlanes>();
    Buf staging = temp(3*hw);
    upload(hwc, staging, 3*hw);
    f->rgb = persistent(3*hw); if (!lean(hw)) f->working = persistent(3*hw); f->key = key; f->owner = this;
    launch("k_hwc_to_planes", hw, staging, f->rgb, int(hw));
    recycle(staging);
    if (f->working.m) color(f->rgb, f->working, hw, false);
    if (key) {
      planes_[key] = f; planeOrder_.push_back(key); planeBytes_ += (f->working.m ? 6 : 3)*hw*4;
      while (planeBytes_ > planeBudget(hw) && planeOrder_.size() > 1) {
        auto old = planeOrder_.front(); planeOrder_.pop_front(); planeBytes_ -= (planes_[old]->working.m ? 6 : 3)*hw*4; planes_.erase(old);
      }
    }
    return f;
  }

  // ------------------------------------------------------------ render
  Buf renderWindow(const FcdRenderRequest& r, const std::vector<std::shared_ptr<FramePlanes>>& window) {
    const int w = r.width, h = r.height, n = r.count, c = r.center;
    const size_t hw = size_t(w)*h;
    const std::string temporalKey = temporalSignature(r, window), outputKey = outputSignature(temporalKey, r);
    Buf hit = cached(outputs_, outputKey);
    if (hit.m) { ++counters_.outputHits; return hit; }
    Buf cachedTarget = cached(temporals_, temporalKey);
    if (cachedTarget.m) ++counters_.temporalHits;
    std::map<int, Buf> live;
    auto workingOf = [&](int j) -> Buf {
      if (window[j]->working.m) return window[j]->working;
      auto it = live.find(j);
      if (it != live.end()) return it->second;
      Buf b = temp(3*hw);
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
    auto field = [&](int frame, int direction) -> Buf {
      const int neighbour = frame + direction;
      if (neighbour < 0 || neighbour >= n) return zeros(2*hw);
      return flowField(*window[frame], *window[neighbour], w, h, r.motion_range,
                       [&] { return workingOf(frame); }, [&] { return workingOf(neighbour); });
    };
    Buf target = cachedTarget;
    if (!cachedTarget.m && !lean(hw) && !separateLags_) {
      // Fused lags (temporal_direction_kernel): every frame's working planes
      // are resident here, so all five lags of a direction can be sampled at once.
      const float luma = float(r.luma*.001), chroma = float(r.chroma*.001), motion = float(r.motion*.5);
      Buf ones = temp(2*hw); fill(ones, 2*hw, 1.f);
      Buf acc = window[c]->working, sums = ones, normalized;
      for (int sign : {-1, 1}) {
        // Fields first: computing a field recycles every texture in use.
        std::vector<Buf> fields;
        for (int lag = 1; lag <= 5; ++lag) fields.push_back(field(std::max(0, std::min(n-1, c+sign*(lag-1))), sign));
        const cl_mem cy = texture(window[c]->working, 0, w, h, 1);
        std::vector<cl_mem> images;
        for (int lag = 1; lag <= 5; ++lag) {
          const Buf& f = fields[size_t(lag-1)];
          const Buf& nb = window[std::min(n-1, std::max(0, c+sign*lag))]->working;
          for (cl_mem t : {texture(f, 0, w, h, 2), texture(f, hw, w, h, 2), texture(nb, 0, w, h, 1), texture(nb, hw, w, h, 1), texture(nb, 2*hw, w, h, 1)})
            images.push_back(t);
        }
        const bool last = sign == 1;
        Buf result = temp(3*hw), weights = last ? Buf{} : temp(2*hw);
        cl_kernel k = kernel("temporal_direction_kernel");
        cl_uint a = 0;
        setArg(k, a++, cy);
        for (cl_mem t : images) setArg(k, a++, t);
        setArgs(k, a, acc, sums, result, last ? result : weights, last ? 1 : 0, w, h);
        a += 7;
        for (int lag = 1; lag <= 5; ++lag) setArg(k, a++, float(std::pow(.95, lag+1)));
        setArgs(k, a, luma, chroma, motion);
        enqueue(k, "temporal_direction_kernel", hw);
        recycleTextures();
        for (auto& f : fields) if (!isCached(f)) recycle(f);
        if (acc.m != window[c]->working.m) recycle(acc);
        recycle(sums);
        if (last) normalized = result; else { acc = result; sums = weights; }
      }
      target = temp(3*hw);
      color(normalized, target, hw, true);
      recycle(normalized);
      remember(temporals_, temporalKey, target, 3*hw, resultLimit(hw));
    } else if (!cachedTarget.m) {
      Buf acc = temp(3*hw), sums = temp(2*hw);
      Buf centreWorking = workingOf(c);
      copy(centreWorking, acc, 3*hw);
      fill(sums, 2*hw, 1.f);
      const float luma = float(r.luma*.001), chroma = float(r.chroma*.001), motion = float(r.motion*.5);
      for (int sign : {-1, 1}) {
        Buf positions = zeros(2*hw);
        for (int lag = 1; lag <= 5; ++lag) {
          const int nid = std::min(n-1, std::max(0, c+sign*lag));
          const int fid = std::max(0, std::min(n-1, c+sign*(lag-1)));
          Buf f = field(fid, sign);
          Buf nextPositions = temp(2*hw), nextAcc = temp(3*hw), nextSums = temp(2*hw);
          temporalLag(f, workingOf(nid), centreWorking, positions, acc, sums, nextPositions, nextAcc, nextSums, w, h,
                      lag == 1, float(std::pow(.95, lag+1)), luma, chroma, motion);
          recycle(positions); recycle(acc); recycle(sums);
          if (!isCached(f)) recycle(f);
          positions = nextPositions; acc = nextAcc; sums = nextSums;
          releaseExcept({c, nid});
        }
        recycle(positions);
      }
      Buf normalized = temp(3*hw);
      launch("k_normalize", hw, acc, sums, normalized, int(hw));
      target = temp(3*hw);
      color(normalized, target, hw, true);
      recycle(acc); recycle(sums); recycle(normalized);
      releaseExcept({});
      remember(temporals_, temporalKey, target, 3*hw, resultLimit(hw));
    }
    Buf correction = temp(3*hw);
    const Buf source = window[c]->rgb;
    launch("k_subtract", 3*hw, target, source, correction, int(3*hw));
    if (!cachedTarget.m) recycle(target);
    Buf detail = correction;
    if (r.detail > 0) {
      detail = gaussian(correction, 3, w, h, detailSigma(h, w, r.detail, r.legacy_detail != 0));
      if (detail.m != correction.m) recycle(correction);
    }
    Buf restored = temp(3*hw);
    launch("k_restore", 3*hw, source, detail, restored, int(3*hw));
    recycle(detail);
    if (lean(hw)) {
      for (auto it = flows_.begin(); it != flows_.end();) {
        if (usedFlows_.count(it->first)) { ++it; continue; }
        flowBytes_ -= 2*size_t(w/2)*size_t(h/2)*4; flowOrder_.remove(it->first); retire(it->second); it = flows_.erase(it);
      }
    }
    remember(outputs_, outputKey, restored, 3*hw, resultLimit(hw));
    return restored;
  }

  template <class WorkA, class WorkB>
  Buf flowField(const FramePlanes& a, const FramePlanes& b, int w, int h, int range, WorkA&& workA, WorkB&& workB) {
    const auto key = std::make_tuple(a.key, b.key, range);
    const bool cacheable = a.key && b.key;
    const size_t hw = size_t(w)*h;
    const bool reduced = lean(hw);
    const int rw = w/2, rh = h/2;
    const size_t stored = reduced ? 2*size_t(rw)*rh : 2*hw;
    if (cacheable) {
      usedFlows_.insert(key);
      auto it = flows_.find(key);
      if (it != flows_.end()) {
        ++counters_.flowHits; flowOrder_.remove(key); flowOrder_.push_back(key);
        return reduced ? upscaleFlow(it->second, rw, rh, w, h) : it->second;
      }
    }
    ++counters_.flowMisses;
    const Buf la = workA(), lb = workB();
    int fw = 0, fh = 0;
    Buf f = reduced ? denseClgtvReduced(la, lb, w, h, range, fw, fh) : denseClgtv(la, lb, w, h, range);
    require(!reduced || (fw == rw && fh == rh), "unexpected reduced flow geometry");
    if (!cacheable) {
      if (!reduced) return f;
      Buf full = upscaleFlow(f, rw, rh, w, h); recycle(f); return full;
    }
    Buf kept = persistent(stored);
    copy(f, kept, stored);
    recycle(f);
    flows_[key] = kept; flowOrder_.push_back(key); flowBytes_ += stored*4;
    while (flowBytes_ > flowBudget(hw) && flowOrder_.size() > 1) {
      auto old = flowOrder_.front(); flowOrder_.pop_front();
      if (usedFlows_.count(old)) { flowOrder_.push_back(old); if (flowOrder_.front() == key) break; continue; }
      retire(flows_[old]); flows_.erase(old); flowBytes_ -= stored*4;
    }
    return reduced ? upscaleFlow(kept, rw, rh, w, h) : kept;
  }

  Buf coordinates(int size, bool flow) {
    auto key = std::make_pair(size, int(flow));
    auto it = coordinateCache_.find(key);
    if (it != coordinateCache_.end()) return it->second;
    Buf b = persistent(size_t(size));
    launch("k_resize_coordinates", size_t(size), b, size, flow ? 1 : 0);
    coordinateCache_[key] = b;
    return b;
  }
  Buf resize(const Buf& src, int planes, int sw, int sh, int dw, int dh, bool flowCoordinates) {
    const Buf xs = coordinates(dw, flowCoordinates), ys = coordinates(dh, flowCoordinates);
    Buf out = temp(size_t(planes)*dw*dh);
    for (int p = 0; p < planes; ++p) {
      cl_mem t = texture(src, size_t(p)*sw*sh, sw, sh, flowCoordinates ? 2 : 4);
      Buf plane = p == 0 ? out : temp(size_t(dw)*dh);
      launch("k_sample_separable", size_t(dw)*dh, t, xs, ys, plane, dw, dh);
      if (p) {  // OpenCL buffers have no pointer offsets: copy plane p into place
        ck(cl().clEnqueueCopyBuffer(queue_, plane.m, out.m, 0, size_t(p)*dw*dh*4, size_t(dw)*dh*4, 0, nullptr, event("buffer copy")), "plane copy");
        recycle(plane);
      }
    }
    recycleTextures();
    return out;
  }
  Buf median3(const Buf& src, int planes, int w, int h) {
    Buf out = temp(size_t(planes)*w*h);
    launch("k_median3", size_t(planes)*w*h, src, out, w, h, planes);
    return out;
  }
  Buf rofTexture(const Buf& image, int w, int h) {
    const size_t hw = size_t(w)*h;
    Buf dual = zeros(2*hw), result;
    for (int step = 0; step < 5; ++step) {
      const bool final_ = step == 4;
      Buf out = temp(hw);
      launch("rof_reconstruction_kernel", hw, image, dual, out, w, h, .5f, .25f, final_ ? 1 : 0);
      if (!final_) {
        Buf next = temp(2*hw);
        launch("rof_dual_beta_kernel", hw, out, dual, next, w, h, .25f);
        recycle(dual); recycle(out);
        dual = next;
      } else result = out;
    }
    recycle(dual);
    return result;
  }
  Buf upscaleFlow(const Buf& flow, int w, int h, int nw, int nh) {
    const float sx = float(double(nw)/w), sy = float(double(nh)/h);
    Buf out = temp(2*size_t(nw)*nh);
    if (nw == 2*w && nh == 2*h) { launch("k_upscale_replicate", 2*size_t(nw)*nh, flow, out, w, h, nw, nh, sx, sy); return out; }
    Buf resized = resize(flow, 2, w, h, nw, nh, true);
    launch("k_scale_flow", 2*size_t(nw)*nh, resized, out, nw*nh, sx, sy);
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
  Buf denseClgtv(const Buf& centre, const Buf& neighbour, int W, int H, int range) {
    int fw = 0, fh = 0;
    Buf flow = denseClgtvReduced(centre, neighbour, W, H, range, fw, fh);
    Buf full = upscaleFlow(flow, fw, fh, W, H);
    recycle(flow);
    return full;
  }
  Buf denseClgtvReduced(const Buf& centre, const Buf& neighbour, int W, int H, int range, int& fwOut, int& fhOut) {
    const int rw = W/2, rh = H/2;
    require(rw >= 1 && rh >= 1, "reduced detail motion requires at least 2x2 input");
    Buf c = resize(centre, 1, W, H, rw, rh, false), nb = resize(neighbour, 1, W, H, rw, rh, false);
    std::vector<Buf> pa{median3(c, 1, rw, rh)}, pb{median3(nb, 1, rw, rh)};
    recycle(c); recycle(nb);
    auto sizes = pyramidSizes(rh, rw, range);
    for (size_t i = 1; i < sizes.size(); ++i) {
      pa.push_back(resize(pa.back(), 1, sizes[i-1].second, sizes[i-1].first, sizes[i].second, sizes[i].first, false));
      pb.push_back(resize(pb.back(), 1, sizes[i-1].second, sizes[i-1].first, sizes[i].second, sizes[i].first, false));
    }
    Buf flow;
    int fw = 0, fh = 0;
    for (int level = int(sizes.size())-1; level >= 0; --level) {
      const int h = sizes[level].first, w = sizes[level].second;
      const size_t hw = size_t(w)*h;
      Buf source = rofTexture(pa[level], w, h), target = rofTexture(pb[level], w, h);
      recycle(pa[level]); recycle(pb[level]);
      if (!flow.m) flow = zeros(2*hw);
      else { Buf old = flow; flow = upscaleFlow(old, fw, fh, w, h); recycle(old); }
      fw = w; fh = h;
      Buf dual = zeros(4*hw), diffusion = temp(hw);
      launch("diffuse_kernel", hw, source, diffusion, w, h);
      cl_mem targetTexture = texture(target, 0, w, h, 4);
      Buf matrices = temp(4*hw), rhs = temp(4*hw);
      for (int outer = 0; outer < 2; ++outer) {
        Buf aligned = temp(hw), linear = temp(3*hw);
        launch("k_raw_warp", hw, targetTexture, flow, aligned, w, h);
        launch("linearize_kernel", hw, source, aligned, flow, linear, w, h);
        launch("k_coefficients", hw, linear, diffusion, matrices, rhs, int(hw));
        recycle(aligned); recycle(linear);
        for (int inner = 0; inner < 6; ++inner) {
          const bool last = outer == 1 && inner == 5;
          Buf nextFlow = temp(2*hw);
          launch("primal_kernel", hw, flow, dual, matrices, rhs, nextFlow, w, h, .5f);
          if (!last) {
            Buf nextDual = temp(4*hw);
            launch("dual_kernel", hw, nextFlow, dual, matrices, nextDual, w, h, .5f);
            recycle(dual);
            dual = nextDual;
          }
          recycle(flow);
          flow = nextFlow;
        }
        Buf unfiltered = flow;
        flow = median3(unfiltered, 2, w, h);
        recycle(unfiltered);
      }
      recycleTextures();
      recycle(matrices); recycle(rhs);
      recycle(source); recycle(target); recycle(dual); recycle(diffusion);
    }
    fwOut = fw; fhOut = fh;
    return flow;
  }

  void temporalLag(const Buf& field, const Buf& neighbour, const Buf& centre, const Buf& prior, const Buf& acc,
                   const Buf& sums, const Buf& positions, const Buf& result, const Buf& weights, int w, int h, bool first,
                   float temporalWeight, float luma, float chroma, float motion) {
    const size_t hw = size_t(w)*h;
    cl_mem fx = texture(field, 0, w, h, 2), fy = texture(field, hw, w, h, 2), cy = texture(centre, 0, w, h, 1);
    cl_mem ny = texture(neighbour, 0, w, h, 1), nu = texture(neighbour, hw, w, h, 1), nv = texture(neighbour, 2*hw, w, h, 1);
    launch("temporal_accumulate_kernel", hw, fx, fy, cy, ny, nu, nv, prior, acc, sums, positions, result, weights,
           w, h, first ? 1 : 0, temporalWeight, luma, chroma, motion);
    recycleTextures();
  }

  // ----------------------------------------------------------- Gaussian
  static double detailSigma(int height, int width, double detail, bool legacy) {
    if (!legacy) return .1*std::pow(detail, 2.0)*std::sqrt(double(width)*double(height));
    const float power = std::pow(float(detail), 2.5f);  // the CUDA engine uses ucrtbase powf
    const float q = 8.0f*power;
    const float product = float(height)*q;
    return double(std::min(230.0f, product*0.0099f));
  }
  Buf coefficients(float sigma, int& taps) {
    const float squared = sigma*sigma;
    if (sigma < .01f || squared < .0001f) { taps = 1; Buf one = temp(1); fill(one, 1, 1.f); return one; }
    float tail = sigma/65536.0f;
    tail = float(double(tail)*2.5066282746310002);
    tail = std::log(tail);
    tail = -2.0f*tail;
    tail = std::sqrt(tail);
    const int radius = std::min(255, int(std::ceil(double(sigma*tail))));
    taps = 2*radius+1;
    const float denominator = squared+squared;
    const float inverse = 1.0f/denominator;
    Buf raw = temp(size_t(taps)), total = temp(1), weights = temp(size_t(taps));
    launch("k_gaussian_taps", size_t(taps), raw, taps, inverse);
    launchSingle("k_torch_sum", raw, total, taps);
    launch("k_divide_by_first", size_t(taps), raw, total, weights, taps);
    recycle(raw); recycle(total);
    return weights;
  }
  Buf convolve(const Buf& in, int planes, int iw, int ih, const Buf& weights, int taps, int stride, bool vertical, int& ow, int& oh) {
    ow = vertical ? iw : (iw-1)/stride+1;
    oh = vertical ? (ih-1)/stride+1 : ih;
    Buf out = temp(size_t(planes)*ow*oh);
    launch("k_convolve", size_t(planes)*ow*oh, in, out, weights, taps, iw, ih, ow, oh, stride, vertical ? 1 : 0, planes);
    return out;
  }
  Buf reconstruct(const Buf& in, int planes, int iw, int ih, int factor, int size, bool vertical) {
    const int ow = vertical ? iw : size, oh = vertical ? size : ih;
    Buf weights = temp(4*size_t(size)), out = temp(size_t(planes)*ow*oh);
    launch("k_reconstruct_weights", size_t(size), weights, size, factor, 1.0f/0.72f);
    launch("k_reconstruct_axis", size_t(planes)*ow*oh, in, out, weights, iw, ih, ow, oh, factor, vertical ? 1 : 0, planes, size);
    recycle(weights);
    return out;
  }
  Buf gaussian(const Buf& image, int planes, int W, int H, double sigmaIn) {
    const float sigma = float(sigmaIn);
    require(std::isfinite(sigma) && sigma >= 0 && sigma <= 595, "unsupported Gaussian sigma");
    const double s = double(sigma);
    if (s < .01) return image;
    const int candidate = std::max(1, std::min(8, int(s*3.14159265358979323846/3.5725898484791005)));
    const int factor = 1 << int(std::log2(double(candidate)));
    int w1, h1, w2, h2;
    if (factor == 1) {
      int taps; Buf k = coefficients(sigma, taps);
      Buf a = convolve(image, planes, W, H, k, taps, 1, false, w1, h1);
      Buf b = convolve(a, planes, w1, h1, k, taps, 1, true, w2, h2);
      recycle(a); recycle(k);
      return b;
    }
    const float pre = float(double(factor)*3.0348542798424325/3.14159265358979323846);
    const float negativePreSquared = float(-double(pre)*double(pre));
    const float compensated = float(s*s+double(negativePreSquared));
    const float scaled = compensated/float(factor*factor);
    const float residual = std::sqrt(scaled+(-.36f));
    int preTaps, resTaps;
    Buf preK = coefficients(pre, preTaps), resK = coefficients(residual, resTaps);
    Buf a = convolve(image, planes, W, H, preK, preTaps, factor, false, w1, h1);
    Buf b = convolve(a, planes, w1, h1, preK, preTaps, factor, true, w2, h2);
    recycle(a);
    int w3, h3, w4, h4;
    Buf c = convolve(b, planes, w2, h2, resK, resTaps, 1, false, w3, h3);
    recycle(b);
    Buf d = convolve(c, planes, w3, h3, resK, resTaps, 1, true, w4, h4);
    recycle(c);
    Buf e = reconstruct(d, planes, w4, h4, factor, H, true);
    recycle(d);
    Buf out = reconstruct(e, planes, w4, H, factor, W, false);
    recycle(e); recycle(preK); recycle(resK);
    return out;
  }
};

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
void fcd_engine_destroy(FcdEngine* engine) { delete engine; }
const char* fcd_engine_identity(FcdEngine* engine) { return engine->engine->identity().c_str(); }
void fcd_engine_clear(FcdEngine* engine) { std::lock_guard<std::mutex> lock(engine->mutex); engine->engine->clear(); }
void fcd_engine_trim(FcdEngine* engine) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try { engine->engine->trim(); } catch (...) {}
}
int fcd_engine_render(FcdEngine* engine, const FcdRenderRequest* request, const float* const* frames,
                      const uint64_t* keys, float* output, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try { engine->engine->render(*request, frames, keys, output); return 0; }
  catch (const std::exception& e) { try { engine->engine->guard(); engine->engine->clear(); } catch (...) {} fail(e, error, capacity); return 1; }
}
int fcd_engine_dense_flow(FcdEngine* engine, const float* source, const float* target, int32_t width, int32_t height,
                          int32_t range, float* flow, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try { engine->engine->denseFlowTest(source, target, width, height, range, flow); return 0; }
  catch (const std::exception& e) { try { engine->engine->guard(); } catch (...) {} fail(e, error, capacity); return 1; }
}
int fcd_engine_gaussian(FcdEngine* engine, const float* planes, int32_t channels, int32_t width, int32_t height,
                        double sigma, float* output, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try { engine->engine->gaussianTest(planes, channels, width, height, sigma, output); return 0; }
  catch (const std::exception& e) { try { engine->engine->guard(); } catch (...) {} fail(e, error, capacity); return 1; }
}
int fcd_engine_render_host_opencl(FcdEngine* engine, void* queue, const FcdRenderRequest* request,
                                  const FcdHostImage* inputs, const int32_t* frame_indices, const FcdHostImage* output,
                                  int32_t output_premultiplied, uint32_t* fresh_frames, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try {
    require(queue != nullptr, "host OpenCL render needs the host command queue");
    uint32_t fresh = 0;
    engine->engine->renderHostOpenCL(static_cast<cl_command_queue>(queue), *request, inputs, frame_indices, *output,
                                     output_premultiplied != 0, fresh);
    if (fresh_frames) *fresh_frames = fresh;
    return 0;
  } catch (const std::exception& e) { try { engine->engine->guard(); engine->engine->clear(); } catch (...) {} fail(e, error, capacity); return 1; }
}
int fcd_engine_test_host_opencl(FcdEngine* engine, const FcdRenderRequest* request, const float* const* frames,
                                const int32_t* frame_indices, float* output, uint32_t* fresh_frames,
                                char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  try {
    uint32_t fresh = 0;
    engine->engine->testHostOpenCL(*request, frames, frame_indices, output, fresh);
    if (fresh_frames) *fresh_frames = fresh;
    return 0;
  } catch (const std::exception& e) { try { engine->engine->guard(); engine->engine->clear(); } catch (...) {} fail(e, error, capacity); return 1; }
}
int fcd_engine_stats(FcdEngine* engine, uint64_t* values, size_t count) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  engine->engine->stats(values, count); return 0;
}

}  // extern "C"
