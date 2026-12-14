// Fabiocolor Deflicker in-process Metal engine. Every stage keeps the
// arithmetic of the engine's tensor prototype operation by operation.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "metal_engine.h"
#include "engine_sources.h"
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

namespace {

struct EngineError : std::runtime_error { using std::runtime_error::runtime_error; };
void require(bool ok, const std::string& message) { if (!ok) throw EngineError(message); }

struct Buf {
  id<MTLBuffer> buffer = nil;
  size_t floats = 0;
};

class Engine {
 public:
  struct FramePlanes { id<MTLBuffer> rgb = nil, working = nil; uint64_t key = 0; };
  struct HostFrame { std::shared_ptr<FramePlanes> planes; int frame = 0; int premultiplied = 0; uint64_t age = 0; };
  Engine() {
    device_ = MTLCreateSystemDefaultDevice();
    require(device_ != nil, "no Metal device");
    queue_ = [device_ newCommandQueue];
    require(queue_ != nil, "no Metal command queue");
    // Each source keeps its own fast-math and precision options.
    auto fused = compile(fcd_source_fused_sampling, false, false);
    auto math = compile(fcd_source_clgtv_math, true, true);
    auto linear = compile(fcd_source_clgtv_linearization, true, true);
    auto color = compile(fcd_source_rec709_color, true, true);
    auto engine = compile(fcd_source_engine_kernels, false, false);
    for (auto name : {"fused_pack", "median3_planes", "sample_separable", "sample_raw_flow", "temporal_lag"}) add(fused, name);
    for (auto name : {"clgtv_primal", "clgtv_dual", "rof_dual_update"}) add(math, name);
    for (auto name : {"flow_linearize", "flow_diffuse"}) add(linear, name);
    for (auto name : {"rec709_forward", "rec709_inverse"}) add(color, name);
    for (auto name : {"hwc_to_planes", "planes_to_hwc", "fill_value", "copy_values", "rof_reconstruct", "rof_final",
                      "clgtv_coefficients", "upscale_replicate", "scale_flow", "resize_coordinates", "reciprocal_pair",
                      "normalize_planes", "subtract_values", "restore_detail", "convolve_axis", "gaussian_taps",
                      "divide_by_first", "torch_full_sum", "reconstruct_weights", "reconstruct_axis", "host_examine",
                      "host_to_planes", "count_nonfinite", "planes_to_host"}) add(engine, name);
    alignment_ = [device_ minimumLinearTextureAlignmentForPixelFormat:MTLPixelFormatR32Float];
    identity_ = std::string("fcd-metal-engine-1:") + fcd_sources_sha256;
  }

  const std::string& identity() const { return identity_; }
  void clear() { outputs_.clear(); temporals_.clear(); hostFrames_.clear(); planes_.clear(); planeOrder_.clear(); flows_.clear(); flowOrder_.clear(); planeBytes_ = flowBytes_ = 0; }

  // ---------------------------------------------------------------- render
  void render(const FcdRenderRequest& r, const float* const* frames, const uint64_t* keys, float* output) {
    require(r.width > 0 && r.height > 0 && r.count >= 1 && r.count <= 11 && r.center >= 0 && r.center < r.count,
            "invalid render geometry");
    require(r.motion_range >= 0 && r.motion_range <= 2 && r.detail >= 0 && r.detail <= 1, "invalid controls");
    const int w = r.width, h = r.height, n = r.count;
    const size_t hw = size_t(w)*h;
    begin();
    if (geometryKey_ != std::make_tuple(w, h)) { clear(); geometryKey_ = std::make_tuple(w, h); }
    // Frames: rgb planes and Rec709 working planes, reused by content key.
    std::vector<std::shared_ptr<FramePlanes>> window(n);
    for (int j = 0; j < n; ++j) window[j] = framePlanes(frames[j], keys ? keys[j] : 0, w, h);
    id<MTLBuffer> restored = renderWindow(r, window);
    Buf hwc = shared(3*hw);
    dispatch1("planes_to_hwc", hw, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:restored offset:0 atIndex:0]; [e setBuffer:hwc.buffer offset:0 atIndex:1]; setU(e, uint32_t(hw), 2); });
    finish();
    std::memcpy(output, hwc.buffer.contents, 3*hw*sizeof(float));
    release();
  }

  // Shared temporal/detail computation for a window of prepared frames.
  // Exact result caches for hosts that re-evaluate an unchanged node (no
  // render cache: downstream grades, redraws, Detail-only edits). Keys
  // are the window's content keys (established by exact byte comparison) plus
  // the exact bits of every control that reaches the cached stage.
  using ResultCache = std::list<std::pair<std::string, id<MTLBuffer>>>;
  ResultCache outputs_, temporals_;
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
  id<MTLBuffer> cached(ResultCache& cache, const std::string& key) {
    if (key.empty()) return nil;
    for (auto it = cache.begin(); it != cache.end(); ++it)
      if (it->first == key) { cache.splice(cache.begin(), cache, it); return cache.front().second; }
    return nil;
  }
  void remember(ResultCache& cache, const std::string& key, id<MTLBuffer> value, size_t floats, size_t limit) {
    if (key.empty() || limit == 0) return;
    id<MTLBuffer> kept = persistent(floats);
    copy(value, 0, kept, floats);
    cache.emplace_front(key, kept);
    while (cache.size() > limit) cache.pop_back();
  }
  size_t resultLimit(size_t hw) const { return lean(hw) ? 1 : 3; }

  id<MTLBuffer> renderWindow(const FcdRenderRequest& r, const std::vector<std::shared_ptr<FramePlanes>>& retained) {
    const int w = r.width, h = r.height, n = r.count, c = r.center;
    const size_t hw = size_t(w)*h;
    const std::string temporalKey = temporalSignature(r, retained), outputKey = outputSignature(temporalKey, r);
    if (id<MTLBuffer> hit = cached(outputs_, outputKey)) { ++counters_.outputHits; return hit; }
    id<MTLBuffer> cachedTarget = cached(temporals_, temporalKey);
    if (cachedTarget) ++counters_.temporalHits;
    const std::vector<std::shared_ptr<FramePlanes>>& window = retained;
    // Working planes: retained, or (lean geometry) computed on demand with the
    // same colour kernel and released as soon as no later lag needs them.
    std::map<int, id<MTLBuffer>> live;
    auto workingOf = [&](int j) -> id<MTLBuffer> {
      if (window[j]->working) return window[j]->working;
      auto it = live.find(j);
      if (it != live.end()) return it->second;
      id<MTLBuffer> b = temp(3*hw).buffer;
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
    auto lumaOf = [&](int j) { id<MTLBuffer> y = temp(hw).buffer; copy(workingOf(j), 0, y, hw); return y; };
    usedFlows_.clear();
    // Adjacent flows actually needed by the centre's +/-5 lags.
    auto field = [&](int frame, int direction) -> id<MTLBuffer> {
      const int neighbour = frame + direction;
      if (neighbour < 0 || neighbour >= n) return zeros(2*hw);
      return flowField(*window[frame], *window[neighbour], w, h, r.motion_range,
                       [&] { return lumaOf(frame); }, [&] { return lumaOf(neighbour); });
    };
    id<MTLBuffer> targetBuffer = cachedTarget;
    if (!cachedTarget) {
    Buf acc = temp(3*hw), sums = temp(2*hw);
    id<MTLBuffer> centreWorking = workingOf(c);
    copy(centreWorking, 0, acc.buffer, 3*hw);
    fill(sums.buffer, 2*hw, 1.0f);
    const float cm = float(r.motion*.5+1e-6), cy = float(r.luma*.001+1e-6), cc = float(r.chroma*.001+1e-6);
    for (int sign : {-1, 1}) {
      id<MTLBuffer> positions = nil;
      for (int lag = 1; lag <= 5; ++lag) {
        const int nid = std::min(n-1, std::max(0, c+sign*lag));
        const int fid = std::max(0, std::min(n-1, c+sign*(lag-1)));
        id<MTLBuffer> f = field(fid, sign);
        Buf next = temp(2*hw);
        temporalLag(f, workingOf(nid), centreWorking, positions, acc.buffer, sums.buffer, next.buffer,
                    w, h, lag == 1, float(std::pow(.95, lag+1)), cm, cy, cc);
        recycle(positions);
        if (!isCached(f)) recycle(f);
        positions = next.buffer;
        releaseExcept({c, nid});
      }
      recycle(positions);
    }
    Buf normalized = temp(3*hw), target = temp(3*hw);
    dispatch1("normalize_planes", hw, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:acc.buffer offset:0 atIndex:0]; [e setBuffer:sums.buffer offset:0 atIndex:1];
      [e setBuffer:normalized.buffer offset:0 atIndex:2]; setU(e, uint32_t(hw), 3); });
    color(normalized.buffer, target.buffer, hw, true);
    recycle(acc.buffer); recycle(sums.buffer); recycle(normalized.buffer);
    releaseExcept({});
    remember(temporals_, temporalKey, target.buffer, 3*hw, resultLimit(hw));
    targetBuffer = target.buffer;
    }
    Buf correction = temp(3*hw), restored = temp(3*hw);
    id<MTLBuffer> source = window[c]->rgb;
    dispatch1("subtract_values", 3*hw, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:targetBuffer offset:0 atIndex:0]; [e setBuffer:source offset:0 atIndex:1];
      [e setBuffer:correction.buffer offset:0 atIndex:2]; setU(e, uint32_t(3*hw), 3); });
    id<MTLBuffer> detail = correction.buffer;
    if (!cachedTarget) recycle(targetBuffer);
    if (r.detail > 0) {
      detail = gaussian(correction.buffer, 3, w, h, detailSigma(h, w, r.detail, r.legacy_detail != 0));
      if (detail != correction.buffer) recycle(correction.buffer);
    }
    const float strength = 1.0f;
    dispatch1("restore_detail", 3*hw, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:source offset:0 atIndex:0]; [e setBuffer:detail offset:0 atIndex:1];
      [e setBuffer:restored.buffer offset:0 atIndex:2]; setU(e, uint32_t(3*hw), 3); setF(e, strength, 4); });
    if (detail != correction.buffer) recycle(detail);
    // Lean geometry: keep only the flow fields this window used.
    if (lean(hw)) {
      for (auto it = flows_.begin(); it != flows_.end();) {
        if (usedFlows_.count(it->first)) { ++it; continue; }
        flowBytes_ -= 2*size_t(w/2)*size_t(h/2)*4; flowOrder_.remove(it->first); it = flows_.erase(it);
      }
    }
    remember(outputs_, outputKey, restored.buffer, 3*hw, resultLimit(hw));
    return restored.buffer;
  }

  // -------------------------------------------------- host Metal render
  struct Layout { uint32_t width, height, row_floats, channels; };
  static Layout layout(const FcdHostImage& img, int w, int h) {
    require(img.buffer != nullptr && (img.channels == 3 || img.channels == 4), "host Metal image must be RGB/RGBA");
    require(img.row_bytes > 0 && img.row_bytes % 4 == 0 && img.row_bytes >= int64_t(w)*img.channels*4,
            "host Metal image needs positive Float rowBytes");
    return Layout{uint32_t(w), uint32_t(h), uint32_t(img.row_bytes/4), uint32_t(img.channels)};
  }
  void renderHostMetal(id<MTLCommandQueue> hostQueue, const FcdRenderRequest& r, const FcdHostImage* inputs,
                       const int32_t* frameIndex, const FcdHostImage& output, bool outputPremult, uint32_t& fresh) {
    require(r.width > 0 && r.height > 0 && r.count >= 1 && r.count <= 11 && r.center >= 0 && r.center < r.count,
            "invalid render geometry");
    const int w = r.width, h = r.height, n = r.count;
    const size_t hw = size_t(w)*h;
    if (geometryKey_ != std::make_tuple(w, h)) { clear(); geometryKey_ = std::make_tuple(w, h); }
    id<MTLCommandQueue> saved = queue_;
    queue_ = hostQueue != nil ? hostQueue : queue_;
    struct Restore { Engine* e; id<MTLCommandQueue> q; ~Restore() { e->queue_ = q; } } restoreQueue{this, saved};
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
    // output in one submission. It is accepted only if every byte comparison
    // passes; otherwise the full path below recomputes and overwrites the
    // output before returning, so the host never observes the speculation.
    id<MTLBuffer> speculative = nil;
    if (std::all_of(candidate.begin(), candidate.end(), [](int k) { return k >= 0; })) {
      std::vector<std::shared_ptr<FramePlanes>> guess(n);
      for (int j = 0; j < n; ++j) guess[j] = hostFrames_[size_t(candidate[j])].planes;
      const std::string key = outputSignature(temporalSignature(r, guess), r);
      for (auto& entry : outputs_) if (!key.empty() && entry.first == key) { speculative = entry.second; break; }
    }
    Layout lo = layout(output, w, h);
    id<MTLBuffer> outBuffer = (__bridge id<MTLBuffer>)output.buffer, alphaSource = (__bridge id<MTLBuffer>)inputs[r.center].buffer;
    auto publish = [&](id<MTLBuffer> restored) {
      Layout la = layouts[r.center];
      dispatch2("planes_to_host", w, h, 1, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:restored offset:0 atIndex:0]; [e setBuffer:outBuffer offset:0 atIndex:1]; [e setBytes:&lo length:sizeof(lo) atIndex:2];
        [e setBuffer:alphaSource offset:0 atIndex:3]; [e setBytes:&la length:sizeof(la) atIndex:4]; });
    };
    begin();
    Buf counts = temp(size_t(3)*n);
    fill(counts.buffer, size_t(3)*n, 0.0f);  // zero bits == 0u
    for (int j = 0; j < n; ++j) {
      const bool requireOpaque = inputs[j].premultiplied || (j == r.center && outputPremult);
      const uint32_t flags[] = {candidate[j] >= 0 ? 1u : 0u, requireOpaque ? 1u : 0u};
      id<MTLBuffer> host = (__bridge id<MTLBuffer>)inputs[j].buffer;
      id<MTLBuffer> planes = candidate[j] >= 0 ? hostFrames_[size_t(candidate[j])].planes->rgb : counts.buffer;
      Layout l = layouts[j];
      dispatch2("host_examine", w, h, 1, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:host offset:0 atIndex:0]; [e setBytes:&l length:sizeof(l) atIndex:1];
        [e setBuffer:planes offset:0 atIndex:2]; [e setBuffer:counts.buffer offset:size_t(3)*j*4 atIndex:3];
        [e setBytes:flags length:sizeof(flags) atIndex:4]; });
    }
    if (speculative) publish(speculative);
    finish();
    const uint32_t* c = static_cast<const uint32_t*>(counts.buffer.contents);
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
        release();
        return;
      }
    }
    // Pass 2: upload misses, compute, check output finiteness.
    begin();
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
      f->rgb = persistent(3*hw); f->working = lean(hw) ? nil : persistent(3*hw); f->key = ++hostKeyCounter_;
      id<MTLBuffer> host = (__bridge id<MTLBuffer>)inputs[j].buffer, rgb = f->rgb;
      Layout l = layouts[j];
      dispatch2("host_to_planes", w, h, 1, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:host offset:0 atIndex:0]; [e setBytes:&l length:sizeof(l) atIndex:1]; [e setBuffer:rgb offset:0 atIndex:2]; });
      if (f->working) color(f->rgb, f->working, hw, false);
      added.push_back(HostFrame{f, frameIndex[j], inputs[j].premultiplied, ++hostAge_});
      window[j] = f;
    }
    for (auto it = stale.rbegin(); it != stale.rend(); ++it) hostFrames_.erase(hostFrames_.begin()+long(*it));
    for (auto& frame : added) hostFrames_.push_back(frame);
    id<MTLBuffer> restored = renderWindow(r, window);
    Buf bad = temp(1);
    fill(bad.buffer, 1, 0.0f);
    const uint32_t total = uint32_t(3*hw);
    dispatch1("count_nonfinite", total, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:restored offset:0 atIndex:0]; [e setBuffer:bad.buffer offset:0 atIndex:1]; setU(e, total, 2); });
    finish();
    require(*static_cast<const uint32_t*>(bad.buffer.contents) == 0, "nonfinite engine output");
    // Pass 3: publish into the host output buffer.
    begin();
    publish(restored);
    finish();
    release();
    trimHostFrames(n);
  }
  void trimHostFrames(int window) {
    const auto [w, h] = geometryKey_;
    const size_t limit = hostFrameLimit(size_t(w)*size_t(h), window);
    while (hostFrames_.size() > limit) {
      size_t oldest = 0;
      for (size_t k = 1; k < hostFrames_.size(); ++k) if (hostFrames_[k].age < hostFrames_[oldest].age) oldest = k;
      hostFrames_.erase(hostFrames_.begin()+long(oldest));
    }
  }

  void denseFlowTest(const float* a, const float* b, int w, int h, int range, float* out) {
    begin();
    const size_t hw = size_t(w)*h;
    Buf sa = shared(hw), sb = shared(hw);
    std::memcpy(sa.buffer.contents, a, hw*4); std::memcpy(sb.buffer.contents, b, hw*4);
    id<MTLBuffer> f = denseClgtv(sa.buffer, sb.buffer, w, h, range);
    Buf o = shared(2*hw); copy(f, 0, o.buffer, 2*hw);
    finish(); std::memcpy(out, o.buffer.contents, 2*hw*4); release();
  }

  void gaussianTest(const float* in, int channels, int w, int h, double sigma, float* out) {
    begin();
    const size_t n = size_t(w)*h*channels;
    Buf s = shared(n); std::memcpy(s.buffer.contents, in, n*4);
    id<MTLBuffer> g = gaussian(s.buffer, channels, w, h, sigma);
    Buf o = shared(n); copy(g, 0, o.buffer, n);
    finish(); std::memcpy(out, o.buffer.contents, n*4); release();
  }

  void noteHostNanos(uint64_t ns) { counters_.lastHostNanos = ns; }
  bool isCached(id<MTLBuffer> b) const {
    for (auto& kv : flows_) if (kv.second == b) return true;
    return false;
  }

  void stats(uint64_t* v, size_t count) {
    const uint64_t s[] = {counters_.planeHits, counters_.planeMisses, counters_.flowHits, counters_.flowMisses,
                          planeBytes_, flowBytes_, counters_.outputHits, counters_.temporalHits, counters_.lastHostNanos,
                          uint64_t(device_.currentAllocatedSize)};
    for (size_t i = 0; i < count && i < sizeof(s)/sizeof(s[0]); ++i) v[i] = s[i];
  }

 private:
  std::vector<HostFrame> hostFrames_;
  uint64_t hostKeyCounter_ = uint64_t(1) << 62, hostAge_ = 0;
  struct Counters { uint64_t planeHits = 0, planeMisses = 0, flowHits = 0, flowMisses = 0, outputHits = 0, temporalHits = 0, lastHostNanos = 0; } counters_;

  id<MTLDevice> device_ = nil;
  id<MTLCommandQueue> queue_ = nil;
  std::map<std::string, id<MTLComputePipelineState>> pipelines_;
  NSUInteger alignment_ = 16;
  std::string identity_;
  id<MTLCommandBuffer> command_ = nil;
  id<MTLComputeCommandEncoder> encoder_ = nil;
  std::multimap<size_t, id<MTLBuffer>> pool_;
  std::vector<Buf> inUse_;
  std::vector<id<MTLTexture>> textures_;
  std::vector<id<MTLBuffer>> padded_;
  std::tuple<int, int> geometryKey_{0, 0};
  // Content-keyed caches (bounded LRU).
  std::map<uint64_t, std::shared_ptr<FramePlanes>> planes_;
  std::list<uint64_t> planeOrder_;
  std::map<std::tuple<uint64_t, uint64_t, int>, id<MTLBuffer>> flows_;
  std::list<std::tuple<uint64_t, uint64_t, int>> flowOrder_;
  size_t planeBytes_ = 0, flowBytes_ = 0;
  // Budgets scale with geometry so one full window (11 frames, 10 adjacent
  // fields) always fits; otherwise large frames thrash and recompute flows.
  // Budgets hold exactly one window (11 frames + 2 margin, 10 adjacent fields +
  // 2 margin) so low-memory Macs (8 GB) are not pushed into swap.
  static constexpr size_t kPoolBudget = size_t(256) << 20;
  size_t planeBudget(size_t hw) const { return size_t(13)*(lean(hw) ? 3 : 6)*hw*4; }
  size_t flowBudget(size_t hw) const { return size_t(12)*(lean(hw) ? 2*size_t(hw/4) : 2*hw)*4; }
  size_t hostFrameLimit(size_t hw, int window) const {
    return size_t(window)+(lean(hw) ? 1 : 2);
  }
  // Large frames (> ~48 MB RGB, e.g. 4K) retain only RGB planes and recompute
  // the Rec709 working planes per render with the same deterministic kernel, so
  // unified-memory hosts do not page. Smaller frames keep both for speed.
  static bool lean(size_t hw) { return 3*hw*4 > (size_t(48) << 20); }
  std::set<std::tuple<uint64_t, uint64_t, int>> usedFlows_;
  void trimPool() {
    size_t total = 0;
    for (auto& kv : pool_) total += kv.first*4;
    const auto [gw, gh] = geometryKey_;
    const size_t budget = lean(size_t(gw)*size_t(gh)) ? (size_t(128) << 20) : kPoolBudget;
    while (total > budget && !pool_.empty()) {
      auto largest = std::prev(pool_.end());
      total -= largest->first*4; pool_.erase(largest);
    }
  }
  std::map<std::tuple<uint32_t, uint32_t>, id<MTLBuffer>> coordinateCache_;
  std::map<std::tuple<uint32_t, uint32_t>, id<MTLBuffer>> reciprocalCache_;
  std::map<float, std::shared_ptr<std::vector<float>>> tapCache_;
  std::map<std::tuple<uint32_t, uint32_t>, id<MTLBuffer>> reconstructCache_;

  id<MTLLibrary> compile(const char* source, bool fast, bool metal31) {
    MTLCompileOptions* options = [[MTLCompileOptions alloc] init];
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
    options.fastMathEnabled = fast ? YES : NO;
#pragma clang diagnostic pop
    if (metal31) options.languageVersion = MTLLanguageVersion3_1;
    NSError* error = nil;
    id<MTLLibrary> library = [device_ newLibraryWithSource:[NSString stringWithUTF8String:source] options:options error:&error];
    require(library != nil, std::string("Metal compile: ") + (error ? error.localizedDescription.UTF8String : "unknown"));
    return library;
  }
  void add(id<MTLLibrary> library, const char* name) {
    id<MTLFunction> f = [library newFunctionWithName:[NSString stringWithUTF8String:name]];
    require(f != nil, std::string("missing kernel ") + name);
    NSError* error = nil;
    id<MTLComputePipelineState> p = [device_ newComputePipelineStateWithFunction:f error:&error];
    require(p != nil, std::string("pipeline ") + name);
    pipelines_[name] = p;
  }

  // ---------------------------------------------------------- encoding
  void begin() {
    require(command_ == nil, "engine re-entered");
    command_ = [queue_ commandBuffer];
    encoder_ = [command_ computeCommandEncoder];
  }
  void finish() {
    [encoder_ endEncoding]; encoder_ = nil;
    [command_ commit]; [command_ waitUntilCompleted];
    NSError* error = command_.error;
    command_ = nil;
    require(error == nil, std::string("Metal execution: ") + (error ? error.localizedDescription.UTF8String : ""));
  }
  void release() {
    for (auto& b : inUse_) pool_.emplace(b.floats, b.buffer);
    inUse_.clear(); textures_.clear();
    trimPool();
  }
  void abandon() {
    if (encoder_) { [encoder_ endEncoding]; encoder_ = nil; }
    if (command_) { [command_ commit]; [command_ waitUntilCompleted]; command_ = nil; }
    release();
  }
 public:
  void guard() { abandon(); }
 private:
  Buf temp(size_t floats) {
    auto it = pool_.find(floats);
    Buf b;
    b.floats = floats;
    if (it != pool_.end()) { b.buffer = it->second; pool_.erase(it); }
    else {
      b.buffer = [device_ newBufferWithLength:std::max<size_t>(floats*4, 16) options:MTLResourceStorageModeShared];
      require(b.buffer != nil, "Metal allocation failed");
    }
    inUse_.push_back(b);
    return b;
  }
  Buf shared(size_t floats) { return temp(floats); }
  // Dispatches in one compute encoder execute serially, so a scratch buffer may
  // be reused by any later dispatch once its last reader has been encoded.
  void recycle(id<MTLBuffer> b) {
    if (b == nil) return;
    for (size_t i = 0; i < inUse_.size(); ++i) {
      if (inUse_[i].buffer == b) { pool_.emplace(inUse_[i].floats, b); inUse_.erase(inUse_.begin()+i); return; }
    }
  }
  void recyclePadded() { for (auto b : padded_) recycle(b); padded_.clear(); }
  id<MTLBuffer> persistent(size_t floats) {
    id<MTLBuffer> b = [device_ newBufferWithLength:std::max<size_t>(floats*4, 16) options:MTLResourceStorageModeShared];
    require(b != nil, "Metal allocation failed");
    return b;
  }

  id<MTLComputePipelineState> pso(const char* name) { return pipelines_.at(name); }
  static void setU(id<MTLComputeCommandEncoder> e, uint32_t v, NSUInteger i) { [e setBytes:&v length:4 atIndex:i]; }
  static void setF(id<MTLComputeCommandEncoder> e, float v, NSUInteger i) { [e setBytes:&v length:4 atIndex:i]; }
  template <class Bind> void dispatch1(const char* name, size_t count, Bind&& bind) {
    [encoder_ setComputePipelineState:pso(name)];
    bind(encoder_);
    [encoder_ dispatchThreads:MTLSizeMake(count, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
  }
  template <class Bind> void dispatch2(const char* name, size_t w, size_t h, size_t z, Bind&& bind) {
    [encoder_ setComputePipelineState:pso(name)];
    bind(encoder_);
    [encoder_ dispatchThreads:MTLSizeMake(w, h, z) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
  }
  void fill(id<MTLBuffer> b, size_t count, float value) {
    dispatch1("fill_value", count, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:b offset:0 atIndex:0]; setF(e, value, 1); setU(e, uint32_t(count), 2); });
  }
  void copy(id<MTLBuffer> from, size_t offset, id<MTLBuffer> to, size_t count) {
    dispatch1("copy_values", count, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:from offset:offset*4 atIndex:0]; [e setBuffer:to offset:0 atIndex:1]; setU(e, uint32_t(count), 2); });
  }
  id<MTLBuffer> zeros(size_t count) { Buf z = temp(count); fill(z.buffer, count, 0.0f); return z.buffer; }

  // R32Float texture views of contiguous planes (padded copy when unaligned).
  std::vector<id<MTLTexture>> textures(id<MTLBuffer> source, size_t offsetFloats, int planes, int w, int h) {
    const size_t pitchBytes = ((size_t(w)*4 + alignment_-1)/alignment_)*alignment_;
    const bool aligned = pitchBytes == size_t(w)*4 && (offsetFloats*4) % alignment_ == 0 && (size_t(h)*pitchBytes) % alignment_ == 0;
    id<MTLBuffer> storage = source;
    size_t base = offsetFloats*4;
    if (!aligned) {
      Buf padded = temp(size_t(planes)*h*(pitchBytes/4));
      const uint32_t dims[] = {uint32_t(w), uint32_t(h*planes), uint32_t(pitchBytes/4), 0};
      const size_t total = size_t(w)*h*planes;
      [encoder_ setComputePipelineState:pso("fused_pack")];
      [encoder_ setBuffer:source offset:offsetFloats*4 atIndex:0];
      [encoder_ setBuffer:padded.buffer offset:0 atIndex:1];
      [encoder_ setBytes:dims length:sizeof(dims) atIndex:2];
      [encoder_ dispatchThreads:MTLSizeMake(total, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      storage = padded.buffer; base = 0; padded_.push_back(padded.buffer);
    }
    MTLTextureDescriptor* d = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatR32Float
                                 width:w height:h mipmapped:NO];
    d.storageMode = storage.storageMode; d.usage = MTLTextureUsageShaderRead;
    std::vector<id<MTLTexture>> views;
    for (int p = 0; p < planes; ++p) {
      id<MTLTexture> t = [storage newTextureWithDescriptor:d offset:base + size_t(p)*h*pitchBytes bytesPerRow:pitchBytes];
      require(t != nil, "texture view failed");
      views.push_back(t); textures_.push_back(t);
    }
    return views;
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
    Buf upload = temp(3*hw);
    std::memcpy(upload.buffer.contents, hwc, 3*hw*4);
    f->rgb = persistent(3*hw); f->working = lean(hw) ? nil : persistent(3*hw); f->key = key;
    id<MTLBuffer> rgb = f->rgb;
    dispatch1("hwc_to_planes", hw, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:upload.buffer offset:0 atIndex:0]; [e setBuffer:rgb offset:0 atIndex:1]; setU(e, uint32_t(hw), 2); });
    if (f->working) color(f->rgb, f->working, hw, false);
    if (key) {
      planes_[key] = f; planeOrder_.push_back(key); planeBytes_ += (f->working ? 6 : 3)*hw*4;
      while (planeBytes_ > planeBudget(hw) && planeOrder_.size() > 1) {
        auto old = planeOrder_.front(); planeOrder_.pop_front(); planeBytes_ -= (planes_[old]->working ? 6 : 3)*hw*4; planes_.erase(old);
      }
    }
    return f;
  }
  void color(id<MTLBuffer> in, id<MTLBuffer> out, size_t hw, bool inverse) {
    dispatch1(inverse ? "rec709_inverse" : "rec709_forward", hw, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:in offset:0 atIndex:0]; [e setBuffer:out offset:0 atIndex:1]; setU(e, uint32_t(hw), 2); });
  }

  // ------------------------------------------------------------ flows
  // Adjacent flow field at full resolution. Large (lean) geometries cache the
  // field before its final deterministic upscale and enlarge it on each use.
  template <class LumaA, class LumaB>
  id<MTLBuffer> flowField(const FramePlanes& a, const FramePlanes& b, int w, int h, int range, LumaA&& lumaA, LumaB&& lumaB) {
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
    id<MTLBuffer> la = lumaA(), lb = lumaB();
    int fw = 0, fh = 0;
    id<MTLBuffer> f = reduced ? denseClgtvReduced(la, lb, w, h, range, fw, fh) : denseClgtv(la, lb, w, h, range);
    recycle(la); recycle(lb);
    require(!reduced || (fw == rw && fh == rh), "unexpected reduced flow geometry");
    if (!cacheable) {
      if (!reduced) return f;
      id<MTLBuffer> full = upscaleFlow(f, rw, rh, w, h); recycle(f); return full;
    }
    id<MTLBuffer> kept = persistent(stored);
    copy(f, 0, kept, stored);
    recycle(f);
    flows_[key] = kept; flowOrder_.push_back(key); flowBytes_ += stored*4;
    while (flowBytes_ > flowBudget(hw) && flowOrder_.size() > 1) {
      auto old = flowOrder_.front(); flowOrder_.pop_front(); flows_.erase(old); flowBytes_ -= stored*4;
    }
    return reduced ? upscaleFlow(kept, rw, rh, w, h) : kept;
  }

  id<MTLBuffer> coordinates(uint32_t size, bool flow) {
    auto key = std::make_tuple(size, uint32_t(flow));
    auto it = coordinateCache_.find(key);
    if (it != coordinateCache_.end()) return it->second;
    id<MTLBuffer> b = persistent(size);
    const uint32_t sf[] = {size, uint32_t(flow)};
    dispatch1("resize_coordinates", size, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:b offset:0 atIndex:0]; [e setBytes:sf length:sizeof(sf) atIndex:1]; });
    coordinateCache_[key] = b;
    return b;
  }
  id<MTLBuffer> reciprocal(uint32_t w, uint32_t h) {
    auto key = std::make_tuple(w, h);
    auto it = reciprocalCache_.find(key);
    if (it != reciprocalCache_.end()) return it->second;
    id<MTLBuffer> b = persistent(2);
    const uint32_t s[] = {w, h};
    dispatch1("reciprocal_pair", 2, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:b offset:0 atIndex:0]; [e setBytes:s length:sizeof(s) atIndex:1]; });
    reciprocalCache_[key] = b;
    return b;
  }

  // linear_resize: normalized MirrorRepeat at separable coordinates.
  id<MTLBuffer> resize(id<MTLBuffer> src, int planes, int sw, int sh, int dw, int dh, bool flowCoordinates) {
    auto views = textures(src, 0, planes, sw, sh);
    id<MTLBuffer> xs = coordinates(dw, flowCoordinates), ys = coordinates(dh, flowCoordinates);
    Buf out = temp(size_t(planes)*dw*dh);
    const uint32_t dims[] = {uint32_t(dw), uint32_t(dh)};
    [encoder_ setComputePipelineState:pso("sample_separable")];
    for (int p = 0; p < planes; ++p) {
      [encoder_ setTexture:views[p] atIndex:0];
      [encoder_ setBuffer:xs offset:0 atIndex:0]; [encoder_ setBuffer:ys offset:0 atIndex:1];
      [encoder_ setBuffer:out.buffer offset:size_t(p)*dw*dh*4 atIndex:2];
      [encoder_ setBytes:dims length:sizeof(dims) atIndex:3];
      [encoder_ dispatchThreads:MTLSizeMake(dw, dh, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    }
    recyclePadded();
    return out.buffer;
  }
  id<MTLBuffer> median3(id<MTLBuffer> src, int planes, int w, int h) {
    Buf out = temp(size_t(planes)*w*h);
    const uint32_t dims[] = {uint32_t(w), uint32_t(h), uint32_t(planes), 0};
    dispatch2("median3_planes", w, h, planes, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:src offset:0 atIndex:0]; [e setBuffer:out.buffer offset:0 atIndex:1];
      [e setBytes:dims length:sizeof(dims) atIndex:2]; });
    return out.buffer;
  }
  id<MTLBuffer> rofTexture(id<MTLBuffer> image, int w, int h) {
    const size_t hw = size_t(w)*h;
    id<MTLBuffer> dual = zeros(2*hw);
    const uint32_t dims[] = {uint32_t(w), uint32_t(h), 1, 0};
    const int32_t idims[] = {w, h};
    const float beta = .25f, step = 1.0f;  // config.beta; .25/beta
    for (int it = 0; it < 4; ++it) {
      Buf rec = temp(hw), next = temp(2*hw);
      id<MTLBuffer> d = dual;
      dispatch2("rof_reconstruct", w, h, 1, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:image offset:0 atIndex:0]; [e setBuffer:d offset:0 atIndex:1];
        [e setBuffer:rec.buffer offset:0 atIndex:2]; [e setBytes:dims length:sizeof(dims) atIndex:3]; setF(e, beta, 4); });
      dispatch2("rof_dual_update", w, h, 1, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:rec.buffer offset:0 atIndex:0]; [e setBuffer:d offset:0 atIndex:1];
        [e setBuffer:next.buffer offset:0 atIndex:2]; setF(e, step, 3); [e setBytes:idims length:sizeof(idims) atIndex:4]; });
      recycle(rec.buffer); recycle(dual);
      dual = next.buffer;
    }
    Buf out = temp(hw);
    id<MTLBuffer> d = dual;
    const float ab[] = {.5f, .25f};  // alpha, beta
    dispatch2("rof_final", w, h, 1, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:image offset:0 atIndex:0]; [e setBuffer:d offset:0 atIndex:1];
      [e setBuffer:out.buffer offset:0 atIndex:2]; [e setBytes:dims length:sizeof(dims) atIndex:3];
      [e setBytes:ab length:sizeof(ab) atIndex:4]; });
    recycle(dual);
    return out.buffer;
  }
  id<MTLBuffer> upscaleFlow(id<MTLBuffer> flow, int w, int h, int nw, int nh) {
    const float scale[] = {float(double(nw)/w), float(double(nh)/h)};
    Buf out = temp(2*size_t(nw)*nh);
    if (nw == 2*w && nh == 2*h) {
      const uint32_t dims[] = {uint32_t(nw), uint32_t(nh), 2, uint32_t(w)};
      dispatch2("upscale_replicate", nw, nh, 2, [&](id<MTLComputeCommandEncoder> e) {
        [e setBuffer:flow offset:0 atIndex:0]; [e setBuffer:out.buffer offset:0 atIndex:1];
        [e setBytes:dims length:sizeof(dims) atIndex:2]; [e setBytes:scale length:sizeof(scale) atIndex:3]; });
      return out.buffer;
    }
    id<MTLBuffer> resized = resize(flow, 2, w, h, nw, nh, true);
    const uint32_t count = uint32_t(size_t(nw)*nh);
    dispatch1("scale_flow", 2*size_t(count), [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:resized offset:0 atIndex:0]; [e setBuffer:out.buffer offset:0 atIndex:1];
      setU(e, count, 2); [e setBytes:scale length:sizeof(scale) atIndex:3]; });
    recycle(resized);
    return out.buffer;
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

  // dense_clgtv with the Metal backends, reduced detail motion.
  id<MTLBuffer> denseClgtv(id<MTLBuffer> centre, id<MTLBuffer> neighbour, int W, int H, int range) {
    int fw = 0, fh = 0;
    id<MTLBuffer> flow = denseClgtvReduced(centre, neighbour, W, H, range, fw, fh);
    id<MTLBuffer> full = upscaleFlow(flow, fw, fh, W, H);
    recycle(flow);
    return full;
  }
  // Result before the final upscale to (W, H); (fw, fh) receives its size.
  id<MTLBuffer> denseClgtvReduced(id<MTLBuffer> centre, id<MTLBuffer> neighbour, int W, int H, int range, int& fwOut, int& fhOut) {
    const int rw = W/2, rh = H/2;
    require(rw >= 1 && rh >= 1, "reduced detail motion requires at least 2x2 input");
    id<MTLBuffer> c = resize(centre, 1, W, H, rw, rh, false);
    id<MTLBuffer> nb = resize(neighbour, 1, W, H, rw, rh, false);
    std::vector<id<MTLBuffer>> pa{median3(c, 1, rw, rh)}, pb{median3(nb, 1, rw, rh)};
    recycle(c); recycle(nb);
    auto sizes = pyramidSizes(rh, rw, range);
    for (size_t i = 1; i < sizes.size(); ++i) {
      pa.push_back(resize(pa.back(), 1, sizes[i-1].second, sizes[i-1].first, sizes[i].second, sizes[i].first, false));
      pb.push_back(resize(pb.back(), 1, sizes[i-1].second, sizes[i-1].first, sizes[i].second, sizes[i].first, false));
    }
    id<MTLBuffer> flow = nil;
    int fw = 0, fh = 0;
    for (int level = int(sizes.size())-1; level >= 0; --level) {
      const int h = sizes[level].first, w = sizes[level].second;
      const size_t hw = size_t(w)*h;
      id<MTLBuffer> source = rofTexture(pa[level], w, h), target = rofTexture(pb[level], w, h);
      recycle(pa[level]); recycle(pb[level]);
      if (flow == nil) flow = zeros(2*hw);
      else { id<MTLBuffer> old = flow; flow = upscaleFlow(old, fw, fh, w, h); recycle(old); }
      fw = w; fh = h;
      id<MTLBuffer> dual = zeros(4*hw);
      Buf diffusion = temp(hw);
      const int32_t idims[] = {w, h};
      dispatch2("flow_diffuse", w, h, 1, [&](id<MTLComputeCommandEncoder> e) {
        [e setBytes:idims length:sizeof(idims) atIndex:0]; [e setBuffer:source offset:0 atIndex:1];
        [e setBuffer:diffusion.buffer offset:0 atIndex:2]; });
      auto targetViews = textures(target, 0, 1, w, h);
      id<MTLBuffer> recip = reciprocal(w, h);
      for (int outer = 0; outer < 2; ++outer) {
        Buf aligned = temp(hw), linear = temp(3*hw), matrices = temp(4*hw), rhs = temp(4*hw);
        id<MTLBuffer> fl = flow;
        const uint32_t sdims[] = {uint32_t(w), uint32_t(h)};
        [encoder_ setComputePipelineState:pso("sample_raw_flow")];
        [encoder_ setTexture:targetViews[0] atIndex:0];
        [encoder_ setBuffer:fl offset:0 atIndex:0]; [encoder_ setBuffer:fl offset:hw*4 atIndex:1];
        [encoder_ setBuffer:recip offset:0 atIndex:2]; [encoder_ setBuffer:aligned.buffer offset:0 atIndex:3];
        [encoder_ setBytes:sdims length:sizeof(sdims) atIndex:4];
        [encoder_ dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        dispatch2("flow_linearize", w, h, 1, [&](id<MTLComputeCommandEncoder> e) {
          [e setBytes:idims length:sizeof(idims) atIndex:0]; [e setBuffer:source offset:0 atIndex:1];
          [e setBuffer:aligned.buffer offset:0 atIndex:2]; [e setBuffer:fl offset:0 atIndex:3];
          [e setBuffer:linear.buffer offset:0 atIndex:4]; });
        const float kscale = 400.0f;  // 2*lambda*theta
        dispatch1("clgtv_coefficients", hw, [&](id<MTLComputeCommandEncoder> e) {
          [e setBuffer:linear.buffer offset:0 atIndex:0]; [e setBuffer:diffusion.buffer offset:0 atIndex:1];
          [e setBuffer:matrices.buffer offset:0 atIndex:2]; [e setBuffer:rhs.buffer offset:0 atIndex:3];
          setU(e, uint32_t(hw), 4); setF(e, kscale, 5); });
        recycle(aligned.buffer); recycle(linear.buffer);
        for (int inner = 0; inner < 6; ++inner) {
          const bool last = outer == 1 && inner == 5;
          Buf nextFlow = temp(2*hw);
          id<MTLBuffer> du = dual, f0 = flow;
          const int32_t mdims[] = {w, h, w, 0};
          const float steps[] = {.5f, .5f};  // theta, tau/theta
          dispatch2("clgtv_primal", w, h, 1, [&](id<MTLComputeCommandEncoder> e) {
            [e setBytes:mdims length:sizeof(mdims) atIndex:0]; [e setBytes:steps length:sizeof(steps) atIndex:1];
            [e setBuffer:matrices.buffer offset:0 atIndex:2]; [e setBuffer:rhs.buffer offset:0 atIndex:3];
            for (int ch = 0; ch < 4; ++ch) [e setBuffer:du offset:ch*hw*4 atIndex:4+ch];
            [e setBuffer:f0 offset:0 atIndex:8]; [e setBuffer:f0 offset:hw*4 atIndex:9];
            [e setBuffer:nextFlow.buffer offset:0 atIndex:10]; });
          if (!last) {
            Buf nextDual = temp(4*hw);
            dispatch2("clgtv_dual", w, h, 1, [&](id<MTLComputeCommandEncoder> e) {
              [e setBytes:mdims length:sizeof(mdims) atIndex:0]; [e setBytes:steps length:sizeof(steps) atIndex:1];
              [e setBuffer:matrices.buffer offset:0 atIndex:2];
              for (int ch = 0; ch < 4; ++ch) [e setBuffer:du offset:ch*hw*4 atIndex:4+ch];
              [e setBuffer:nextFlow.buffer offset:0 atIndex:8]; [e setBuffer:nextFlow.buffer offset:hw*4 atIndex:9];
              [e setBuffer:nextDual.buffer offset:0 atIndex:11]; });
            recycle(dual);
            dual = nextDual.buffer;
          }
          recycle(flow);
          flow = nextFlow.buffer;
        }
        recycle(matrices.buffer); recycle(rhs.buffer);
        id<MTLBuffer> unfiltered = flow;
        flow = median3(unfiltered, 2, w, h);
        recycle(unfiltered);
      }
      recyclePadded();
      recycle(source); recycle(target); recycle(dual); recycle(diffusion.buffer);
    }
    fwOut = fw; fhOut = fh;
    return flow;
  }

  void temporalLag(id<MTLBuffer> field, id<MTLBuffer> neighbour, id<MTLBuffer> centre, id<MTLBuffer> prev,
                   id<MTLBuffer> acc, id<MTLBuffer> sums, id<MTLBuffer> out, int w, int h, bool first,
                   float wj, float cm, float cy, float cc) {
    const size_t hw = size_t(w)*h;
    auto fv = textures(field, 0, 2, w, h);
    auto nv = textures(neighbour, 0, 3, w, h);
    struct Params { uint32_t width, height, first, later; float wj, cm, cy, cc; } params{
        uint32_t(w), uint32_t(h), first ? 1u : 0u, first ? 0u : 1u, wj, cm, cy, cc};
    id<MTLBuffer> positions = first ? out : prev;
    [encoder_ setComputePipelineState:pso("temporal_lag")];
    [encoder_ setTexture:fv[0] atIndex:0]; [encoder_ setTexture:fv[1] atIndex:1];
    for (int ch = 0; ch < 3; ++ch) [encoder_ setTexture:nv[ch] atIndex:2+ch];
    [encoder_ setBuffer:positions offset:0 atIndex:0]; [encoder_ setBuffer:positions offset:hw*4 atIndex:1];
    [encoder_ setBuffer:centre offset:0 atIndex:2];
    for (int ch = 0; ch < 3; ++ch) [encoder_ setBuffer:acc offset:ch*hw*4 atIndex:3+ch];
    [encoder_ setBuffer:sums offset:0 atIndex:6]; [encoder_ setBuffer:sums offset:hw*4 atIndex:7];
    [encoder_ setBuffer:out offset:0 atIndex:8]; [encoder_ setBuffer:out offset:hw*4 atIndex:9];
    [encoder_ setBytes:&params length:sizeof(params) atIndex:10];
    [encoder_ dispatchThreads:MTLSizeMake(w, h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
    recyclePadded();
  }

  // ----------------------------------------------------------- Gaussian
  static double detailSigma(int height, int width, double detail, bool legacy) {
    if (!legacy) return .1*std::pow(detail, 2.0)*std::sqrt(double(width)*double(height));
    const float power = powf(float(detail), 2.5f);
    const float q = 8.0f*power;
    const float product = float(height)*q;
    return double(std::min(230.0f, product*0.0099f));
  }
  // coefficients(): float32 host arithmetic, device exp and torch-order sum.
  id<MTLBuffer> coefficients(float sigma, uint32_t& taps) {
    const float squared = sigma*sigma;
    if (sigma < .01f || squared < .0001f) {
      taps = 1; id<MTLBuffer> one = temp(1).buffer; fill(one, 1, 1.0f); return one;
    }
    float tail = sigma/65536.0f;
    tail = float(double(tail)*2.5066282746310002);
    tail = logf(tail);
    tail = -2.0f*tail;
    tail = sqrtf(tail);
    const int radius = std::min(255, int(std::ceil(double(sigma*tail))));
    taps = uint32_t(2*radius+1);
    const float denominator = squared+squared;
    Buf raw = temp(taps), total = temp(1), weights = temp(taps);
    const uint32_t t = taps;
    dispatch1("gaussian_taps", t, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:raw.buffer offset:0 atIndex:0]; setU(e, t, 1); setF(e, denominator, 2); });
    const NSUInteger group = std::min<NSUInteger>(1024, ((t+31)/32)*32);
    [encoder_ setComputePipelineState:pso("torch_full_sum")];
    [encoder_ setBuffer:raw.buffer offset:0 atIndex:0]; [encoder_ setBuffer:total.buffer offset:0 atIndex:1];
    setU(encoder_, t, 2);
    [encoder_ dispatchThreads:MTLSizeMake(group, 1, 1) threadsPerThreadgroup:MTLSizeMake(group, 1, 1)];
    dispatch1("divide_by_first", t, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:raw.buffer offset:0 atIndex:0]; [e setBuffer:total.buffer offset:0 atIndex:1];
      [e setBuffer:weights.buffer offset:0 atIndex:2]; setU(e, t, 3); });
    return weights.buffer;
  }
  id<MTLBuffer> convolve(id<MTLBuffer> in, int planes, int iw, int ih, id<MTLBuffer> weights, uint32_t taps,
                         uint32_t stride, bool vertical, int& ow, int& oh) {
    ow = vertical ? iw : int((iw-1)/stride)+1;
    oh = vertical ? int((ih-1)/stride)+1 : ih;
    Buf out = temp(size_t(planes)*ow*oh);
    const uint32_t g[] = {uint32_t(iw), uint32_t(ih), uint32_t(ow), uint32_t(oh)};
    const uint32_t g2[] = {taps, stride, vertical ? 1u : 0u, uint32_t(planes)};
    dispatch2("convolve_axis", ow, oh, planes, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:in offset:0 atIndex:0]; [e setBuffer:out.buffer offset:0 atIndex:1];
      [e setBuffer:weights offset:0 atIndex:2]; [e setBytes:g length:sizeof(g) atIndex:3];
      [e setBytes:g2 length:sizeof(g2) atIndex:4]; });
    return out.buffer;
  }
  id<MTLBuffer> reconstruct(id<MTLBuffer> in, int planes, int iw, int ih, uint32_t factor, int size, bool vertical) {
    const int ow = vertical ? iw : size, oh = vertical ? size : ih;
    Buf weights = temp(4*size_t(size)), out = temp(size_t(planes)*ow*oh);
    // torch column-sum order: sequential for size >= 2017, else (w0+w2)+(w1+w3).
    const uint32_t p[] = {uint32_t(size), factor, size >= 2017 ? 1u : 0u};
    dispatch1("reconstruct_weights", size, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:weights.buffer offset:0 atIndex:0]; [e setBytes:p length:sizeof(p) atIndex:1]; });
    const uint32_t g[] = {uint32_t(iw), uint32_t(ih), uint32_t(ow), uint32_t(oh)};
    const uint32_t g2[] = {factor, vertical ? 1u : 0u, uint32_t(planes), uint32_t(size)};
    dispatch2("reconstruct_axis", ow, oh, planes, [&](id<MTLComputeCommandEncoder> e) {
      [e setBuffer:in offset:0 atIndex:0]; [e setBuffer:out.buffer offset:0 atIndex:1];
      [e setBuffer:weights.buffer offset:0 atIndex:2]; [e setBytes:g length:sizeof(g) atIndex:3];
      [e setBytes:g2 length:sizeof(g2) atIndex:4]; });
    return out.buffer;
  }
  id<MTLBuffer> gaussian(id<MTLBuffer> image, int planes, int W, int H, double sigmaIn) {
    const float sigma = float(sigmaIn);
    require(std::isfinite(sigma) && sigma >= 0 && sigma <= 595, "unsupported Gaussian sigma");
    const double s = double(sigma);
    const int candidate = std::max(1, std::min(8, int(s*M_PI/3.5725898484791005)));
    const uint32_t factor = 1u << int(std::log2(double(candidate)));
    if (sigma < .01f) return image;
    int w1, h1, w2, h2;
    if (factor == 1) {
      uint32_t taps; id<MTLBuffer> k = coefficients(sigma, taps);
      id<MTLBuffer> a = convolve(image, planes, W, H, k, taps, 1, false, w1, h1);
      return convolve(a, planes, w1, h1, k, taps, 1, true, w2, h2);
    }
    const float pre = float(double(factor)*3.0348542798424325/M_PI);
    const float negativePreSquared = float(-double(pre)*double(pre));
    const float compensated = float(s*s+double(negativePreSquared));
    const float scaled = compensated/float(factor*factor);
    const float residual = sqrtf(scaled+(-.36f));
    uint32_t preTaps, resTaps;
    id<MTLBuffer> preK = coefficients(pre, preTaps);
    id<MTLBuffer> resK = coefficients(residual, resTaps);
    id<MTLBuffer> a = convolve(image, planes, W, H, preK, preTaps, factor, false, w1, h1);
    id<MTLBuffer> b = convolve(a, planes, w1, h1, preK, preTaps, factor, true, w2, h2);
    recycle(a);
    int w3, h3, w4, h4;
    id<MTLBuffer> c = convolve(b, planes, w2, h2, resK, resTaps, 1, false, w3, h3);
    recycle(b);
    id<MTLBuffer> d = convolve(c, planes, w3, h3, resK, resTaps, 1, true, w4, h4);
    recycle(c);
    id<MTLBuffer> e = reconstruct(d, planes, w4, h4, factor, H, true);
    recycle(d);
    id<MTLBuffer> out = reconstruct(e, planes, w4, H, factor, W, false);
    recycle(e);
    return out;
  }
};

void fail(const std::exception& e, char* error, size_t capacity) {
  if (error && capacity) { std::strncpy(error, e.what(), capacity-1); error[capacity-1] = 0; }
}

}  // namespace

struct FcdEngine { Engine engine; std::mutex mutex; };

extern "C" {

FcdEngine* fcd_engine_create(char* error, size_t capacity) {
  @autoreleasepool {
    try { return new FcdEngine(); } catch (const std::exception& e) { fail(e, error, capacity); return nullptr; }
  }
}
void fcd_engine_destroy(FcdEngine* engine) { @autoreleasepool { delete engine; } }
const char* fcd_engine_identity(FcdEngine* engine) { return engine->engine.identity().c_str(); }
void fcd_engine_clear(FcdEngine* engine) { std::lock_guard<std::mutex> lock(engine->mutex); engine->engine.clear(); }

int fcd_engine_render(FcdEngine* engine, const FcdRenderRequest* request, const float* const* frames,
                      const uint64_t* keys, float* output, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  @autoreleasepool {
    try { engine->engine.render(*request, frames, keys, output); return 0; }
    catch (const std::exception& e) { engine->engine.guard(); engine->engine.clear(); fail(e, error, capacity); return 1; }
  }
}
int fcd_engine_dense_flow(FcdEngine* engine, const float* source, const float* target, int32_t width, int32_t height,
                          int32_t range, float* flow, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  @autoreleasepool {
    try { engine->engine.denseFlowTest(source, target, width, height, range, flow); return 0; }
    catch (const std::exception& e) { engine->engine.guard(); fail(e, error, capacity); return 1; }
  }
}
int fcd_engine_gaussian(FcdEngine* engine, const float* planes, int32_t channels, int32_t width, int32_t height,
                        double sigma, float* output, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  @autoreleasepool {
    try { engine->engine.gaussianTest(planes, channels, width, height, sigma, output); return 0; }
    catch (const std::exception& e) { engine->engine.guard(); fail(e, error, capacity); return 1; }
  }
}
int fcd_engine_render_host_metal(FcdEngine* engine, void* command_queue, const FcdRenderRequest* request,
                                 const FcdHostImage* inputs, const int32_t* frame_indices, const FcdHostImage* output,
                                 int32_t output_premultiplied, uint32_t* fresh_frames, char* error, size_t capacity) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  @autoreleasepool {
    try {
      uint32_t fresh = 0;
      const auto started = std::chrono::steady_clock::now();
      engine->engine.renderHostMetal((__bridge id<MTLCommandQueue>)command_queue, *request, inputs, frame_indices, *output,
                                     output_premultiplied != 0, fresh);
      if (fresh_frames) *fresh_frames = fresh;
      engine->engine.noteHostNanos(uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now()-started).count()));
      return 0;
    } catch (const std::exception& e) { engine->engine.guard(); engine->engine.clear(); fail(e, error, capacity); return 1; }
  }
}
int fcd_engine_test_host_metal(FcdEngine* engine, const FcdRenderRequest* request, const float* const* frames,
                               const int32_t* frame_indices, float* output, uint32_t* fresh_frames,
                               char* error, size_t capacity) {
  @autoreleasepool {
    try {
      id<MTLDevice> device = MTLCreateSystemDefaultDevice();
      id<MTLCommandQueue> queue = [device newCommandQueue];
      const int w = request->width, h = request->height, n = request->count;
      const size_t rowFloats = size_t(w)*4;
      auto wrap = [&](const float* hwc) {
        id<MTLBuffer> b = [device newBufferWithLength:rowFloats*h*4 options:MTLResourceStorageModeShared];
        float* dst = static_cast<float*>(b.contents);
        for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
          float* px = dst + size_t(h-1-y)*rowFloats + size_t(x)*4;  // OFX bottom-up rows
          const float* sp = hwc ? hwc + (size_t(y)*w+x)*3 : nullptr;
          px[0] = sp ? sp[0] : 0; px[1] = sp ? sp[1] : 0; px[2] = sp ? sp[2] : 0; px[3] = 1.0f;
        }
        return b;
      };
      std::vector<id<MTLBuffer>> held;
      std::vector<FcdHostImage> inputs;
      for (int j = 0; j < n; ++j) {
        held.push_back(wrap(frames[j]));
        inputs.push_back(FcdHostImage{(__bridge void*)held.back(), int64_t(rowFloats*4), 4, 0});
      }
      id<MTLBuffer> out = wrap(nullptr);
      FcdHostImage outImage{(__bridge void*)out, int64_t(rowFloats*4), 4, 0};
      const int status = fcd_engine_render_host_metal(engine, (__bridge void*)queue, request, inputs.data(), frame_indices,
                                                      &outImage, 0, fresh_frames, error, capacity);
      if (status != 0) return status;
      const float* src = static_cast<const float*>(out.contents);
      for (int y = 0; y < h; ++y) for (int x = 0; x < w; ++x) {
        const float* px = src + size_t(h-1-y)*rowFloats + size_t(x)*4;
        float* dp = output + (size_t(y)*w+x)*3; dp[0] = px[0]; dp[1] = px[1]; dp[2] = px[2];
      }
      return 0;
    } catch (const std::exception& e) { fail(e, error, capacity); return 1; }
  }
}
int fcd_engine_stats(FcdEngine* engine, uint64_t* values, size_t count) {
  std::lock_guard<std::mutex> lock(engine->mutex);
  engine->engine.stats(values, count); return 0;
}

}  // extern "C"
