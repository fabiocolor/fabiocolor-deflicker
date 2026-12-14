// Headless parity host: loads a compiled plugin bundle and renders real frames
// through its OFX entry point, as a host does, for comparison with the
// headless renderer (tools/headless_parity.py).
//
// The source clip spans MEDIA_FIRST..MEDIA_LAST (frames on disk, handles
// included) and the timeline bounds are SHOT_FIRST..SHOT_LAST, which is how
// an editing host presents an edit: the plugin clamps temporal context to the bounds.
// Frames are FRAMES_DIR/<frame>.rgb32 (top-down float32 RGB) served as Float
// RGBA images (alpha 1, bottom-up rows); outputs are OUTPUT_DIR/<frame>.rgb32.
#define main transport_test_main
#include "mock_host.cpp"
#undef main
#include <chrono>
static int parityW = 0, parityH = 0;
static double shotFirst = 0, shotLast = 0;
static fs::path frameDir;
static std::mutex imageMutex;
static std::map<OfxPropertySetHandle, std::unique_ptr<TestImage>> liveImages;

std::unique_ptr<TestImage> parityImage(const float* rgb) {
  const int w = parityW, h = parityH, stride = w * 4;
  auto im = std::make_unique<TestImage>();
  im->backing.assign(size_t(stride) * h, -999.f);
  float* data = im->backing.data();
  auto p = H(im->props);
  setString(p, kOfxImageEffectPropPixelDepth, 0, kOfxBitDepthFloat);
  setString(p, kOfxImageEffectPropComponents, 0, kOfxImageComponentRGBA);
  setString(p, kOfxImageEffectPropPreMultiplication, 0, kOfxImagePreMultiplied);
  setDouble(p, kOfxImagePropPixelAspectRatio, 0, 1.);
  setDouble(p, kOfxImageEffectPropRenderScale, 0, 1.);
  setDouble(p, kOfxImageEffectPropRenderScale, 1, 1.);
  setString(p, kOfxImagePropField, 0, kOfxImageFieldNone);
  int bounds[] = {0, 0, w, h};
  setIntN(p, kOfxImagePropBounds, 4, bounds);
  setIntN(p, kOfxImagePropRegionOfDefinition, 4, bounds);
  setInt(p, kOfxImagePropRowBytes, 0, stride * 4);
  setPointer(p, kOfxImagePropData, 0, data);
  if (rgb)
    for (int y = 0; y < h; ++y) {
      float* row = data + size_t(h - 1 - y) * stride;  // OFX rows run bottom-up
      for (int x = 0; x < w; ++x) {
        std::memcpy(row + size_t(x) * 4, rgb + (size_t(y) * w + x) * 3, 12);
        row[size_t(x) * 4 + 3] = 1.f;
      }
    }
  return im;
}

OfxStatus parityGetImage(OfxImageClipHandle c, double t, const OfxRectD*, OfxPropertySetHandle* p) {
  auto& clip = *reinterpret_cast<Clip*>(c);
  if (clip.output) {
    auto it = clip.images.find(int(t));
    if (it == clip.images.end()) return kOfxStatFailed;
    *p = H(it->second->props);
    ++acquired;
    return kOfxStatOK;
  }
  std::ifstream in(frameDir / (std::to_string(int(t)) + ".rgb32"), std::ios::binary);
  if (!in) return kOfxStatFailed;
  std::vector<float> rgb(size_t(parityW) * parityH * 3);
  in.read(reinterpret_cast<char*>(rgb.data()), std::streamsize(rgb.size() * 4));
  if (in.gcount() != std::streamsize(rgb.size() * 4)) return kOfxStatFailed;
  auto image = parityImage(rgb.data());
  std::lock_guard<std::mutex> lock(imageMutex);
  *p = H(image->props);
  liveImages[*p] = std::move(image);
  ++acquired;
  return kOfxStatOK;
}
OfxStatus parityReleaseImage(OfxPropertySetHandle p) {
  std::lock_guard<std::mutex> lock(imageMutex);
  liveImages.erase(p);
  ++released;
  return kOfxStatOK;
}
OfxStatus parityRod(OfxImageClipHandle, double, OfxRectD* r) { *r = {0, 0, double(parityW), double(parityH)}; return kOfxStatOK; }
OfxStatus parityBounds(void*, double* a, double* b) { *a = shotFirst; *b = shotLast; return kOfxStatOK; }

int main(int argc, char** argv) {
  verify(argc >= 17, "plugin frames-dir width height media-first media-last shot-first shot-last "
                     "movement(0-2) texture-recovery(0-100) texture-scale(0/1) brightness colour motion output-dir target...");
  frameDir = argv[2];
  parityW = std::atoi(argv[3]); parityH = std::atoi(argv[4]);
  const int mediaFirst = std::atoi(argv[5]), mediaLast = std::atoi(argv[6]);
  shotFirst = std::atof(argv[7]); shotLast = std::atof(argv[8]);
  const int motionRange = std::atoi(argv[9]), legacy = std::atoi(argv[11]);
  const double detail = std::atof(argv[10]), luma = std::atof(argv[12]), chroma = std::atof(argv[13]), motion = std::atof(argv[14]);
  const fs::path destination = argv[15];
  std::vector<int> targets;
  for (int k = 16; k < argc; ++k) targets.push_back(std::atoi(argv[k]));
  verify(parityW > 1 && parityH > 1 && mediaFirst <= mediaLast, "geometry");
  configureSuites();
  es.clipGetImage = parityGetImage; es.clipReleaseImage = parityReleaseImage; es.clipGetRegionOfDefinition = parityRod;
  ts.getTimeBounds = parityBounds;
  fx = &es; prop = &ps; params = &pas;
#ifdef _WIN32
  auto library = LoadLibraryW(fs::path(argv[1]).c_str()); verify(library, "load plugin");
  auto getPlugin = reinterpret_cast<OfxPlugin* (*)(int)>(GetProcAddress(library, "OfxGetPlugin"));
#else
  auto library = dlopen(argv[1], RTLD_NOW | RTLD_LOCAL); verify(library, "load plugin");
  auto getPlugin = reinterpret_cast<OfxPlugin* (*)(int)>(dlsym(library, "OfxGetPlugin"));
#endif
  verify(getPlugin, "export");
  Properties hp; setInt(H(hp), kOfxImageEffectPropTemporalClipAccess, 0, 1);
  setString(H(hp), kOfxPropName, 0, "com.fabiocolor.headless-parity-host");
  OfxHost hostAPI{H(hp), fetch};
  auto plugin = getPlugin(0);
  verify(plugin && std::string(plugin->pluginIdentifier) == "com.fabiocolor.FabiocolorDeflicker", "plugin identifier");
  plugin->setHost(&hostAPI);
  verify(plugin->mainEntry(kOfxActionLoad, nullptr, nullptr, nullptr) == 0, "load action");
  Effect e; e.output.output = true;
  auto handle = reinterpret_cast<OfxImageEffectHandle>(&e);
  Properties in; auto ip = H(in);
  setString(ip, kOfxImageEffectPropContext, 0, kOfxImageEffectContextFilter);
  verify(plugin->mainEntry(kOfxActionDescribe, handle, nullptr, nullptr) == 0, "describe");
  verify(plugin->mainEntry(kOfxImageEffectActionDescribeInContext, handle, ip, nullptr) == 0, "context");
  verify(plugin->mainEntry(kOfxActionCreateInstance, handle, nullptr, nullptr) == 0, "create");
  e.parameters["movement"].props.ints[kOfxParamPropDefault][0] = motionRange;
  e.parameters["texture_recovery"].props.doubles[kOfxParamPropDefault][0] = detail;
  e.parameters["texture_scale"].props.ints[kOfxParamPropDefault][0] = legacy;
  e.parameters["brightness_tolerance"].props.doubles[kOfxParamPropDefault][0] = luma;
  e.parameters["colour_tolerance"].props.doubles[kOfxParamPropDefault][0] = chroma;
  e.parameters["motion_tolerance"].props.doubles[kOfxParamPropDefault][0] = motion;
  setDouble(H(e.source.props), kOfxImageEffectPropFrameRate, 0, 24.);
  double range[] = {double(mediaFirst), double(mediaLast)};
  setDoubleN(H(e.source.props), kOfxImageEffectPropFrameRange, 2, range);
  setString(ip, kOfxImageEffectPropFieldToRender, 0, kOfxImageFieldNone);
  double scale[] = {1., 1.}; setDoubleN(ip, kOfxImageEffectPropRenderScale, 2, scale);
  int window[] = {0, 0, parityW, parityH}; setIntN(ip, kOfxImageEffectPropRenderWindow, 4, window);
  fs::create_directories(destination);
  for (int t : targets) {
    e.output.images[t] = parityImage(nullptr);
    setDouble(ip, kOfxPropTime, 0, t);
    const auto start = std::chrono::steady_clock::now();
    const auto status = plugin->mainEntry(kOfxImageEffectActionRender, handle, ip, nullptr);
    const double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    if (status != 0) { std::cerr << "FAIL: plugin render of frame " << t << " status " << status << "\n"; return 1; }
    Image output(reinterpret_cast<OfxImageClipHandle>(&e.output), t);
    std::ofstream result(destination / (std::to_string(t) + ".rgb32"), std::ios::binary);
    for (int y = 0; y < parityH; ++y)
      for (int x = 0; x < parityW; ++x) {
        float alpha; std::memcpy(&alpha, output.row(y) + x * 16 + 12, 4);
        verify(alpha == 1.f, "plugin preserves alpha");
        result.write(output.row(y) + x * 16, 12);
      }
    verify(bool(result), "write output");
    e.output.images.erase(t);
    std::cout << "frame " << t << " " << seconds << " s" << std::endl;
  }
  verify(plugin->mainEntry(kOfxActionDestroyInstance, handle, nullptr, nullptr) == 0, "destroy");
  verify(plugin->mainEntry(kOfxActionUnload, nullptr, nullptr, nullptr) == 0, "unload");
  verify(acquired == released, "host image lifetime");
  return 0;
}
