// Fabiocolor Deflicker OpenFX plugin: host adapter around the in-process GPU engines.
#include "ofxImageEffect.h"
#include "ofxProperty.h"
#include "ofxTimeLine.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cmath>
#include <cerrno>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <future>
#include <iomanip>
#include <set>
#include <limits>
#include <map>
#include <sstream>
#include <memory>
#include <mutex>
#include <optional>
#include <cctype>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <signal.h>
#include <sys/wait.h>
#include <spawn.h>
#include <dlfcn.h>
extern char **environ;
#include <unistd.h>
#include <sys/utsname.h>
#endif
#include "worker_transport.h"
#include "plugin_log.h"
#if defined(FCD_WITH_METAL_ENGINE)
#include "engine/metal_engine.h"
#define FCD_WITH_ENGINE 1
#elif defined(FCD_WITH_CUDA_ENGINE)
#include "engine/cuda_engine.h"
#ifdef _WIN32
#include <delayimp.h>
#endif
#define FCD_WITH_ENGINE 1
#ifdef FCD_WITH_OPENCL_ENGINE
#include "engine/opencl_plugin_names.h"
#include "engine/opencl_engine.h"
#define FCD_OPENCL_NAMES_END
#include "engine/opencl_plugin_names.h"
#endif
#endif
namespace fs=std::filesystem;
namespace {
OfxHost* host=nullptr;
OfxImageEffectSuiteV1* fx=nullptr;
OfxPropertySuiteV1* prop=nullptr;
OfxParameterSuiteV1* params=nullptr;
OfxMessageSuiteV1* messages=nullptr;
OfxTimeLineSuiteV1* timeline=nullptr;
std::mutex renderMutex;
// Serializes version Load/Unload callbacks independently of render/reaper locks.
std::mutex moduleLifecycleMutex;
std::array<bool,2> loadedVersions{false,false};
std::array<OfxHost*,2> versionHosts{nullptr,nullptr};
std::atomic<bool> workerCleanupFailed{false};
struct Error:std::runtime_error { OfxStatus status; Error(OfxStatus s,const std::string&m):std::runtime_error(m),status(s){} };
// The host declined an image it is expected to provide. Some hosts do this for
// a render it requests while it rebuilds the node graph (an effect being added
// next to it); the render fails, but nothing is wrong with the effect.
struct HostImageUnavailable:Error { using Error::Error; };
void require(bool ok,const std::string&m,OfxStatus s=kOfxStatErrFormat){if(!ok)throw Error(s,std::string(m)+" (OFX status="+std::to_string(s)+")");}
// Literal guard messages must not construct a temporary std::string per pixel.
// Build the identical diagnostic only on failure; dynamic strings retain their overload.
void require(bool ok,const char*m,OfxStatus s=kOfxStatErrFormat){if(!ok)throw Error(s,std::string(m)+" (OFX status="+std::to_string(s)+")");}
void check(OfxStatus s,const char*m){if(s!=kOfxStatOK)throw Error(s,std::string(m)+" (OFX status="+std::to_string(s)+")");}
std::string str(OfxPropertySetHandle p,const char*k){char*v=nullptr;check(prop->propGetString(p,k,0,&v),k);return v?v:"";}
int integer(OfxPropertySetHandle p,const char*k,int i=0){int v=0;check(prop->propGetInt(p,k,i,&v),k);return v;}
double number(OfxPropertySetHandle p,const char*k,int i=0){double v=0;check(prop->propGetDouble(p,k,i,&v),k);require(std::isfinite(v),std::string("nonfinite property ")+k);return v;}
void si(OfxPropertySetHandle p,const char*k,int v){check(prop->propSetInt(p,k,0,v),k);}
void ss(OfxPropertySetHandle p,const char*k,const char*v,int i=0){check(prop->propSetString(p,k,i,v),k);}
std::atomic<uint64_t> nextInstanceIdentity{1};
struct Instance {uint64_t sourceIdentity=nextInstanceIdentity.fetch_add(1),sourceGeneration=0;OfxImageClipHandle source,output;OfxParamHandle range,detail,luma,chroma,motion,legacy,cadence;bool continuousDetail=false;double sequenceFirst=std::nan(""),sequenceLast=std::nan("");int sequenceInteractive=-1,sequenceStatus=-1;std::mutex identityMutex;std::vector<int> identityTimes;};
OfxPropertySetHandle properties(OfxImageEffectHandle e){OfxPropertySetHandle p;check(fx->getPropertySet(e,&p),"effect properties");return p;}
Instance& instance(OfxImageEffectHandle e){void*p=nullptr;check(prop->propGetPointer(properties(e),kOfxPropInstanceData,0,&p),"instance data");require(p,"missing instance",kOfxStatErrBadHandle);return *static_cast<Instance*>(p);}
std::string hostName(){if(!host||!host->host||!prop)return {};char*name=nullptr;return prop->propGetString(host->host,kOfxPropName,0,&name)==kOfxStatOK&&name?std::string(name):std::string();}
// Filmworkz Phoenix and Nucoda (one codebase) give each timeline segment its
// own local time (0 = the segment's first frame) but report the whole media as
// the source range, and serve the next segment's pictures past the segment end.
// They never state the end directly. Before every render of local frame t they
// ask isIdentity(t) and then isIdentity(last frame of the segment); measured on
// Phoenix 2026.3 GUI renders and command-line export, 453 of 453 renders.
bool filmworkzHost(){static const bool on=[]{std::string n=hostName();std::transform(n.begin(),n.end(),n.begin(),[](unsigned char c){return char(std::tolower(c));});for(const char*k:{"nucoda","phoenix","digitalvision","digital vision","filmworkz","loki"})if(n.find(k)!=std::string::npos)return true;return false;}();return on;}
// The segment end for local frame t: the largest value the host asked about
// right after isIdentity(t) since the instance was last bound (clip preferences)
// or rendered (calls for other frames may precede), else t itself when the host
// asked only about t (t is the last frame). No pair: unknown, source range stands.
std::optional<int> filmworkzSegmentEnd(Instance&i,int t){
 std::lock_guard<std::mutex>lock(i.identityMutex);const auto&h=i.identityTimes;std::optional<int> end;bool self=false;
 for(size_t k=0;k+1<h.size();++k)if(h[k]==t&&h[k+1]>=t){if(h[k+1]==t)self=true;else end=std::max(end.value_or(t),h[k+1]);}
 if(!end&&self)end=t;return end;
}
std::array<int,2> sourceRange(Instance&i,OfxImageEffectHandle effect,const char*action,double time){
 OfxPropertySetHandle p;check(fx->clipGetPropertySet(i.source,&p),"source properties");
 double a=std::numeric_limits<double>::quiet_NaN(),b=a,ta=a,tb=a,clock=a;
 auto sa=prop->propGetDouble(p,kOfxImageEffectPropFrameRange,0,&a),sb=prop->propGetDouble(p,kOfxImageEffectPropFrameRange,1,&b);
 OfxStatus boundsStatus=kOfxStatErrMissingHostFeature,timeStatus=boundsStatus;
 if(timeline&&timeline->getTimeBounds)boundsStatus=timeline->getTimeBounds(effect,&ta,&tb);
 if(timeline&&timeline->getTime)timeStatus=timeline->getTime(effect,&clock);
 // OFX source ranges are continuous time intervals. Admit only integer samples inside them.
 const double first=std::ceil(a),last=std::floor(b);
 std::ostringstream diagnostic;diagnostic.precision(17);
 diagnostic<<"Fabiocolor range diagnostic: action="<<action<<" action_time="<<time<<" source_range=["<<a<<","<<b<<"] integer_sample_range=["<<first<<","<<last<<"] source_status=["<<sa<<","<<sb<<"] timeline_suite="<<(timeline?"available":"absent")<<" timeline_bounds=["<<ta<<","<<tb<<"] timeline_bounds_status="<<boundsStatus<<" timeline_cursor="<<clock<<" timeline_cursor_status="<<timeStatus<<"; timeline values are diagnostic only, no fallback";
 fcd::log::debug("range",diagnostic.str());if(messages)messages->message(effect,kOfxMessageLog,"fabiocolor-range-diagnostic","%s",diagnostic.str().c_str());
 require(sa==kOfxStatOK&&sb==kOfxStatOK&&std::isfinite(a)&&std::isfinite(b)&&a>=-1e9&&b<=1e9&&a<=b&&last>=first,"source clip needs finite integer frames; "+diagnostic.str());
 // Some hosts report the whole media (handles included) as the source range and
 // the edit as the timeline bounds; the edit points are the shot boundaries.
 // Clamp to the edit when the bounds are valid,
 // overlap the source and contain the requested frame (otherwise, e.g. a host
 // with a different time base, the source range stands).
 double lo=first,hi=last;
 if(boundsStatus==kOfxStatOK&&std::isfinite(ta)&&std::isfinite(tb)){
  const double bl=std::max(first,std::ceil(ta)),bh=std::min(last,std::floor(tb));
  if(bl<=bh&&time>=bl&&time<=bh){lo=bl;hi=bh;}
 }
 // Phoenix/Nucoda: stop at the end of the timeline segment (its start is local 0).
 if(filmworkzHost()&&time==std::round(time)){auto end=filmworkzSegmentEnd(i,int(time));if(end&&*end>=time&&*end<hi)hi=*end;}
 return {int(lo),int(hi)};
}
std::string cadenceJsonNumber(double value);
// Every frame-range property the host offers, for receipts (no admission role).
std::string diagnosticJsonString(const char*value);
std::string hostRangesJson(Instance&i,OfxImageEffectHandle effect){
 std::ostringstream o;o.precision(17);o<<'{';bool first=true;
 auto put=[&](const char*name,OfxPropertySetHandle p,const char*key){double v[2]={std::nan(""),std::nan("")};auto s0=prop->propGetDouble(p,key,0,&v[0]);prop->propGetDouble(p,key,1,&v[1]);if(!first)o<<',';first=false;o<<'"'<<name<<"\":"<<(s0==kOfxStatOK?"["+cadenceJsonNumber(v[0])+","+cadenceJsonNumber(v[1])+"]":std::string("null"));};
 OfxPropertySetHandle sp,op;fx->clipGetPropertySet(i.source,&sp);fx->clipGetPropertySet(i.output,&op);
 put("source_frame_range",sp,kOfxImageEffectPropFrameRange);put("source_unmapped_frame_range",sp,kOfxImageEffectPropUnmappedFrameRange);
 put("output_frame_range",op,kOfxImageEffectPropFrameRange);put("output_unmapped_frame_range",op,kOfxImageEffectPropUnmappedFrameRange);
 put("effect_frame_range",properties(effect),kOfxImageEffectPropFrameRange);
 double ta=std::nan(""),tb=std::nan("");if(timeline&&timeline->getTimeBounds)timeline->getTimeBounds(effect,&ta,&tb);
 double duration=std::nan("");auto ds=prop->propGetDouble(properties(effect),kOfxImageEffectInstancePropEffectDuration,0,&duration);
 o<<",\"host_name\":"<<diagnosticJsonString(hostName().c_str())<<",\"filmworkz_host\":"<<(filmworkzHost()?"true":"false");
 o<<",\"timeline_bounds\":["<<cadenceJsonNumber(ta)<<','<<cadenceJsonNumber(tb)<<"],\"effect_duration\":"<<(ds==kOfxStatOK?cadenceJsonNumber(duration):"null")<<",\"effect_duration_status\":"<<ds
  <<",\"sequence_frame_range\":["<<cadenceJsonNumber(i.sequenceFirst)<<','<<cadenceJsonNumber(i.sequenceLast)<<"],\"sequence_status\":"<<i.sequenceStatus<<",\"sequence_interactive\":"<<i.sequenceInteractive<<'}';return o.str();
}
struct Cadence {double value;const char*source;std::string hostJson{};double overrideRate=0.;};
std::string cadenceJsonNumber(double value){if(!std::isfinite(value))return std::isnan(value)?"\"nan\"":(value>0?"\"infinity\"":"\"-infinity\"");std::ostringstream out;out.precision(17);out<<value;return out.str();}
Cadence sourceCadence(Instance&i,OfxImageEffectHandle effect,double time){
 OfxPropertySetHandle p;check(fx->clipGetPropertySet(i.source,&p),"source properties");
 double mapped=std::numeric_limits<double>::quiet_NaN(),unmapped=mapped,project=mapped;
 auto sm=prop->propGetDouble(p,kOfxImageEffectPropFrameRate,0,&mapped);
 auto su=prop->propGetDouble(p,kOfxImageEffectPropUnmappedFrameRate,0,&unmapped);
 auto sp=prop->propGetDouble(properties(effect),kOfxImageEffectPropFrameRate,0,&project);
 Cadence chosen{mapped,"source_mapped"};
 if(sm==kOfxStatErrUnknown){chosen={unmapped,"source_unmapped"};if(su==kOfxStatErrUnknown)chosen={project,"instance_project"};}
 double overrideRate=0.;check(params->paramGetValueAtTime(i.cadence,time,&overrideRate),"source frame rate override");
 require(std::isfinite(overrideRate)&&overrideRate>=0.&&overrideRate<=240.,"invalid source frame rate override");
 auto selected=sm==kOfxStatErrUnknown?(su==kOfxStatErrUnknown?sp:su):sm;
 if(overrideRate>0.){chosen={overrideRate,"explicit_override"};selected=kOfxStatOK;}
 std::ostringstream diagnostic;diagnostic.precision(17);diagnostic<<"Fabiocolor cadence diagnostic: action_time="<<time<<" source_mapped="<<mapped<<" status="<<sm<<" source_unmapped="<<unmapped<<" status="<<su<<" instance_project="<<project<<" status="<<sp<<" explicit_override="<<overrideRate<<" selected="<<chosen.source<<" value="<<chosen.value;
 fcd::log::debug("cadence",diagnostic.str());if(messages)messages->message(effect,kOfxMessageLog,"fabiocolor-cadence-diagnostic","%s",diagnostic.str().c_str());
 require(selected==kOfxStatOK&&std::isfinite(chosen.value)&&chosen.value>0&&chosen.value<=240,"unsupported sampling cadence; "+diagnostic.str());
 std::ostringstream raw;raw<<"{\"mapped\":{\"value\":"<<cadenceJsonNumber(mapped)<<",\"status\":"<<sm<<"},\"unmapped\":{\"value\":"<<cadenceJsonNumber(unmapped)<<",\"status\":"<<su<<"},\"project\":{\"value\":"<<cadenceJsonNumber(project)<<",\"status\":"<<sp<<"}}";chosen.hostJson=raw.str();chosen.overrideRate=overrideRate;
 return chosen;
}

int frameTime(OfxPropertySetHandle p){double t=number(p,kOfxPropTime);require(t==std::round(t)&&std::abs(t)<=1e9,"fractional frame times are unsupported");return int(t);}
// Reduced render scales (Resolve Color-page node thumbnails, proxy viewers) are
// processed on the delivered pixel grid; final renders arrive at scale 1.
void scaleOne(OfxPropertySetHandle p){for(int k=0;k<2;++k){double v=number(p,kOfxImageEffectPropRenderScale,k);require(std::isfinite(v)&&v>0.&&v<=1.,"render scale must be in (0,1]");}}
float decodeShort(uint16_t value){return float(value)/65535.f;}
uint16_t encodeShort(float value){
 require(std::isfinite(value),"nonfinite Short output");
 double scaled=std::clamp(double(value),0.,1.)*65535.;
 double lower=std::floor(scaled),fraction=scaled-lower;
 uint32_t rounded=uint32_t(lower);
 if(fraction>.5||(fraction==.5&&(rounded&1)))++rounded;
 return uint16_t(rounded);
}
// IEEE 754 binary16 transport; bit operations make rounding independent of
// the host's floating-point rounding mode. No [0,1] clamp is applied to HALF.
enum class PixelDepth {Float, Half, Short};
float decodeHalf(uint16_t value){
 uint32_t sign=uint32_t(value&0x8000u)<<16,exponent=(value>>10)&31u,mantissa=value&1023u,bits=sign;
 require(exponent!=31u,"nonfinite Half input");
 if(exponent){bits|=(exponent+112u)<<23;bits|=mantissa<<13;}
 else if(mantissa){int power=-14;while(!(mantissa&1024u)){mantissa<<=1;--power;}bits|=uint32_t(power+127)<<23;bits|=(mantissa&1023u)<<13;}
 float result;std::memcpy(&result,&bits,4);return result;
}
uint16_t encodeHalf(float value){
 require(std::isfinite(value),"nonfinite Half output");
 uint32_t bits;std::memcpy(&bits,&value,4);uint16_t sign=uint16_t((bits>>16)&0x8000u);
 uint32_t magnitude=bits&0x7fffffffu,mantissa=magnitude&0x7fffffu;
 if(magnitude==0)return sign;
 int power=int(magnitude>>23)-127;
 if(power < -25)return sign;
 uint32_t rounded=0;
 if(power < -14){
  unsigned shift=unsigned(-power-1);uint32_t significand=0x800000u|mantissa;
  rounded=significand>>shift;uint32_t remainder=significand&((1u<<shift)-1u),tie=1u<<(shift-1u);
  if(remainder>tie||(remainder==tie&&(rounded&1u)))++rounded;
  return uint16_t(sign|rounded); // A rounded subnormal may become 0x0400.
 }
 require(power<=15,"Half output exceeds finite binary16 range");
 uint32_t exponent=uint32_t(power+15);rounded=mantissa>>13;uint32_t remainder=mantissa&8191u;
 if(remainder>4096u||(remainder==4096u&&(rounded&1u)))++rounded;
 if(rounded==1024u){rounded=0;++exponent;}
 require(exponent<31u,"Half output rounds to infinity");
 return uint16_t(sign|(exponent<<10)|rounded);
}
std::string diagnosticJsonString(const char*value){
 if(!value)return "null";
 std::string out="\"";const char*hex="0123456789abcdef";
 for(const unsigned char* p=reinterpret_cast<const unsigned char*>(value);*p;++p){
  if(*p=='"'||*p=='\\'){out+='\\';out+=char(*p);}
  else if(*p<32){out+="\\u00";out+=hex[*p>>4];out+=hex[*p&15];}
  else out+=char(*p);
 }
 return out+'"';
}
std::string hostDepthDiagnostic(OfxImageEffectHandle effect){
 int dimension=-1;OfxStatus dimensionStatus=kOfxStatErrMissingHostFeature;
 if(host&&host->host&&prop->propGetDimension)dimensionStatus=prop->propGetDimension(host->host,kOfxImageEffectPropSupportedPixelDepths,&dimension);
 const int count=dimensionStatus==kOfxStatOK?std::max(0,std::min(dimension,32)):0;
 std::ostringstream data;data<<"{\"dimension_status\":"<<dimensionStatus<<",\"dimension\":"<<dimension<<",\"truncated\":"<<(dimensionStatus==kOfxStatOK&&dimension>32?"true":"false")<<",\"values\":[";
 for(int index=0;index<count;++index){char*value=nullptr;auto status=prop->propGetString(host->host,kOfxImageEffectPropSupportedPixelDepths,index,&value);if(index)data<<',';data<<"{\"index\":"<<index<<",\"status\":"<<status<<",\"value\":"<<diagnosticJsonString(status==kOfxStatOK?value:nullptr)<<'}';}
 data<<"]}";auto result=data.str();
 fcd::log::debug("host_depths",result);if(messages)messages->message(effect,kOfxMessageLog,"fabiocolor-host-depths","Fabiocolor host supported pixel depths diagnostic: %s",result.c_str());
 return result;
}
// Per-image host admission log; opt-in (FABIOCOLOR_DEFLICKER_IMAGE_DIAGNOSTICS=1)
// because hosts such as Nuke print every message and it slows rendering.
bool imageDiagnostics(){static const bool on=[]{auto*v=std::getenv("FABIOCOLOR_DEFLICKER_IMAGE_DIAGNOSTICS");return v&&std::strcmp(v,"1")==0;}();return on;}
// Nuke images carry a bounding box that can be smaller than the format (after
// a fit reformat, transform or crop) and can change from frame to frame. The
// effect is defined on the whole frame with black outside the picture, so in
// Nuke the effect works on the project frame: its RoD is the
// project rectangle and each image is placed in it with black outside.
bool nukeHost(){static const bool on=[]{if(!host||!host->host)return false;char*name=nullptr;return prop->propGetString(host->host,kOfxPropName,0,&name)==kOfxStatOK&&name&&std::strncmp(name,"uk.co.thefoundry.nuke",21)==0;}();return on;}
struct Image {
 OfxPropertySetHandle handle=nullptr; char*data=nullptr; std::array<int,4>b{},rod{};int stride=0,channels=0,sampleBytes=0;PixelDepth depth=PixelDepth::Float;bool premult=false;
 Image(OfxImageClipHandle clip,int t,OfxImageEffectHandle effect=nullptr,const char*role="probe",const OfxRectD*region=nullptr){
  if(auto s=fx->clipGetImage(clip,t,region,&handle);s!=kOfxStatOK)throw HostImageUnavailable(s,std::string("host did not provide the ")+role+" image for frame "+std::to_string(t)+" (OFX status="+std::to_string(s)+")");
  try {
   require(handle,"null host image");
   if(effect&&((messages&&imageDiagnostics())||fcd::log::enabled(fcd::log::Debug))){
    std::ostringstream d;d.precision(17);d<<"Fabiocolor image admission diagnostic: role="<<role<<" frame="<<t;
    for(auto key:{kOfxImageEffectPropPixelDepth,kOfxImageEffectPropComponents,kOfxImageEffectPropPreMultiplication,kOfxImagePropField}){char*value=nullptr;auto status=prop->propGetString(handle,key,0,&value);d<<" "<<key<<"="<<(value?value:"<absent>")<<" status="<<status;}
    for(auto key:{kOfxImagePropPixelAspectRatio,kOfxImageEffectPropRenderScale}){int count=std::strcmp(key,kOfxImageEffectPropRenderScale)==0?2:1;for(int index=0;index<count;++index){double value=std::numeric_limits<double>::quiet_NaN();auto status=prop->propGetDouble(handle,key,index,&value);d<<" "<<key<<"["<<index<<"]="<<value<<" status="<<status;}}
    for(auto key:{kOfxImagePropBounds,kOfxImagePropRegionOfDefinition}){std::array<int,4>values{};auto status=prop->propGetIntN(handle,key,4,values.data());d<<" "<<key<<"=["<<values[0]<<","<<values[1]<<","<<values[2]<<","<<values[3]<<"] status="<<status;}
    int bytes=0;auto status=prop->propGetInt(handle,kOfxImagePropRowBytes,0,&bytes);d<<" rowBytes="<<bytes<<" status="<<status;
    fcd::log::debug("image_admission",d.str());if(messages&&imageDiagnostics())messages->message(effect,kOfxMessageLog,"fabiocolor-image-admission","%s",d.str().c_str());
   }
   auto token=str(handle,kOfxImageEffectPropPixelDepth);require(token==kOfxBitDepthFloat||token==kOfxBitDepthHalf||token==kOfxBitDepthShort,"Float, Half or unsigned Short RGB/RGBA required");depth=token==kOfxBitDepthFloat?PixelDepth::Float:token==kOfxBitDepthHalf?PixelDepth::Half:PixelDepth::Short;sampleBytes=depth==PixelDepth::Float?4:2;
   auto c=str(handle,kOfxImageEffectPropComponents);channels=c==kOfxImageComponentRGB?3:c==kOfxImageComponentRGBA?4:0;require(channels,"RGB/RGBA required");
   premult=channels==4&&str(handle,kOfxImageEffectPropPreMultiplication)==kOfxImagePreMultiplied;
   scaleOne(handle);{auto field=str(handle,kOfxImagePropField);require(field.empty()||field==kOfxImageFieldNone,"fielded images unsupported: image field "+field);}  // empty: unfielded (some hosts)
   // Pixel aspect does not enter the arithmetic: the stored pixel grid is
   // processed as is (PAL/NTSC SD), never resampled.
   {double par=number(handle,kOfxImagePropPixelAspectRatio);require(std::isfinite(par)&&par>0.,"invalid pixel aspect ratio");}
   check(prop->propGetIntN(handle,kOfxImagePropBounds,4,b.data()),"image bounds");stride=integer(handle,kOfxImagePropRowBytes);
   void*p=nullptr;check(prop->propGetPointer(handle,kOfxImagePropData,0,&p),"image pixels");data=static_cast<char*>(p);
   require(data&&b[2]>b[0]&&b[3]>b[1]&&int64_t(b[2])-b[0]<=16384&&int64_t(b[3])-b[1]<=16384,"invalid image bounds/data");
   require(std::abs(int64_t(stride))>=int64_t(width())*channels*sampleBytes,"insufficient rowBytes");
   check(prop->propGetIntN(handle,kOfxImagePropRegionOfDefinition,4,rod.data()),"image RoD");
  }catch(...){if(handle)fx->clipReleaseImage(handle);handle=nullptr;throw;}
 }
 // Copy of src placed in the pixel rectangle frame, black (zero) outside src's bounds.
 std::vector<char> owned;
 Image(const Image&src,const std::array<int,4>&frame):b(frame),rod(frame),channels(src.channels),sampleBytes(src.sampleBytes),depth(src.depth),premult(src.premult){
  require(frame[2]>frame[0]&&frame[3]>frame[1]&&int64_t(frame[2])-frame[0]<=16384&&int64_t(frame[3])-frame[1]<=16384,"invalid project frame");
  const int pixelBytes=channels*sampleBytes;stride=width()*pixelBytes;owned.assign(size_t(stride)*height(),0);data=owned.data();
  const int x0=std::max(frame[0],src.b[0]),x1=std::min(frame[2],src.b[2]),y0=std::max(frame[1],src.b[1]),y1=std::min(frame[3],src.b[3]);
  for(int y=y0;y<y1;++y)if(x1>x0)std::memcpy(data+int64_t(y-frame[1])*stride+int64_t(x0-frame[0])*pixelBytes,src.data+int64_t(y-src.b[1])*src.stride+int64_t(x0-src.b[0])*pixelBytes,size_t(x1-x0)*pixelBytes);
 }
 ~Image(){if(handle)fx->clipReleaseImage(handle);} Image(const Image&)=delete;
 int width()const{return b[2]-b[0];}int height()const{return b[3]-b[1];}
 char*row(int topdown)const{return data+int64_t(height()-1-topdown)*stride;}
 char*sample(int x,int y,int c)const{return row(y)+(int64_t(x)*channels+c)*sampleBytes;}
 float read(int x,int y,int c)const{if(sampleBytes==4){float v;std::memcpy(&v,sample(x,y,c),4);return v;}uint16_t v;std::memcpy(&v,sample(x,y,c),2);return depth==PixelDepth::Half?decodeHalf(v):decodeShort(v);}
 bool partial()const{return b!=rod;}
 bool opaque(int x,int y)const{if(sampleBytes==4)return read(x,y,3)==1.f;uint16_t v;std::memcpy(&v,sample(x,y,3),2);return v==(depth==PixelDepth::Half?0x3c00u:65535u);}
 void write(int x,int y,int c,float v)const{if(sampleBytes==4)std::memcpy(sample(x,y,c),&v,4);else{auto q=depth==PixelDepth::Half?encodeHalf(v):encodeShort(v);std::memcpy(sample(x,y,c),&q,2);}}
};
// Optional exact host identifiers admit source reuse only in an acknowledged
// private session. Unknown, empty and truncated identifiers remain fresh inputs.
// Escape bytes outside printable ASCII too, so even a malformed host string
// cannot make this bounded diagnostic invalid JSON.
std::string inputImageIdentity(const Image&image,int frame,std::string*cacheIdentifier=nullptr){
 if(cacheIdentifier)cacheIdentifier->clear();
 // Copies placed in another frame (Nuke boxes, partial images) have no host handle.
 char*value=nullptr;const auto status=image.handle?prop->propGetString(image.handle,kOfxImagePropUniqueIdentifier,0,&value):kOfxStatErrBadHandle;
 constexpr size_t limit=1024;size_t n=0;bool truncated=false;std::string identifier="null";
 if(status==kOfxStatOK&&value){
  while(n<limit&&value[n])++n;truncated=n==limit&&value[n]!=0;identifier="\"";const char*hex="0123456789abcdef";
  if(cacheIdentifier&&n&&!truncated)*cacheIdentifier=std::string(value,n);
  for(size_t i=0;i<n;++i){const auto c=static_cast<unsigned char>(value[i]);if(c=='\"'||c=='\\'){identifier+='\\';identifier+=char(c);}else if(c<32||c>=127){identifier+="\\u00";identifier+=hex[c>>4];identifier+=hex[c&15];}else identifier+=char(c);}identifier+='\"';
 }
 std::ostringstream out;out<<"{\"frame\":"<<frame<<",\"status\":"<<status<<",\"identifier\":"<<identifier<<",\"truncated\":"<<(truncated?"true":"false")<<",\"limit_bytes\":"<<limit<<"}";return out.str();
}
// Optional descriptor diagnostics only; never advertise GPU rendering or
// interpret image/action stream pointers. Missing/unknown values are null.
std::string hostGpuCapabilities(){
 std::ostringstream out;out<<"{\"schema\":1,\"scope\":\"optional_host_descriptor_strings_only\",\"properties\":[";bool first=true;
 for(const char*name:{"OfxImageEffectPropCudaRenderSupported","OfxImageEffectPropCudaStreamSupported","OfxImageEffectPropMetalRenderSupported","OfxImageEffectPropOpenCLRenderSupported","OfxImageEffectPropOpenCLSupported","OfxImageEffectPropOpenGLRenderSupported"}){
  char*value=nullptr;auto status=host&&host->host?prop->propGetString(host->host,name,0,&value):kOfxStatErrUnknown;if(!first)out<<',';first=false;out<<"{\"name\":\""<<name<<"\",\"status\":"<<status<<",\"value\":";bool truncated=false;
  if(status==kOfxStatOK&&value){out<<'"';size_t n=0;const char*hex="0123456789abcdef";while(n<128&&value[n]){auto c=static_cast<unsigned char>(value[n++]);if(c=='"'||c=='\\')out<<'\\'<<char(c);else if(c<32||c>=127)out<<"\\u00"<<hex[c>>4]<<hex[c&15];else out<<char(c);}truncated=n==128&&value[n]!=0;out<<'"';}else out<<"null";
  out<<",\"truncated\":"<<(truncated?"true":"false")<<'}';
 }out<<"]}";return out.str();
}
// A Float-only packing block bounds extra storage while amortizing row writes.
// Image::row retains signed strides/origins; memcpy admits unaligned host data.
constexpr size_t inputPackingBlockBytes=1024*1024;
size_t inputPackingSamples(const Image&image){
 const size_t samples=size_t(image.width())*3;
 if(image.depth!=PixelDepth::Float)return samples; // Keep Half/Short row path.
 const size_t rows=std::min(size_t(image.height()),std::max(size_t(1),inputPackingBlockBytes/(samples*sizeof(float))));
 return samples*rows;
}
class VectorSink:public std::streambuf {
 char*data_;size_t size_,used_=0;
protected:
 std::streamsize xsputn(const char*s,std::streamsize n)override{require(used_+size_t(n)<=size_,"packed frame exceeds expected size",kOfxStatErrMemory);std::memcpy(data_+used_,s,size_t(n));used_+=size_t(n);return n;}
 int_type overflow(int_type)override{return traits_type::eof();}
public:
 VectorSink(char*data,size_t size):data_(data),size_(size){}
 size_t used()const{return used_;}
};
// Compares the packed byte stream with a retained slot; no allocation or copy.
class CompareSink:public std::streambuf {
 const char*data_;size_t size_,used_=0;bool equal_=true;
protected:
 std::streamsize xsputn(const char*s,std::streamsize n)override{if(equal_&&(used_+size_t(n)>size_||std::memcmp(data_+used_,s,size_t(n))!=0))equal_=false;used_+=size_t(n);return n;}
 int_type overflow(int_type)override{return traits_type::eof();}
public:
 CompareSink(const void*data,size_t size):data_(static_cast<const char*>(data)),size_(size){}
 bool equal()const{return equal_&&used_==size_;}
};
void writeInputPixels(const Image&image,std::ostream&input,std::vector<float>&buffer);
// Runs the unchanged packing/validation path (finite RGB, opaque premult alpha).
bool packedEquals(const Image&image,const std::vector<float>&slot,std::vector<float>&buffer){
 if(image.depth==PixelDepth::Float){
  // Bit identity with an admitted (finite) slot implies finite input.
  const int w=image.width(),h=image.height();const size_t samples=size_t(w)*3;if(slot.size()!=samples*size_t(h))return false;
  for(int y=0;y<h;++y){
   const char*source=image.row(y);const char*reference=reinterpret_cast<const char*>(slot.data()+size_t(y)*samples);
   if(image.channels==3){if(std::memcmp(source,reference,samples*4)!=0)return false;continue;}
   uint32_t diff=0;for(int x=0;x<w;++x){uint32_t a[3],b[3];std::memcpy(a,source+size_t(x)*16,12);std::memcpy(b,reference+size_t(x)*12,12);diff|=(a[0]^b[0])|(a[1]^b[1])|(a[2]^b[2]);}
   if(diff)return false;
  }
  return true;
 }
 CompareSink sink(slot.data(),slot.size()*sizeof(float));std::ostream out(&sink);writeInputPixels(image,out,buffer);return bool(out)&&sink.equal();
}
std::shared_ptr<const std::vector<float>> packInputPixels(const Image&image,std::vector<float>&buffer){
 auto packed=std::make_shared<std::vector<float>>(size_t(image.width())*image.height()*3);
 VectorSink sink(reinterpret_cast<char*>(packed->data()),packed->size()*sizeof(float));std::ostream out(&sink);
 writeInputPixels(image,out,buffer);require(bool(out)&&sink.used()==packed->size()*sizeof(float),"input packing incomplete",kOfxStatFailed);
 return packed;
}
void writeInputPixels(const Image&image,std::ostream&input,std::vector<float>&buffer){
 const int w=image.width(),h=image.height();const size_t samples=size_t(w)*3;
 require(buffer.size()>=samples,"input packing buffer too small",kOfxStatErrMemory);
 if(image.depth!=PixelDepth::Float){
  for(int y=0;y<h;++y){for(int x=0;x<w;++x)for(int c=0;c<3;++c){float v=image.read(x,y,c);require(std::isfinite(v),"nonfinite RGB input");buffer[size_t(x)*3+c]=v;}input.write(reinterpret_cast<char*>(buffer.data()),samples*4);}
  return;
 }
 const int rowsPerBlock=int(buffer.size()/samples);
 for(int first=0;first<h;first+=rowsPerBlock){
  const int rows=std::min(rowsPerBlock,h-first);
  for(int offset=0;offset<rows;++offset){
   const int y=first+offset;
   float*row=buffer.data()+size_t(offset)*samples;const char*source=image.row(y);
   if(image.channels==3)std::memcpy(row,source,samples*4);
   else for(int x=0;x<w;++x)std::memcpy(row+size_t(x)*3,source+size_t(x)*16,12);
   for(size_t c=0;c<samples;++c)require(std::isfinite(row[c]),"nonfinite RGB input");
  }
  input.write(reinterpret_cast<char*>(buffer.data()),size_t(rows)*samples*4);
 }
}
std::string env(const char*k){auto*v=std::getenv(k);return v?v:"";}
// Only this fixed string map is accepted from an operator-owned bundle config.
std::map<std::string,std::string> parseConfig(const std::string&s){
 size_t i=0;auto ws=[&](){while(i<s.size()&&(s[i]==' '||s[i]=='\n'||s[i]=='\r'||s[i]=='\t'))++i;};
 auto text=[&](){ws();require(i<s.size()&&s[i++]=='"',"runtime config requires strings");std::string v;bool closed=false;while(i<s.size()){char c=s[i++];if(c=='"'){closed=true;break;}if(c=='\\'){require(i<s.size(),"invalid config escape");c=s[i++];require(c=='"'||c=='\\'||c=='/',"unsupported config escape: use UTF-8 paths");}require(static_cast<unsigned char>(c)>=32,"control characters forbidden in config");v+=c;}require(closed,"unterminated runtime config");return v;};
 ws();require(i<s.size()&&s[i++]=='{',"runtime config must be an object");std::map<std::string,std::string> values;ws();if(i<s.size()&&s[i]=='}'){++i;}else for(;;){auto key=text();require(key=="python"||key=="device"||key=="audit_directory"||key=="profile","unknown runtime config key");ws();require(i<s.size()&&s[i++]==':',"invalid runtime config");auto value=text();require(values.emplace(key,value).second,"duplicate runtime config key");ws();require(i<s.size(),"truncated runtime config");char c=s[i++];if(c=='}')break;require(c==',',"invalid runtime config separator");}ws();require(i==s.size(),"trailing runtime config data");return values;
}
struct RuntimeConfig {std::string python,device,audit,script,profile;fcd::WorkerEnvironment workerEnvironment;std::string workerEnvironmentIdentity;};
RuntimeConfig runtimeConfig(){
 fs::path module;
#ifdef _WIN32
 HMODULE own=nullptr;require(GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,reinterpret_cast<LPCWSTR>(&runtimeConfig),&own)!=0,"cannot locate plugin module");std::vector<wchar_t> name(32768);DWORD count=GetModuleFileNameW(own,name.data(),DWORD(name.size()));require(count&&count<name.size(),"cannot locate plugin module path");module=fs::path(std::wstring(name.data(),count));
#else
 Dl_info info{};require(dladdr(reinterpret_cast<void*>(&runtimeConfig),&info)&&info.dli_fname,"cannot locate plugin module");module=fs::absolute(info.dli_fname);
#endif
 std::map<std::string,std::string> values;auto config=module.parent_path().parent_path()/"Resources"/"runtime.json";if(fs::exists(config)){require(fs::is_regular_file(config)&&!fs::is_symlink(config)&&fs::file_size(config)<=16384,"unsafe runtime config");std::ifstream stream(config);std::string content((std::istreambuf_iterator<char>(stream)),{});values=parseConfig(content);}
 RuntimeConfig r{values["python"],values["device"],values["audit_directory"],env("FABIOCOLOR_DEFLICKER_WORKER_SCRIPT"),values["profile"]};
#ifdef _WIN32
 r.workerEnvironment=fcd::readWorkerEnvironment(module.parent_path().parent_path()/"Resources"/"worker-environment.json",r.workerEnvironmentIdentity);
#endif
 auto override=[&](const char*k,std::string&v){auto value=env(k);if(!value.empty())v=value;};override("FABIOCOLOR_DEFLICKER_PYTHON",r.python);override("FABIOCOLOR_DEFLICKER_DEVICE",r.device);override("FABIOCOLOR_DEFLICKER_AUDIT_DIR",r.audit);
 if(r.device.empty()){
#ifdef __APPLE__
 r.device="mps";
#else
 r.device="cuda";
#endif
 }
 require(r.device=="mps"||r.device=="cuda","device must be mps or cuda");
 #ifdef FCD_WITH_CUDA_ENGINE
 // The in-process engine needs no worker; the worker route still requires its profile.
 const bool engineRoute=r.script.empty()&&env("FABIOCOLOR_DEFLICKER_ENGINE")!="worker";
 #else
 const bool engineRoute=false;
 #endif
 require(r.device!="cuda"||r.profile=="cuda_candidate"||engineRoute,"CUDA requires explicit cuda_candidate profile in operator-owned runtime.json");
 require(r.device!="mps"||r.profile.empty()||r.profile=="mps","runtime profile does not match MPS device");return r;
}
// Exclusive temporary payload creation; never truncate an existing path.
class ExclusiveFrameBuffer:public std::streambuf {
#ifdef _WIN32
 HANDLE file_=INVALID_HANDLE_VALUE;
#else
 int file_=-1;
#endif
protected:
 std::streamsize xsputn(const char*data,std::streamsize count)override{
  std::streamsize done=0;while(done<count){
#ifdef _WIN32
   DWORD written=0;auto batch=DWORD(std::min<std::streamsize>(count-done,1024*1024));if(!WriteFile(file_,data+done,batch,&written,nullptr)||!written)break;done+=written;
#else
   auto written=::write(file_,data+done,size_t(count-done));if(written<0&&errno==EINTR)continue;if(written<=0)break;done+=written;
#endif
  }return done;
 }
public:
 explicit ExclusiveFrameBuffer(const fs::path&path){
#ifdef _WIN32
  file_=CreateFileW(path.c_str(),GENERIC_WRITE,FILE_SHARE_READ,nullptr,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);require(file_!=INVALID_HANDLE_VALUE,"cannot exclusively create source frame",kOfxStatFailed);
#else
  file_=::open(path.c_str(),O_WRONLY|O_CREAT|O_EXCL,0600);require(file_>=0,"cannot exclusively create source frame",kOfxStatFailed);
#endif
 }
 void finish(){
#ifdef _WIN32
  auto file=file_;file_=INVALID_HANDLE_VALUE;require(CloseHandle(file)!=0,"source frame close failed",kOfxStatFailed);
#else
  int file=file_;file_=-1;require(::close(file)==0,"source frame close failed",kOfxStatFailed);
#endif
 }
 ~ExclusiveFrameBuffer(){
#ifdef _WIN32
  if(file_!=INVALID_HANDLE_VALUE)CloseHandle(file_);
#else
  if(file_>=0)::close(file_);
#endif
 }
};
struct Workspace {
 fs::path path;
 Workspace(const std::string&root){fs::path base=root.empty()?fs::temp_directory_path():fs::u8path(root);require(fs::is_directory(base),"audit directory does not exist",kOfxStatErrValue);std::random_device r;for(int i=0;i<20;++i){path=base/("fabiocolor-deflicker-"+std::to_string(r())+"-"+std::to_string(r()));if(fs::create_directory(path)){fs::permissions(path,fs::perms::owner_all,fs::perm_options::replace);return;}}throw Error(kOfxStatErrMemory,"cannot allocate private worker directory");}
 ~Workspace(){// Keep small receipts/logs for custody; remove only this render's pixel transfer files.
  if(workerCleanupFailed)return; // Preserve transfer operands if an owned child exit was not verified.
  std::error_code ec;for(auto n:{"input.rgb32","output.rgb32","output.pending"})fs::remove(path/n,ec);
  for(int index=0;index<11;++index)fs::remove(path/("frame-"+std::to_string(index)+".rgb32"),ec);
 }
};
#ifdef _WIN32
std::wstring quote(const std::wstring&s){std::wstring o=L"\"";int n=0;for(wchar_t c:s){if(c==L'\\'){++n;continue;}if(c==L'\"'){o.append(n*2+1,L'\\');o+=c;}else{o.append(n,L'\\');o+=c;}n=0;}o.append(n*2,L'\\');return o+L"\"";}
#endif
void runOneShotWorker(OfxImageEffectHandle effect,const fs::path&dir,const RuntimeConfig&config){
 auto python=config.python;require(!python.empty()&&fs::u8path(python).is_absolute()&&fs::is_regular_file(python),"set FABIOCOLOR_DEFLICKER_PYTHON to an absolute installed GPU Python executable",kOfxStatErrMissingHostFeature);
 auto script=config.script;if(!script.empty())require(fs::u8path(script).is_absolute()&&fs::is_regular_file(script),"worker script must be an absolute trusted file",kOfxStatErrValue);
 std::vector<std::string> args={python,"-I"};if(script.empty()){args.push_back("-m");args.push_back("fabiocolor_deflicker.ofx_worker");}else args.push_back(script);args.push_back(dir.u8string());
 auto start=std::chrono::steady_clock::now();
#ifdef _WIN32
 std::wstring command;for(auto&a:args){if(!command.empty())command+=L' ';command+=quote(fs::u8path(a).wstring());}
 auto childEnvironment=fcd::windowsWorkerEnvironment(config.workerEnvironment);
 STARTUPINFOW si{};si.cb=sizeof(si);PROCESS_INFORMATION pi{};
 require(CreateProcessW(fs::u8path(python).c_str(),command.data(),nullptr,nullptr,FALSE,CREATE_NO_WINDOW|(childEnvironment.empty()?0:CREATE_UNICODE_ENVIRONMENT),childEnvironment.empty()?nullptr:childEnvironment.data(),nullptr,&si,&pi)!=0,"cannot start GPU worker",kOfxStatFailed);
 CloseHandle(pi.hThread);DWORD code=1;
 while(WaitForSingleObject(pi.hProcess,20)==WAIT_TIMEOUT){if(fx->abort(effect)||std::chrono::steady_clock::now()-start>std::chrono::minutes(30)){TerminateProcess(pi.hProcess,1);WaitForSingleObject(pi.hProcess,INFINITE);CloseHandle(pi.hProcess);throw Error(kOfxStatFailed,"worker aborted or timed out");}}
 GetExitCodeProcess(pi.hProcess,&code);CloseHandle(pi.hProcess);require(code==0,"GPU worker failed; inspect worker receipt",kOfxStatFailed);
#else
 // posix_spawn avoids executing allocator/runtime code after fork in a multithreaded host.
 std::vector<char*> argv;for(auto&a:args)argv.push_back(a.data());argv.push_back(nullptr);
 posix_spawn_file_actions_t actions;posix_spawn_file_actions_init(&actions);
 posix_spawn_file_actions_addopen(&actions,STDOUT_FILENO,(dir/"worker.log").c_str(),O_WRONLY|O_CREAT|O_EXCL,0600);
 posix_spawn_file_actions_adddup2(&actions,STDOUT_FILENO,STDERR_FILENO);
 pid_t pid=0;int launch=posix_spawn(&pid,python.c_str(),&actions,nullptr,argv.data(),environ);posix_spawn_file_actions_destroy(&actions);require(launch==0,"cannot start GPU worker",kOfxStatFailed);
 int status=0;
 for(;;){auto done=waitpid(pid,&status,WNOHANG);if(done==pid)break;if(done<0){kill(pid,SIGKILL);waitpid(pid,&status,0);throw Error(kOfxStatFailed,"worker wait failed");}if(fx->abort(effect)||std::chrono::steady_clock::now()-start>std::chrono::minutes(30)){kill(pid,SIGTERM);for(int i=0;i<50;++i){if(waitpid(pid,&status,WNOHANG)==pid)throw Error(kOfxStatFailed,"worker aborted");std::this_thread::sleep_for(std::chrono::milliseconds(20));}kill(pid,SIGKILL);waitpid(pid,&status,0);throw Error(kOfxStatFailed,"worker aborted or timed out");}std::this_thread::sleep_for(std::chrono::milliseconds(20));}
 require(WIFEXITED(status)&&WEXITSTATUS(status)==0,"GPU worker failed; inspect worker.log/failure.json",kOfxStatFailed);
#endif
}
bool workerInputReuse(const RuntimeConfig&r){
 // CUDA and MPS installations use resident inputs without user setup
 // (MPS bit-identity verified against full-window upload, 2026-10-16).
 if(env("FABIOCOLOR_DEFLICKER_DISABLE_INPUT_REUSE")=="1")return false;
 return(r.device=="cuda"&&r.profile=="cuda_candidate")||(r.device=="mps"&&(r.profile.empty()||r.profile=="mps"))||env("FABIOCOLOR_DEFLICKER_INPUT_REUSE")=="1";
}
std::string configIdentity(const RuntimeConfig&r){
 // Delimit every operator-owned setting unambiguously; changing it restarts the child.
 std::string key;for(auto&v:{r.python,r.device,r.audit,r.script,r.profile,r.workerEnvironmentIdentity,env("FABIOCOLOR_DEFLICKER_INPUT_REUSE"),env("FABIOCOLOR_DEFLICKER_DISABLE_INPUT_REUSE")})key+=std::to_string(v.size())+":"+v;return key;
}
std::string hexPath(const fs::path&path){
 auto value=path.u8string();require(path.is_absolute()&&!value.empty()&&value.size()<=16384,"invalid persistent workspace path");
 const char*hex="0123456789abcdef";std::string encoded;encoded.reserve(value.size()*2);for(unsigned char c:value){encoded+=hex[c>>4];encoded+=hex[c&15];}return encoded;
}
std::vector<std::string> wireFields(const std::string&line){std::vector<std::string>fields;size_t start=0;for(size_t pos=0;pos<line.size();++pos)if(line[pos]=='\t'||line[pos]=='\n'){fields.push_back(line.substr(start,pos-start));start=pos+1;}require(start==line.size(),"unterminated worker capability",kOfxStatFailed);return fields;}
bool hexToken(const std::string&value){return value.size()==32&&std::all_of(value.begin(),value.end(),[](char c){return(c>='0'&&c<='9')||(c>='a'&&c<='f');});}
uint64_t wireUnsigned(const std::string&value){require(!value.empty()&&value.size()<=20&&std::all_of(value.begin(),value.end(),[](char c){return c>='0'&&c<='9';}),"invalid worker cache capacity",kOfxStatFailed);auto result=std::stoull(value);require(std::to_string(result)==value,"noncanonical worker cache capacity",kOfxStatFailed);return result;}
std::string opaqueToken(){std::random_device random;std::ostringstream token;token<<std::hex<<std::setfill('0');for(int n=0;n<4;++n)token<<std::setw(8)<<uint32_t(random());return token.str();}
std::string hexBytes(const std::string&value){static const char*hex="0123456789abcdef";std::string out;out.reserve(value.size()*2);for(unsigned char c:value){out+=hex[c>>4];out+=hex[c&15];}return out;}
// Each slot retains the exact packed RGB bytes the worker admitted. Reuse needs
// the same frame/premult key and byte-identical pixels; host identifiers are
// diagnostics only (some hosts change them between render contexts).
struct SourceSlot {std::string key,token;uint64_t age=0;std::shared_ptr<const std::vector<float>> pixels;};
struct PersistentSession {
 fcd::WorkerProcess child;
 std::string identity,sourceEpoch,sourceScope;
 size_t sourceSlots=0,sourceBytes=0;std::array<SourceSlot,16>sourceEntries{};uint64_t sourceAge=0;
 uint64_t sequence=0;
 double spawnSeconds=0,readySeconds=0,lastRequestSeconds=0;
 bool lastReused=false;
 bool closed=false;
 bool terminateOwned()noexcept{bool verified=child.terminate();if(!verified){workerCleanupFailed=true;std::fputs("Fabiocolor persistent worker exit unverified; pixels retained and new dispatch refused\n",stderr);}return verified;}
 ~PersistentSession(){if(child.started()){try{shutdown();}catch(...){terminateOwned();}}}
 void shutdown(){
  if(!child.started())return;
  auto abort=[](){return false;};auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(5);
  try{child.send("FCDQUIT1\n",deadline,abort);require(child.receive(deadline,abort)=="FCDBYE1\n","persistent shutdown acknowledgement invalid",kOfxStatFailed);child.finish(std::chrono::seconds(5));closed=true;}
  catch(...){if(!terminateOwned())throw Error(kOfxStatFailed,"persistent worker shutdown failed and owned exit unverified");throw;}
 }
 void prepare(OfxImageEffectHandle effect,const fs::path&dir,const RuntimeConfig&config){
  auto start=std::chrono::steady_clock::now();auto abort=[&](){return fx->abort(effect)!=0;};auto deadline=start+std::chrono::minutes(30);bool reused=child.started();
  try{
   if(!reused){
    require(!config.python.empty()&&fs::u8path(config.python).is_absolute()&&fs::is_regular_file(fs::u8path(config.python)),"persistent worker needs absolute installed Python",kOfxStatErrMissingHostFeature);
#ifdef _WIN32
    // SetDllDirectory in a host is inherited by its children. Restore the
    // child's default search order before importing the isolated GPU worker;
    // never change the host's process-wide loader state.
    const std::string bootstrap=
      "import ctypes,runpy,sys\n"
      "k=ctypes.WinDLL('kernel32',use_last_error=True)\n"
      "k.SetDllDirectoryW.argtypes=[ctypes.c_wchar_p]\n"
      "k.SetDllDirectoryW.restype=ctypes.c_int\n"
      "if not k.SetDllDirectoryW(None): raise ctypes.WinError(ctypes.get_last_error())\n"
      "sys.argv=['fabiocolor_deflicker.ofx_worker']+sys.argv[1:]\n"
      "runpy.run_module('fabiocolor_deflicker.ofx_worker',run_name='__main__')\n";
    std::vector<std::string> args{config.python,"-I","-c",bootstrap,"--serve"};
#else
    std::vector<std::string> args{config.python,"-I","-m","fabiocolor_deflicker.ofx_worker","--serve"};
#endif
    if(workerInputReuse(config))args.push_back("--input-reuse");
    auto before=std::chrono::steady_clock::now();child.start(args,dir/"worker-session.log",config.workerEnvironment);spawnSeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();
    before=std::chrono::steady_clock::now();auto ready=child.receive(std::min(deadline,before+std::chrono::minutes(5)),abort);
    if(ready!="FCDREADY1\n"){auto fields=wireFields(ready);require(fields.size()==4&&fields[0]=="FCDREADY2"&&hexToken(fields[1]),"persistent startup readiness invalid",kOfxStatFailed);sourceSlots=size_t(wireUnsigned(fields[2]));sourceBytes=size_t(wireUnsigned(fields[3]));require(sourceSlots>=1&&sourceSlots<=16&&sourceBytes>=1&&sourceBytes<=536870912,"worker cache exceeds admitted bounds",kOfxStatFailed);sourceEpoch=fields[1];}
    readySeconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-before).count();identity=configIdentity(config);
   }
  }catch(...){if(!terminateOwned())throw Error(kOfxStatFailed,"persistent readiness failed and owned exit unverified");throw;}
 }
 void process(OfxImageEffectHandle effect,const fs::path&dir,const RuntimeConfig&config,uint64_t nonce,bool sourceManifest=false){
  bool reused=sequence>0;prepare(effect,dir,config);auto abort=[&](){return fx->abort(effect)!=0;};auto deadline=std::chrono::steady_clock::now()+std::chrono::minutes(30);
  try{
   require(!sourceManifest||!sourceEpoch.empty(),"source transport lacks worker capability",kOfxStatFailed);
   auto command=std::string(sourceManifest?"FCDRUN2\t":"FCDRUN1\t")+std::to_string(nonce)+"\t"+hexPath(dir)+"\n";require(command.size()<=32768,"persistent control path exceeds wire bound");
   auto requestStart=std::chrono::steady_clock::now();child.send(command,deadline,abort);++sequence;
   const auto response=child.receive(deadline,abort);require(response==(sourceManifest?"FCDDONE2\t"+std::to_string(nonce)+"\t0\t"+sourceEpoch+"\n":"FCDDONE1\t"+std::to_string(nonce)+"\t0\n"),"persistent worker failed or reply nonce/status differs",kOfxStatFailed);
   double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-requestStart).count();lastRequestSeconds=seconds;lastReused=reused;
   std::ofstream transport(dir/"worker-transport.json");transport.precision(17);transport<<"{\"transport\":\"anonymous_stdio_persistent_v1\",\"session_pid\":"<<child.pid()<<",\"session_creation_ticks\":"<<child.creationTicks()<<",\"worker_request_sequence\":"<<sequence<<",\"reused\":"<<(reused?"true":"false")<<",\"spawn_seconds\":"<<(reused?0:spawnSeconds)<<",\"readiness_seconds\":"<<(reused?0:readySeconds)<<",\"request_seconds\":"<<seconds<<",\"nonce\":"<<nonce<<"}\n";transport.close();require(bool(transport),"persistent transport receipt failed",kOfxStatFailed);
  }catch(...){if(!terminateOwned())throw Error(kOfxStatFailed,"persistent request failed and owned exit unverified");throw;}
 }
};
// The full compiler/runtime configuration is compared before prepareWorker reuse.
// Its owned child epoch is the bounded wire binding; serializing that whole
// configuration again can exceed the source-manifest limit on real Windows.
std::string sourceScopeIdentity(const Instance&i,const Image&current,const std::array<int,2>&range,double fps,const PersistentSession*session){
 std::ostringstream scope;scope.precision(17);scope<<i.sourceIdentity<<':'<<i.sourceGeneration<<':'<<i.source<<':'<<range[0]<<':'<<range[1]<<':'<<fps<<':'<<current.width()<<':'<<current.height()<<':'<<current.channels<<':'<<current.sampleBytes<<':'<<int(current.depth)<<':'<<current.premult<<':'<<(session?session->sourceEpoch:"packed");for(auto value:current.b)scope<<':'<<value;
 auto key=hexBytes(scope.str());require(key.size()<=8192,"source cache scope too long",kOfxStatErrValue);return key;
}
std::unique_ptr<PersistentSession> sharedWorker;
// All fields below, including worker access, are guarded by renderMutex.
constexpr auto workerIdleGrace=std::chrono::seconds(5);
std::map<std::string,uint64_t> lifecycleCounts;
fs::path lifecycleAudit;
// Hosts do not always log OFX error messages: keep the last
// render failure next to that render's receipts.
void recordFailure(const char*action,const char*what)noexcept{
 try{if(lifecycleAudit.empty()||std::strcmp(action,kOfxImageEffectActionRender)!=0)return;std::ofstream f(lifecycleAudit/"adapter-failure.txt",std::ios::app);f<<what<<"\n";}catch(...){}
}
uint64_t lifecycleEventSequence=0;
bool moduleStopping=false;
void lifecycleEvent(const char*event)noexcept{
 try{
  ++lifecycleCounts[event];++lifecycleEventSequence;
  if(lifecycleAudit.empty())return;
  std::ofstream log(lifecycleAudit/"worker-lifecycle-events.jsonl",std::ios::app);
  log<<"{\"event\":\""<<event<<"\",\"event_sequence\":"<<lifecycleEventSequence<<",\"steady_seconds\":"<<std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()<<",\"session_pid\":"<<(sharedWorker?sharedWorker->child.pid():0)<<",\"session_creation_ticks\":"<<(sharedWorker?sharedWorker->child.creationTicks():0)<<",\"worker_request_sequence\":"<<(sharedWorker?sharedWorker->sequence:0)<<"}\n";
  if(!log)std::fputs("Fabiocolor lifecycle diagnostic write failed\n",stderr);
 }catch(...){std::fputs("Fabiocolor lifecycle diagnostic failed\n",stderr);}
}
std::string lifecycleFields(){
 std::ostringstream s;s<<",\"idle_grace_seconds\":5,\"lifecycle_event_sequence\":"<<lifecycleEventSequence<<",\"lifecycle_counts\":{";
 bool first=true;for(auto&item:lifecycleCounts){if(!first)s<<',';first=false;s<<'"'<<item.first<<"\":"<<item.second;}s<<'}';return s.str();
}
void closeWorker(const char*reason="immediate_close"){
 if(sharedWorker)lifecycleEvent(reason);
 auto worker=std::move(sharedWorker);if(worker)worker->shutdown();
}
class IdleReaper {
 std::condition_variable cv_;
 std::thread thread_;
 bool stopped_=false,pending_=false;
 uint64_t generation_=0;
 std::chrono::steady_clock::time_point deadline_;
 void loop()noexcept{
  try{
   std::unique_lock<std::mutex>lock(renderMutex);
   while(!stopped_){
    if(!pending_){cv_.wait(lock,[&](){return stopped_||pending_;});continue;}
    auto generation=generation_;auto deadline=deadline_;
    if(cv_.wait_until(lock,deadline,[&](){return stopped_||!pending_||generation_!=generation;}))continue;
    if(stopped_||!pending_||generation_!=generation)continue;
    pending_=false;++generation_;
    try{closeWorker("idle_expired");}catch(...){workerCleanupFailed=true;std::fputs("Fabiocolor idle shutdown failed; new dispatch refused\n",stderr);}
   }
  }catch(...){workerCleanupFailed=true;std::fputs("Fabiocolor idle reaper failed; new dispatch refused\n",stderr);}
 }
public:
 ~IdleReaper(){stop();}
 void enableLocked(){require(!thread_.joinable(),"idle reaper still active during Load",kOfxStatFailed);stopped_=false;moduleStopping=false;}
 void ensureLocked(){require(!stopped_&&!moduleStopping,"idle reaper disabled",kOfxStatFailed);if(!thread_.joinable())thread_=std::thread([this](){loop();});}
 void cancelLocked(){if(pending_)lifecycleEvent("idle_cancelled");pending_=false;++generation_;cv_.notify_all();}
 void deferLocked(const char*event){
  lifecycleEvent(event);
  if(!sharedWorker||!sharedWorker->child.started()||stopped_||moduleStopping)return;
  deadline_=std::chrono::steady_clock::now()+workerIdleGrace;pending_=true;++generation_;
  lifecycleEvent("deferred_close");
  cv_.notify_all();
 }
 void stop()noexcept{
  std::thread owned;
  {std::lock_guard<std::mutex>lock(renderMutex);moduleStopping=true;stopped_=true;pending_=false;++generation_;cv_.notify_all();owned=std::move(thread_);}
  if(owned.joinable())owned.join();
 }
};
IdleReaper idleReaper;
PersistentSession* prepareWorker(OfxImageEffectHandle effect,const fs::path&dir,const RuntimeConfig&config){
 if(!config.script.empty())return nullptr;
 require(!workerCleanupFailed,"prior owned worker exit unverified; dispatch refused",kOfxStatFailed);
 if(sharedWorker&&sharedWorker->identity!=configIdentity(config))closeWorker("config_restart");
 idleReaper.ensureLocked();if(!sharedWorker)sharedWorker=std::make_unique<PersistentSession>();
 try{sharedWorker->prepare(effect,dir,config);return sharedWorker.get();}catch(...){sharedWorker.reset();throw;}
}
void runWorker(OfxImageEffectHandle effect,const fs::path&dir,const RuntimeConfig&config,uint64_t nonce,bool sourceManifest=false){
 if(!config.script.empty()){closeWorker("script_override_close");runOneShotWorker(effect,dir,config);return;} // Explicit trusted legacy/mock override retains one-shot semantics.
 require(!workerCleanupFailed,"prior owned worker exit unverified; dispatch refused",kOfxStatFailed);
 if(sharedWorker&&sharedWorker->identity!=configIdentity(config))closeWorker("config_restart");
 idleReaper.ensureLocked();
 if(!sharedWorker)sharedWorker=std::make_unique<PersistentSession>();
 try{sharedWorker->process(effect,dir,config,nonce,sourceManifest);}catch(...){sharedWorker.reset();throw;}
}
struct RenderWorkerGuard {
 bool published=false;
 ~RenderWorkerGuard(){if(!published){idleReaper.cancelLocked();if(sharedWorker){lifecycleEvent("render_failure_close");sharedWorker->terminateOwned();sharedWorker.reset();}}}
};
// Observe the host action before admission, without normalizing field tokens or
// fetching image pixels. Missing properties remain errors in the strict guards.
void renderActionDiagnostic(OfxImageEffectHandle effect,OfxPropertySetHandle in){
 if(!in||(!messages&&!fcd::log::enabled(fcd::log::Debug)))return;
 std::ostringstream d;d.precision(17);d<<"Fabiocolor render action diagnostic: action="<<kOfxImageEffectActionRender;
 char*field=nullptr;auto fieldStatus=prop->propGetString(in,kOfxImageEffectPropFieldToRender,0,&field);
 d<<" "<<kOfxImageEffectPropFieldToRender<<"="<<(field?field:"<absent>")<<" status="<<fieldStatus;
 double time=std::numeric_limits<double>::quiet_NaN();auto timeStatus=prop->propGetDouble(in,kOfxPropTime,0,&time);
 d<<" action_time="<<time<<" status="<<timeStatus;
 std::array<int,4>window{};auto windowStatus=prop->propGetIntN(in,kOfxImageEffectPropRenderWindow,4,window.data());
 d<<" render_window=["<<window[0]<<","<<window[1]<<","<<window[2]<<","<<window[3]<<"] status="<<windowStatus;
 for(int index=0;index<2;++index){double scale=std::numeric_limits<double>::quiet_NaN();auto status=prop->propGetDouble(in,kOfxImageEffectPropRenderScale,index,&scale);d<<" render_scale["<<index<<"]="<<scale<<" status="<<status;}
 fcd::log::debug("render_action",d.str());if(messages)messages->message(effect,kOfxMessageLog,"fabiocolor-render-action","%s",d.str().c_str());
}
// FieldToRender Both means the whole frame. It is admitted only when both
// clips are explicitly progressive; image fields/layout stay strict. Returns 0
// (None), 1 (Both) or 2 (Both from the observed Dustbuster 15.0.154 bridge,
// whose inclusive render window quirk is admitted separately).
int admitActionField(OfxImageEffectHandle effect,OfxPropertySetHandle in){
 auto field=str(in,kOfxImageEffectPropFieldToRender);
 if(field==kOfxImageFieldNone)return 0;
 require(field==kOfxImageFieldBoth,"field renders unsupported: action field "+field);
 int time=frameTime(in);
 for(auto role:{"Source","Output"}){
  OfxImageClipHandle clip=nullptr;check(fx->clipGetHandle(effect,role,&clip,nullptr),"progressive field clip");require(clip,"progressive field clip missing");
  OfxPropertySetHandle properties=nullptr;check(fx->clipGetPropertySet(clip,&properties),"progressive field clip properties");require(properties,"progressive field clip properties missing");
  require(str(properties,kOfxImageClipPropFieldOrder)==kOfxImageFieldNone,"field renders unsupported: clip is not explicitly progressive");
 }
 bool dustbuster=false;
 if(host&&host->host){
  auto h=host->host;std::array<int,3> version{};
  dustbuster=str(h,kOfxPropName)=="Dustbuster"&&str(h,kOfxPropLabel)=="Dustbuster"&&str(h,kOfxPropVersionLabel)=="15.0"&&
             prop->propGetIntN(h,kOfxPropVersion,3,version.data())==kOfxStatOK&&version==std::array<int,3>{15,0,154};
 }
 if(dustbuster&&messages)messages->message(effect,kOfxMessageLog,"fabiocolor-progressive-both","Fabiocolor progressive action quirk admitted: host=Dustbuster version=15.0.154 action_field=OfxFieldBoth clip_fields=OfxFieldNone time=%d; actual image field and full-frame layout guards remain required",time);
 return dustbuster?2:1;
}
bool sourceChangeInvalidates(OfxPropertySetHandle in){
 if(!in)return true;
 auto optional=[&](const char*name){char*value=nullptr;return prop->propGetString(in,name,0,&value)==kOfxStatOK&&value?std::string(value):std::string();};
 auto type=optional(kOfxPropType),name=optional(kOfxPropName),reason=optional(kOfxPropChangeReason);
 if(reason!=kOfxChangeUserEdited&&reason!=kOfxChangePluginEdited&&reason!=kOfxChangeTime)return true;
 // Our controls affect filtering/cadence, never fetched RGB conversion. Actual
 // cadence and runtime/layout still independently bind the transport scope.
 if(type==kOfxTypeParameter)for(const char*parameter:{"motion_range","detail","legacy_detail","frame_rate_override","luma","chroma","motion"})if(name==parameter)return false;
 // A documented time notification is not a connection/content edit. The exact
 // requested frame and current image UID must still match at every cache hit.
 if(reason==kOfxChangeTime&&type==kOfxTypeClip&&(name=="Source"||name=="Output"))return false;
 return true;
}
#ifdef FCD_WITH_ENGINE
// In-process engine: Metal on macOS, CUDA on NVIDIA GPUs and OpenCL on other
// GPUs (Windows and Linux). Shared under renderMutex; destroyed on unload.
// Engines are kept per frame geometry (at most two, least recently used
// dropped): some hosts interleave full-size viewer renders with tiny
// node-thumbnail renders, and one engine would clear its caches on every switch.
// Each effect instance owns its engines: chained instances see different images
// at the same frame numbers and would otherwise evict each other's frames and
// motion fields on every render.
struct EngineBackend;
struct GeometryEngine {uint64_t owner=0;int w=0,h=0;FcdEngine*engine=nullptr;uint64_t used=0;const EngineBackend*backend=nullptr;};
std::vector<GeometryEngine> metalEngines;uint64_t metalEngineUse=0;
constexpr size_t kMetalEngineGeometries=2,kMetalEngines=4;  // per instance, in total
struct EngineFrame {uint64_t owner=0;uint64_t key=0;std::shared_ptr<const std::vector<float>> pixels;int frame=0;int premult=0;uint64_t age=0;};
std::vector<EngineFrame> engineFrames;uint64_t engineKeyCounter=0,engineAge=0;
constexpr size_t kEngineFrameSlots=16;constexpr uint64_t kEngineFrameBytes=uint64_t(768)<<20;
bool inProcessEngineEnabled(const RuntimeConfig&config){
#ifdef FCD_WITH_CUDA_ENGINE
 return config.device=="cuda"&&config.script.empty()&&env("FABIOCOLOR_DEFLICKER_ENGINE")!="worker";
#else
 return config.device=="mps"&&config.script.empty()&&env("FABIOCOLOR_DEFLICKER_ENGINE")!="worker";
#endif
}
std::string jsonEscape(const std::string&s){std::ostringstream o;for(unsigned char c:s){if(c=='"'||c=='\\')o<<'\\'<<c;else if(c<32)o<<"\\u"<<std::hex<<std::setw(4)<<std::setfill('0')<<int(c)<<std::dec;else o<<c;}return o.str();}
// The engines behind the plugin. Host GPU images go to the engine of their API
// (Metal; CUDA; OpenCL). On Windows CPU images go to CUDA where it is usable
// (an NVIDIA driver supporting the build and a supported GPU), otherwise to
// OpenCL (AMD, Intel, older NVIDIA); that choice is made when the first
// CPU-image engine is created and kept. FABIOCOLOR_DEFLICKER_ENGINE=cuda|opencl
// pins it.
struct EngineBackend{
 const char*name;const char*id;
 FcdEngine*(*create)(char*,size_t);void(*destroy)(FcdEngine*);const char*(*identity)(FcdEngine*);void(*trim)(FcdEngine*);
 int(*render)(FcdEngine*,const FcdRenderRequest*,const float*const*,const uint64_t*,float*,char*,size_t);
 // Host GPU images: the host's queue or stream, inputs, frame indices, output.
 int(*renderHost)(FcdEngine*,void*,const FcdRenderRequest*,const FcdHostImage*,const int32_t*,const FcdHostImage*,int32_t,uint32_t*,char*,size_t);
};
const EngineBackend*cpuBackend=nullptr;  // the CPU-image engine, chosen at its first creation
std::string engineSelection;             // that choice and why, for status records
#ifdef FCD_WITH_METAL_ENGINE
const EngineBackend kMetalBackend{"Metal","metal",fcd_engine_create,fcd_engine_destroy,fcd_engine_identity,nullptr,fcd_engine_render,fcd_engine_render_host_metal};  // no idle trim on Metal
FcdEngine* createEngine(const EngineBackend*&backend){
 backend=cpuBackend=&kMetalBackend;engineSelection="metal";
 char error[512]={0};FcdEngine*engine=fcd_engine_create(error,sizeof(error));require(engine!=nullptr,std::string("Metal engine unavailable: ")+error,kOfxStatFailed);return engine;
}
#else
#ifdef _WIN32
const EngineBackend kCudaBackend{"CUDA","cuda",fcd_engine_create,fcd_engine_destroy,fcd_engine_identity,fcd_engine_trim,fcd_engine_render,fcd_engine_render_host_cuda};
#else
// Linux: the CUDA engine is a library beside the plugin (it links libcuda),
// opened only after the driver check, so the plugin loads without NVIDIA.
struct CudaEngineLibrary {
 decltype(&fcd_engine_create) create=nullptr;decltype(&fcd_engine_destroy) destroy=nullptr;decltype(&fcd_engine_identity) identity=nullptr;
 decltype(&fcd_engine_trim) trim=nullptr;decltype(&fcd_engine_render) render=nullptr;decltype(&fcd_engine_render_host_cuda) renderHost=nullptr;
} cudaLibrary;
const EngineBackend kCudaBackend{"CUDA","cuda",
 [](char*e,size_t c){return cudaLibrary.create(e,c);},[](FcdEngine*g){cudaLibrary.destroy(g);},[](FcdEngine*g){return cudaLibrary.identity(g);},
 [](FcdEngine*g){cudaLibrary.trim(g);},
 [](FcdEngine*g,const FcdRenderRequest*r,const float*const*f,const uint64_t*k,float*o,char*e,size_t c){return cudaLibrary.render(g,r,f,k,o,e,c);},
 [](FcdEngine*g,void*q,const FcdRenderRequest*r,const FcdHostImage*in,const int32_t*fi,const FcdHostImage*out,int32_t premult,uint32_t*fresh,char*e,size_t c){
  return cudaLibrary.renderHost(g,q,r,in,fi,out,premult,fresh,e,c);}};
#endif
#ifdef FCD_WITH_OPENCL_ENGINE
// Opaque handles: the plugin never dereferences either engine's type.
FcdClEngine* cl(FcdEngine*engine){return reinterpret_cast<FcdClEngine*>(engine);}
FcdClRenderRequest clRequest(const FcdRenderRequest&r){return {r.width,r.height,r.count,r.center,r.motion_range,r.legacy_detail,r.detail,r.luma,r.chroma,r.motion};}
FcdClHostImage clImage(const FcdHostImage&i){return {i.buffer,i.row_bytes,i.channels,i.premultiplied};}
const EngineBackend kOpenClBackend{"OpenCL","opencl",
 [](char*e,size_t c){return reinterpret_cast<FcdEngine*>(fcd_cl_engine_create(e,c));},
 [](FcdEngine*g){fcd_cl_engine_destroy(cl(g));},
 [](FcdEngine*g){return fcd_cl_engine_identity(cl(g));},
 [](FcdEngine*g){fcd_cl_engine_trim(cl(g));},
 [](FcdEngine*g,const FcdRenderRequest*r,const float*const*f,const uint64_t*k,float*o,char*e,size_t c){
  const FcdClRenderRequest request=clRequest(*r);return fcd_cl_engine_render(cl(g),&request,f,k,o,e,c);},
 [](FcdEngine*g,void*q,const FcdRenderRequest*r,const FcdHostImage*in,const int32_t*fi,const FcdHostImage*out,int32_t premult,uint32_t*fresh,char*e,size_t c){
  const FcdClRenderRequest request=clRequest(*r);std::vector<FcdClHostImage> inputs;for(int32_t j=0;j<r->count;++j)inputs.push_back(clImage(in[j]));
  const FcdClHostImage output=clImage(*out);return fcd_cl_engine_render_host_opencl(cl(g),q,&request,inputs.data(),fi,&output,premult,fresh,e,c);}};
#endif
#ifdef _WIN32
#define FCD_CUDA_API __stdcall
#else
#define FCD_CUDA_API
#endif
#ifdef _WIN32
// Binds every nvcuda.dll import of the CUDA engine at once, so a driver that
// lacks one cannot fault later inside a delay-loaded call. SEH: no C++ objects.
bool bindCudaDriverImports(){
 __try{return SUCCEEDED(__HrLoadAllImportsForDll("nvcuda.dll"));}
 __except(GetExceptionCode()==VcppException(ERROR_SEVERITY_ERROR,ERROR_MOD_NOT_FOUND)||GetExceptionCode()==VcppException(ERROR_SEVERITY_ERROR,ERROR_PROC_NOT_FOUND)?EXCEPTION_EXECUTE_HANDLER:EXCEPTION_CONTINUE_SEARCH){return false;}
}
// Whether the CUDA engine may be tried: an NVIDIA driver supporting the CUDA
// major version the plugin was built with, and a CUDA device. Checked once.
#endif
bool cudaChecked=false,cudaOk=false;std::string cudaWhy,cudaDevices;
bool cudaProbe(){
 cudaChecked=true;
#ifdef _WIN32
 HMODULE driver=LoadLibraryExW(L"nvcuda.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
 if(!driver){cudaWhy="no NVIDIA CUDA driver";return false;}
 auto symbol=[&](const char*name){return reinterpret_cast<void*>(GetProcAddress(driver,name));};
 using Query=int(__stdcall*)(int*);using Init=int(__stdcall*)(unsigned);
#else
 void*driver=dlopen("libcuda.so.1",RTLD_NOW|RTLD_LOCAL);
 if(!driver){cudaWhy="no NVIDIA CUDA driver";return false;}
 auto symbol=[&](const char*name){return dlsym(driver,name);};
 using Query=int(*)(int*);using Init=int(*)(unsigned);
#endif
 auto init=reinterpret_cast<Init>(symbol("cuInit"));
 auto version=reinterpret_cast<Query>(symbol("cuDriverGetVersion"));
 auto count=reinterpret_cast<Query>(symbol("cuDeviceGetCount"));
 int v=0,n=0;
 if(!init||!version||!count||version(&v)!=0){cudaWhy="unreadable NVIDIA CUDA driver";return false;}
 if(v<FCD_CUDA_DRIVER_MIN){cudaWhy="the NVIDIA driver supports CUDA "+std::to_string(v/1000)+"."+std::to_string(v%1000/10)+"; the CUDA engine needs "+std::to_string(FCD_CUDA_DRIVER_MIN/1000)+".0";return false;}
 if(init(0)!=0||count(&n)!=0||n<1){cudaWhy="no CUDA device";return false;}
 {using DeviceGet=int(FCD_CUDA_API*)(int*,int);using DeviceName=int(FCD_CUDA_API*)(char*,int,int);
  auto get=reinterpret_cast<DeviceGet>(symbol("cuDeviceGet"));auto name=reinterpret_cast<DeviceName>(symbol("cuDeviceGetName"));
  std::ostringstream d;d<<"driver_cuda="<<v/1000<<"."<<v%1000/10<<" devices=[";
  for(int k=0;k<n;++k){int device=0;char text[256]={0};if(k)d<<"; ";if(get&&name&&get(&device,k)==0&&name(text,sizeof text,device)==0)d<<text;else d<<"?";}
  d<<"]";cudaDevices=d.str();}
 #ifdef _WIN32
 if(!bindCudaDriverImports()){cudaWhy="the NVIDIA driver lacks functions the CUDA engine uses";return false;}
#else
 Dl_info self{};
 if(!dladdr(reinterpret_cast<void*>(&cudaUsable),&self)||!self.dli_fname){cudaWhy="cannot locate the plugin";return false;}
 const auto path=fs::path(self.dli_fname).parent_path()/"libfcd_cuda_engine.so";
 void*engine=dlopen(path.c_str(),RTLD_NOW|RTLD_LOCAL);
 if(!engine){const char*why=dlerror();cudaWhy=std::string("CUDA engine library unavailable: ")+(why?why:path.string());return false;}
 auto bind=[&](auto&slot,const char*name){slot=reinterpret_cast<std::remove_reference_t<decltype(slot)>>(dlsym(engine,name));return slot!=nullptr;};
 if(!(bind(cudaLibrary.create,"fcd_engine_create")&&bind(cudaLibrary.destroy,"fcd_engine_destroy")&&bind(cudaLibrary.identity,"fcd_engine_identity")&&
      bind(cudaLibrary.trim,"fcd_engine_trim")&&bind(cudaLibrary.render,"fcd_engine_render")&&bind(cudaLibrary.renderHost,"fcd_engine_render_host_cuda"))){
  cudaWhy="CUDA engine library lacks an entry point";return false;}
#endif
 return cudaOk=true;  // the driver (and engine library) stay loaded for the module's lifetime
}
bool cudaUsable(){
 if(cudaChecked)return cudaOk;
 const bool ok=cudaProbe();
 if(ok)fcd::log::info("cuda_check","usable "+cudaDevices);else fcd::log::info("cuda_check","not usable: "+cudaWhy+(cudaDevices.empty()?"":" "+cudaDevices));
 return ok;
}
// backend: the engine wanted (host GPU images), or null for CPU images; set to
// the engine created.
FcdEngine* createEngine(const EngineBackend*&backend){
 char error[512]={0};
 if(!backend)backend=cpuBackend;
 if(backend){
  require(backend!=&kCudaBackend||cudaUsable(),"CUDA engine unavailable: "+cudaWhy,kOfxStatFailed);
  FcdEngine*engine=backend->create(error,sizeof(error));require(engine!=nullptr,std::string(backend->name)+" engine unavailable: "+error,kOfxStatFailed);return engine;
 }
 const std::string pinned=env("FABIOCOLOR_DEFLICKER_ENGINE");std::string why="pinned to OpenCL by FABIOCOLOR_DEFLICKER_ENGINE";
 if(pinned!="opencl"){
  if(!cudaUsable())why=cudaWhy;
  else if(FcdEngine*engine=kCudaBackend.create(error,sizeof(error))){backend=cpuBackend=&kCudaBackend;engineSelection="cuda";return engine;}
  else why=std::string("CUDA engine unavailable: ")+error;
 }
 require(pinned!="cuda","CUDA engine pinned but "+why,kOfxStatFailed);
#ifdef FCD_WITH_OPENCL_ENGINE
 error[0]=0;
 if(FcdEngine*engine=kOpenClBackend.create(error,sizeof(error))){backend=cpuBackend=&kOpenClBackend;engineSelection="opencl ("+why+")";return engine;}
 throw Error(kOfxStatFailed,"no GPU engine: "+why+"; OpenCL engine unavailable: "+error);
#else
 throw Error(kOfxStatFailed,why);
#endif
}
#endif
// backend: as createEngine.
FcdEngine* sharedMetalEngine(uint64_t owner,int w,int h,const EngineBackend*&backend){
 const bool hostImages=backend!=nullptr;const EngineBackend*want=backend?backend:cpuBackend;
 for(auto&g:metalEngines)if(g.owner==owner&&g.w==w&&g.h==h&&want&&g.backend==want){g.used=++metalEngineUse;backend=g.backend;return g.engine;}
 auto evictOldest=[&](bool sameOwner){
  auto oldest=metalEngines.end();
  for(auto it=metalEngines.begin();it!=metalEngines.end();++it)if((!sameOwner||it->owner==owner)&&(oldest==metalEngines.end()||it->used<oldest->used))oldest=it;
  if(oldest!=metalEngines.end()){oldest->backend->destroy(oldest->engine);metalEngines.erase(oldest);}
 };
 if(size_t(std::count_if(metalEngines.begin(),metalEngines.end(),[&](const auto&g){return g.owner==owner;}))>=kMetalEngineGeometries)evictOldest(true);
 if(metalEngines.size()>=kMetalEngines)evictOldest(false);
 FcdEngine*engine=createEngine(backend);
#ifdef FCD_WITH_CUDA_ENGINE
 if(backend==&kCudaBackend)cudaUsable();  // logs the driver and GPUs once (host CUDA renders skip the probe otherwise)
#endif
 fcd::log::info("engine_create","backend="+std::string(backend->id)+" images="+(hostImages?"host_gpu":"cpu")+" selection=\""+(hostImages?std::string("host GPU buffers"):engineSelection)+"\" identity=\""+backend->identity(engine)+"\" size="+std::to_string(w)+"x"+std::to_string(h)+" instance="+std::to_string(owner));
 metalEngines.push_back({owner,w,h,engine,++metalEngineUse,backend});return engine;
}
void destroyInstanceEngines(uint64_t owner){
 for(auto it=metalEngines.begin();it!=metalEngines.end();)if(it->owner==owner){it->backend->destroy(it->engine);it=metalEngines.erase(it);}else ++it;
 engineFrames.erase(std::remove_if(engineFrames.begin(),engineFrames.end(),[&](const auto&r){return r.owner==owner;}),engineFrames.end());
}
void destroyMetalEngine(){for(auto&g:metalEngines)g.backend->destroy(g.engine);metalEngines.clear();engineFrames.clear();}
#ifdef FCD_WITH_CUDA_ENGINE
// A host can share its CUDA context and GPU budget with the engine; engine
// scratch held between renders can stall its own frame fetches. Once no
// frame has rendered for kEngineIdle, scratch and texture pools are freed
// (frames, flows and result caches stay for reuse). Hosts may bracket almost
// every frame with Begin/EndSequenceRender, so sequence end is not a trigger.
class EngineIdleTrimmer {
 std::condition_variable cv_;std::thread thread_;bool stopped_=false,armed_=false;
 std::chrono::steady_clock::time_point last_;
 static constexpr std::chrono::milliseconds kEngineIdle{2000};
 void loop()noexcept{
  std::unique_lock<std::mutex>lock(renderMutex);
  while(!stopped_){
   if(!armed_){cv_.wait(lock);continue;}
   const auto due=last_+kEngineIdle;
   cv_.wait_until(lock,due);
   if(stopped_||!armed_||std::chrono::steady_clock::now()<last_+kEngineIdle)continue;
   armed_=false;for(auto&g:metalEngines)if(g.backend->trim)g.backend->trim(g.engine);
  }
 }
public:
 ~EngineIdleTrimmer(){stop();}
 void touchLocked(){if(stopped_)return;last_=std::chrono::steady_clock::now();armed_=true;if(!thread_.joinable())thread_=std::thread([this](){loop();});cv_.notify_all();}
 void enableLocked(){stopped_=false;}
 void stop()noexcept{std::thread owned;{std::lock_guard<std::mutex>lock(renderMutex);stopped_=true;armed_=false;cv_.notify_all();owned=std::move(thread_);}if(owned.joinable())owned.join();}
} engineIdleTrimmer;
#endif
#endif
// Runs body(y0,y1) over bands of h rows on up to 16 threads.
template<class Body> void parallelRows(int h,Body&&body){const int chunks=int(std::max(1u,std::min(16u,std::thread::hardware_concurrency())));std::vector<std::future<void>> pending;for(int k=0;k<chunks;++k){const int y0=h*k/chunks,y1=h*(k+1)/chunks;pending.push_back(std::async(std::launch::async,[&,y0,y1]{body(y0,y1);}));}for(auto&task:pending)task.get();}
// Writes the receipt where a receipt folder exists; logs every published render.
void publishRender(const std::optional<Workspace>&work,const std::string&receipt,const std::string&summary){
 if(work){std::ofstream f(work->path/"adapter-status.json");f<<receipt;}
 fcd::log::info("render_done",summary);fcd::log::debug("render_receipt",receipt);
}
OfxStatus render(OfxImageEffectHandle e,OfxPropertySetHandle in){
 using RenderClock=std::chrono::steady_clock;const auto renderEntered=RenderClock::now();
 std::unique_lock<std::mutex> lock(renderMutex,std::defer_lock);while(!lock.try_lock()){if(fx->abort(e)){fcd::log::info("render_aborted","while waiting for another render");return kOfxStatFailed;}std::this_thread::sleep_for(std::chrono::milliseconds(20));}
 const auto renderLocked=RenderClock::now();
 require(!moduleStopping,"render after plugin unload",kOfxStatFailed);idleReaper.cancelLocked();lifecycleEvent("render_begin");RenderWorkerGuard workerGuard;
 renderActionDiagnostic(e,in);auto hostDepths=hostDepthDiagnostic(e);auto hostGpu=hostGpuCapabilities();
 scaleOne(in);const int actionField=admitActionField(e,in);int t=frameTime(in);auto&i=instance(e);fcd::log::info("render_begin","instance="+std::to_string(i.sourceIdentity)+" frame="+std::to_string(t));require(!workerCleanupFailed,"prior worker cleanup unverified; pixels retained",kOfxStatFailed);auto range=sourceRange(i,e,kOfxImageEffectActionRender,t);if(filmworkzHost()){std::lock_guard<std::mutex>identityLock(i.identityMutex);i.identityTimes.clear();}require(t>=range[0]&&t<=range[1],"render time outside source range");
 auto cadence=sourceCadence(i,e,t);double fps=cadence.value;
 int lo=std::max(range[0],t-5),hi=std::min(range[1],t+5),n=hi-lo+1;
 int mr=0,detailChoice=0,legacy=0;double detail=1.,ly=100,lc=100,lm=100;check(params->paramGetValueAtTime(i.range,t,&mr),"motion range");if(i.continuousDetail){check(params->paramGetValueAtTime(i.detail,t,&detail),"detail");}else{check(params->paramGetValueAtTime(i.detail,t,&detailChoice),"detail");require(detailChoice>=0&&detailChoice<3,"unsupported legacy detail choice");detail=std::array<double,3>{.5,.75,1.}[detailChoice];}check(params->paramGetValueAtTime(i.legacy,t,&legacy),"legacy detail");check(params->paramGetValueAtTime(i.luma,t,&ly),"luma threshold");check(params->paramGetValueAtTime(i.chroma,t,&lc),"chroma threshold");check(params->paramGetValueAtTime(i.motion,t,&lm),"motion threshold");require((legacy==0||legacy==1)&&mr>=0&&mr<3&&std::isfinite(detail)&&detail>=0.&&detail<=1.&&std::isfinite(ly)&&std::isfinite(lc)&&std::isfinite(lm)&&std::min({ly,lc,lm})>=0&&std::max({ly,lc,lm})<=100,"unsupported parameter values");
 auto config=runtimeConfig();
 // Per-render receipt folders only where an audit directory is configured or
 // the worker needs one; otherwise the plugin log records each render.
#ifdef FCD_WITH_ENGINE
 const bool receiptFolder=!inProcessEngineEnabled(config)||!config.audit.empty();
#else
 const bool receiptFolder=true;
#endif
 std::optional<Workspace> work;if(receiptFolder)work.emplace(config.audit);lifecycleAudit=work?work->path:fs::path();
 if(work){std::ofstream diagnostic(work->path/"host-depths.json");diagnostic<<hostDepths<<"\n";require(bool(diagnostic),"host depth diagnostic write failed",kOfxStatFailed);}const auto initialFetchStarted=RenderClock::now();
 // Host image fetches can render upstream nodes, including another instance of
 // this effect, which needs renderMutex: never hold it while fetching.
 auto fetchRegion=[&](OfxImageClipHandle clip,int frame,const char*role,const OfxRectD*region){lock.unlock();struct Relock{std::unique_lock<std::mutex>&l;~Relock(){l.lock();}} relock{lock};return std::make_unique<Image>(clip,frame,e,role,region);};
 // Source images must be whole frames. A host
 // that delivers only part of the frame (DustBuster+ with a region of interest
 // drawn) is asked once more for the whole source RoD; if it still sends a part,
 // that part is processed as the picture (below). Nuke's bounding boxes are
 // handled separately.
 const bool hostGpuImages=[&]{for(auto name:{"OfxImageEffectPropMetalEnabled","OfxImageEffectPropCudaEnabled","OfxImageEffectPropOpenCLEnabled"}){int v=0;if(prop->propGetInt(in,name,0,&v)==kOfxStatOK&&v)return true;}return false;}();
 auto fetch=[&](OfxImageClipHandle clip,int frame,const char*role){
  auto image=fetchRegion(clip,frame,role,nullptr);
  if(!nukeHost()&&image->partial()&&clip==i.source){OfxRectD whole;if(fx->clipGetRegionOfDefinition(clip,frame,&whole)==kOfxStatOK){auto again=fetchRegion(clip,frame,role,&whole);if(!again->partial()||(again->b!=image->b&&again->width()*int64_t(again->height())>image->width()*int64_t(image->height())))image=std::move(again);}}
  return image;
 };
 auto currentImage=fetch(i.source,t,"current_source");auto outImage=fetch(i.output,t,"output");if(nukeHost()&&currentImage->b!=outImage->b)currentImage=std::make_unique<Image>(*currentImage,outImage->b);Image&current=*currentImage;
 // Where the output image does not cover the processed source area exactly
 // (a partial source, or a partial output), render into a staging image laid
 // out like the source and copy the overlapping pixels into the output.
 const bool sourcePartial=!nukeHost()&&current.partial();
 std::unique_ptr<Image> stagedOutput;if(current.b!=outImage->b){require(!hostGpuImages,"partial host GPU images unsupported");stagedOutput=std::make_unique<Image>(*outImage,current.b);}
 Image&out=stagedOutput?*stagedOutput:*outImage;
 // Output pixels outside the processed area are zero (transparent black).
 auto commitOutput=[&]{if(!stagedOutput)return;Image&dst=*outImage;const int pixelBytes=dst.channels*dst.sampleBytes;const int x0=std::max(dst.b[0],out.b[0]),x1=std::min(dst.b[2],out.b[2]),y0=std::max(dst.b[1],out.b[1]),y1=std::min(dst.b[3],out.b[3]);
  for(int y=dst.b[1];y<dst.b[3];++y)std::memset(dst.data+int64_t(y-dst.b[1])*dst.stride,0,size_t(dst.width())*pixelBytes);
  for(int y=y0;y<y1;++y)if(x1>x0)std::memcpy(dst.data+int64_t(y-dst.b[1])*dst.stride+int64_t(x0-dst.b[0])*pixelBytes,out.data+int64_t(y-out.b[1])*out.stride+int64_t(x0-out.b[0])*pixelBytes,size_t(x1-x0)*pixelBytes);};
 const std::string regionNote=sourcePartial||stagedOutput?" source_bounds=["+std::to_string(current.b[0])+","+std::to_string(current.b[1])+","+std::to_string(current.b[2])+","+std::to_string(current.b[3])+"] source_rod=["+std::to_string(current.rod[0])+","+std::to_string(current.rod[1])+","+std::to_string(current.rod[2])+","+std::to_string(current.rod[3])+"] output_bounds=["+std::to_string(outImage->b[0])+","+std::to_string(outImage->b[1])+","+std::to_string(outImage->b[2])+","+std::to_string(outImage->b[3])+"]":std::string();const auto initialFetchFinished=RenderClock::now();require(out.b==current.b&&out.channels==current.channels&&out.depth==current.depth,"output layout differs from source");std::array<int,4>window;check(prop->propGetIntN(in,kOfxImageEffectPropRenderWindow,4,window.data()),"render window");const auto&ob=outImage->b;
 // DustBuster+ with a region of interest asks for the whole frame but supplies
 // output (and source) images of the region only: render the whole buffer.
 const auto&orod=outImage->rod;const bool regionOutput=outImage->partial()&&!nukeHost()&&(window==orod||(actionField==2&&window==std::array<int,4>{orod[0],orod[1],orod[2]-1,orod[3]-1}));
 if(window!=ob&&!regionOutput){
 require(actionField==2&&window==std::array<int,4>{ob[0],ob[1],ob[2]-1,ob[3]-1},"tiled/partial render unsupported");
 if(messages)messages->message(e,kOfxMessageLog,"fabiocolor-inclusive-window","Fabiocolor full-frame inclusive window quirk admitted: host=Dustbuster version=15.0.154 action_window=[%d,%d,%d,%d] full_image_bounds=[%d,%d,%d,%d]; image buffers and RoD unchanged",window[0],window[1],window[2],window[3],ob[0],ob[1],ob[2],ob[3]);
 }int w=current.width(),h=current.height();require(int64_t(w)*h*n*12<=int64_t(1)<<31,"context exceeds 2 GiB transfer limit",kOfxStatErrMemory);
 auto renderSummary=[&](const std::string&route,double engineSeconds){
  std::ostringstream o;o.precision(6);
  o<<"instance="<<i.sourceIdentity<<" frame="<<t<<" window=["<<lo<<","<<hi<<"] size="<<w<<"x"<<h<<" depth="<<(out.depth==PixelDepth::Float?"Float":out.depth==PixelDepth::Half?"Half":"Short")<<" channels="<<out.channels
   <<" route="<<route<<" motion_range="<<mr<<" detail="<<detail<<" legacy="<<legacy<<" luma="<<ly<<" chroma="<<lc<<" motion="<<lm<<" fps="<<fps
   <<" seconds="<<std::chrono::duration<double>(RenderClock::now()-renderEntered).count()<<" engine_seconds="<<engineSeconds<<regionNote;
  return o.str();
 };
#ifdef FCD_WITH_ENGINE
 // Host GPU images go to the engine of their API.
 auto hostEnabled=[&](const char*name){int v=0;return prop->propGetInt(in,name,0,&v)==kOfxStatOK&&v!=0;};
#ifdef FCD_WITH_METAL_ENGINE
 const EngineBackend*hostBackend=hostEnabled("OfxImageEffectPropMetalEnabled")?&kMetalBackend:nullptr;
#else
 const EngineBackend*hostBackend=hostEnabled("OfxImageEffectPropCudaEnabled")?&kCudaBackend:nullptr;
#ifdef FCD_WITH_OPENCL_ENGINE
 if(!hostBackend&&hostEnabled("OfxImageEffectPropOpenCLEnabled"))hostBackend=&kOpenClBackend;
#endif
#endif
 if(hostBackend){
  // Host GPU images: never dereference pixel memory on the CPU.
  const std::string api=hostBackend->name;
  require(inProcessEngineEnabled(config),"host "+api+" render requires the in-process engine",kOfxStatFailed);
  require(current.depth==PixelDepth::Float&&out.depth==PixelDepth::Float,"host "+api+" render requires Float images",kOfxStatFailed);
  void*queue=nullptr;
#ifdef FCD_WITH_METAL_ENGINE
  check(prop->propGetPointer(in,"OfxImageEffectPropMetalCommandQueue",0,&queue),"host Metal command queue");require(queue,"null host Metal command queue",kOfxStatFailed);
#else
  // The CUDA stream is optional (hosts without stream support render synchronously).
  if(hostBackend==&kCudaBackend&&prop->propGetPointer(in,"OfxImageEffectPropCudaStream",0,&queue)!=kOfxStatOK)queue=nullptr;
#ifdef FCD_WITH_OPENCL_ENGINE
  if(hostBackend==&kOpenClBackend){check(prop->propGetPointer(in,"OfxImageEffectPropOpenCLCommandQueue",0,&queue),"host OpenCL command queue");require(queue,"null host OpenCL command queue",kOfxStatFailed);}
#endif
#endif
  const auto inputPackStarted=RenderClock::now();double temporalFetchSeconds=0.;
  std::vector<std::unique_ptr<Image>> heldImages;std::vector<FcdHostImage> inputs;std::vector<int32_t> frameIndices;std::ostringstream inputIdentifiers;inputIdentifiers<<'[';
  for(int f=lo;f<=hi;++f){
   if(fx->abort(e)){fcd::log::info("render_aborted","frame="+std::to_string(t));return kOfxStatFailed;}std::unique_ptr<Image> other;if(f!=t){const auto fetchStarted=RenderClock::now();other=fetch(i.source,f,"temporal_source");temporalFetchSeconds+=std::chrono::duration<double>(RenderClock::now()-fetchStarted).count();}Image&im=f==t?current:*other;
   require(im.b==current.b&&im.channels==current.channels&&im.depth==current.depth,"temporal images changed bounds, components or depth");std::string identifier;if(f!=lo)inputIdentifiers<<',';inputIdentifiers<<inputImageIdentity(im,f,&identifier);
   // RGB is filtered as delivered (premultiplied or not) and alpha is copied;
   // edge alpha from upstream transforms is normal.
   inputs.push_back(FcdHostImage{im.data,int64_t(im.stride),int32_t(im.channels),0});frameIndices.push_back(f);if(other)heldImages.push_back(std::move(other));
  }
  inputIdentifiers<<']';
  const auto inputPackFinished=RenderClock::now();
  const EngineBackend*backend=hostBackend;FcdEngine*engine=sharedMetalEngine(i.sourceIdentity,w,h,backend);  // after the unlocked fetches
  FcdRenderRequest request{w,h,int32_t(inputs.size()),int32_t(t-lo),mr,legacy?1:0,detail,ly,lc,lm};
  FcdHostImage output{out.data,int64_t(out.stride),int32_t(out.channels),0};
  uint32_t freshFrames=0;char engineError[1024]={0};
  const auto engineStarted=RenderClock::now();
  const int engineStatus=backend->renderHost(engine,queue,&request,inputs.data(),frameIndices.data(),&output,0,&freshFrames,engineError,sizeof(engineError));
  const auto engineFinished=RenderClock::now();
  require(engineStatus==0,api+" engine render failed: "+engineError,kOfxStatFailed);
  require(!fx->abort(e),"render aborted",kOfxStatFailed);
  auto elapsed=[](auto begin,auto end){return std::chrono::duration<double>(end-begin).count();};
  std::ostringstream status;status.precision(17);
  status<<"{\"state\":\"published\",\"execution\":\"in_process_"<<backend->id<<"_engine_host_gpu\",\"engine_identity\":\""<<backend->identity(engine)<<"\",\"time\":"<<t<<",\"first\":"<<lo<<",\"last\":"<<hi<<",\"detail\":"<<detail<<",\"detail_model\":\""<<(legacy?"legacy":"modern")<<"\",\"motion_range\":"<<mr<<",\"luma_threshold\":"<<ly<<",\"chroma_threshold\":"<<lc<<",\"motion_threshold\":"<<lm<<",\"fps\":"<<fps
        <<",\"input_image_identifiers\":"<<inputIdentifiers.str()<<",\"host_gpu_capabilities\":"<<hostGpu<<",\"host_supported_pixel_depths\":"<<hostDepths<<",\"host_ranges\":"<<hostRangesJson(i,e)
        <<",\"adapter_timings\":{\"schema\":2,\"lock_wait_seconds\":"<<elapsed(renderEntered,renderLocked)<<",\"setup_seconds\":"<<elapsed(renderLocked,initialFetchStarted)<<",\"current_output_fetch_seconds\":"<<elapsed(initialFetchStarted,initialFetchFinished)<<",\"temporal_fetch_seconds\":"<<temporalFetchSeconds<<",\"input_prepare_excluding_fetch_seconds\":"<<std::max(0.,elapsed(inputPackStarted,inputPackFinished)-temporalFetchSeconds)<<",\"engine_seconds\":"<<elapsed(engineStarted,engineFinished)<<",\"elapsed_seconds\":"<<elapsed(renderEntered,engineFinished)<<",\"input_frames\":"<<inputs.size()<<",\"fresh_input_frames\":"<<freshFrames<<",\"reused_input_frames\":"<<inputs.size()-freshFrames<<"}"
        <<",\"host_precision\":{\"depth\":\"Float\",\"transport\":\"host_"<<backend->id<<"_buffers\"},\"alpha_preserved\":true}\n";
  publishRender(work,status.str(),renderSummary(std::string("host_")+backend->id,elapsed(engineStarted,engineFinished)));
  workerGuard.published=true;
#ifdef FCD_WITH_CUDA_ENGINE
  engineIdleTrimmer.touchLocked();
#endif
  return kOfxStatOK;
 }
#endif
 // Alpha is copied from the centre frame; RGB is filtered as delivered.
 std::vector<unsigned char> alpha;
 if(current.channels==4){alpha.resize(size_t(w)*h*current.sampleBytes);parallelRows(h,[&](int y0,int y1){for(int y=y0;y<y1;++y)for(int x=0;x<w;++x)std::memcpy(&alpha[(size_t(y)*w+x)*current.sampleBytes],current.sample(x,y,3),current.sampleBytes);});}
#ifdef FCD_WITH_ENGINE
 if(inProcessEngineEnabled(config)){
  const auto inputPackStarted=RenderClock::now();double temporalFetchSeconds=0.;
  std::vector<std::unique_ptr<Image>> heldImages;std::vector<Image*> images;std::ostringstream inputIdentifiers;inputIdentifiers<<'[';
  for(int f=lo;f<=hi;++f){
   if(fx->abort(e)){fcd::log::info("render_aborted","frame="+std::to_string(t));return kOfxStatFailed;}std::unique_ptr<Image> other;if(f!=t){const auto fetchStarted=RenderClock::now();other=fetch(i.source,f,"temporal_source");temporalFetchSeconds+=std::chrono::duration<double>(RenderClock::now()-fetchStarted).count();if(other->b!=current.b)other=std::make_unique<Image>(*other,current.b);}Image&im=f==t?current:*other;
   require(im.b==current.b&&im.channels==current.channels&&im.depth==current.depth,"temporal images changed bounds, components or depth");std::string identifier;if(f!=lo)inputIdentifiers<<',';inputIdentifiers<<inputImageIdentity(im,f,&identifier);
   images.push_back(&im);if(other)heldImages.push_back(std::move(other));
  }
  inputIdentifiers<<']';
  // Exact content keys: a retained frame is reused only when the packed bytes
  // are identical; every frame is validated by the comparison or by packing.
  const size_t count=images.size(),samples=size_t(w)*h*3;
  std::vector<int> hit(count,-1);std::vector<std::shared_ptr<const std::vector<float>>> packed(count);
  auto examine=[&](size_t j){
   std::vector<float> buffer(inputPackingSamples(current));const int frame=lo+int(j);
   for(size_t k=0;k<engineFrames.size();++k){const auto&r=engineFrames[k];if(r.owner==i.sourceIdentity&&r.frame==frame&&r.premult==int(images[j]->premult)&&r.pixels->size()==samples&&packedEquals(*images[j],*r.pixels,buffer)){hit[j]=int(k);packed[j]=r.pixels;return;}}
   packed[j]=packInputPixels(*images[j],buffer);
  };
  {std::vector<std::future<void>> pending;for(size_t j=0;j<count;++j)pending.push_back(std::async(std::launch::async,examine,j));for(auto&task:pending)task.get();}
  std::vector<uint64_t> keys(count);uint64_t freshFrames=0,reusedFrames=0;std::set<uint64_t> windowKeys;
  for(size_t j=0;j<count;++j){
   if(hit[j]>=0){auto&r=engineFrames[size_t(hit[j])];keys[j]=r.key;r.age=++engineAge;++reusedFrames;}
   else{keys[j]=++engineKeyCounter;engineFrames.push_back({i.sourceIdentity,keys[j],packed[j],lo+int(j),int(images[j]->premult),++engineAge});++freshFrames;}
   windowKeys.insert(keys[j]);
  }
  // Bounds apply per instance; only this instance's frames are evicted.
  const uint64_t owner=i.sourceIdentity;
  auto retained=[&](){size_t n=0;uint64_t b=0;for(auto&r:engineFrames)if(r.owner==owner){++n;b+=r.pixels->size()*4;}return std::make_pair(n,b);};
  for(auto use=retained();use.first>kEngineFrameSlots||use.second>kEngineFrameBytes;use=retained()){
   size_t oldest=engineFrames.size();for(size_t k=0;k<engineFrames.size();++k)if(engineFrames[k].owner==owner&&!windowKeys.count(engineFrames[k].key)&&(oldest==engineFrames.size()||engineFrames[k].age<engineFrames[oldest].age))oldest=k;
   if(oldest==engineFrames.size())break;engineFrames.erase(engineFrames.begin()+long(oldest));
  }
  const auto inputPackFinished=RenderClock::now();
  if(fx->abort(e)){fcd::log::info("render_aborted","frame="+std::to_string(t));return kOfxStatFailed;}
  std::vector<const float*> framePointers(count);for(size_t j=0;j<count;++j)framePointers[j]=packed[j]->data();
  const EngineBackend*backend=nullptr;FcdEngine*engine=sharedMetalEngine(i.sourceIdentity,w,h,backend);  // after the unlocked fetches
  FcdRenderRequest request{w,h,int32_t(count),int32_t(t-lo),mr,legacy?1:0,detail,ly,lc,lm};
  std::vector<float> pixels(samples);char engineError[1024]={0};
  const auto engineStarted=RenderClock::now();
  const int engineStatus=backend->render(engine,&request,framePointers.data(),keys.data(),pixels.data(),engineError,sizeof(engineError));
  const auto engineFinished=RenderClock::now();
  if(engineStatus!=0)engineFrames.clear();
  require(engineStatus==0,std::string(backend->name)+" engine render failed: "+engineError,kOfxStatFailed);
  require(!fx->abort(e),"render aborted",kOfxStatFailed);
  // Validate every sample before touching the host output (rows in parallel).
  auto rowsInParallel=[&](auto&&body){parallelRows(h,body);};
  std::atomic<bool> finite{true};
  rowsInParallel([&](int y0,int y1){bool ok=true;const float*v=pixels.data()+size_t(y0)*w*3;const size_t n=size_t(y1-y0)*w*3;for(size_t k=0;k<n;++k)ok&=std::isfinite(v[k]);if(!ok)finite=false;});
  require(finite,"nonfinite engine output",kOfxStatFailed);
  uint64_t clippedLow=0,clippedHigh=0;double maxQuantizationError=0.,squaredQuantizationError=0.;
  if(out.depth==PixelDepth::Short)for(float v:pixels){clippedLow+=v<0.f;clippedHigh+=v>1.f;double error=double(decodeShort(encodeShort(v)))-double(v);maxQuantizationError=std::max(maxQuantizationError,std::abs(error));squaredQuantizationError+=error*error;}
  if(out.depth==PixelDepth::Half)for(float v:pixels){auto encoded=encodeHalf(v);double error=double(decodeHalf(encoded))-double(v);maxQuantizationError=std::max(maxQuantizationError,std::abs(error));squaredQuantizationError+=error*error;}
  const auto publicationStarted=RenderClock::now();
  rowsInParallel([&](int y0,int y1){for(int y=y0;y<y1;++y)for(int x=0;x<w;++x){for(int c=0;c<3;++c)out.write(x,y,c,pixels[(size_t(y)*w+x)*3+c]);if(out.channels==4)std::memcpy(out.sample(x,y,3),&alpha[(size_t(y)*w+x)*out.sampleBytes],out.sampleBytes);}});
  const auto publicationFinished=RenderClock::now();
  auto elapsed=[](auto begin,auto end){return std::chrono::duration<double>(end-begin).count();};
  std::ostringstream status;status.precision(17);
  status<<"{\"state\":\"published\",\"execution\":\"in_process_"<<backend->id<<"_engine\",\"engine_selection\":\""<<jsonEscape(engineSelection)<<"\",\"engine_identity\":\""<<backend->identity(engine)<<"\",\"time\":"<<t<<",\"first\":"<<lo<<",\"last\":"<<hi<<",\"detail\":"<<detail<<",\"detail_model\":\""<<(legacy?"legacy":"modern")<<"\",\"motion_range\":"<<mr<<",\"luma_threshold\":"<<ly<<",\"chroma_threshold\":"<<lc<<",\"motion_threshold\":"<<lm<<",\"fps\":"<<fps
        <<",\"input_image_identifiers\":"<<inputIdentifiers.str()<<",\"host_gpu_capabilities\":"<<hostGpu<<",\"host_supported_pixel_depths\":"<<hostDepths<<",\"host_ranges\":"<<hostRangesJson(i,e)
        <<",\"adapter_timings\":{\"schema\":2,\"lock_wait_seconds\":"<<elapsed(renderEntered,renderLocked)<<",\"setup_seconds\":"<<elapsed(renderLocked,initialFetchStarted)<<",\"current_output_fetch_seconds\":"<<elapsed(initialFetchStarted,initialFetchFinished)<<",\"temporal_fetch_seconds\":"<<temporalFetchSeconds<<",\"input_compare_pack_excluding_fetch_seconds\":"<<std::max(0.,elapsed(inputPackStarted,inputPackFinished)-temporalFetchSeconds)<<",\"engine_seconds\":"<<elapsed(engineStarted,engineFinished)<<",\"output_validate_seconds\":"<<elapsed(engineFinished,publicationStarted)<<",\"publication_seconds\":"<<elapsed(publicationStarted,publicationFinished)<<",\"elapsed_seconds\":"<<elapsed(renderEntered,publicationFinished)<<",\"input_frames\":"<<count<<",\"fresh_input_frames\":"<<freshFrames<<",\"reused_input_frames\":"<<reusedFrames<<"}"
        <<",\"host_precision\":{\"depth\":\""<<(out.depth==PixelDepth::Float?"Float":out.depth==PixelDepth::Half?"Half":"Short")<<"\",\"clipped_low_components\":"<<clippedLow<<",\"clipped_high_components\":"<<clippedHigh<<",\"max_quantization_error\":"<<maxQuantizationError<<",\"rms_quantization_error\":"<<std::sqrt(squaredQuantizationError/double(std::max<size_t>(1,samples)))<<"},\"alpha_preserved\":true}\n";
  commitOutput();
  publishRender(work,status.str(),renderSummary(std::string("cpu_images_")+backend->id+" fresh_frames="+std::to_string(freshFrames)+" reused_frames="+std::to_string(reusedFrames),elapsed(engineStarted,engineFinished)));
  workerGuard.published=true;
#ifdef FCD_WITH_CUDA_ENGINE
  engineIdleTrimmer.touchLocked();
#endif
  return kOfxStatOK;
 }
#endif
 auto*session=prepareWorker(e,work->path,config);
 const uint64_t frameBytes=uint64_t(w)*h*12;
 size_t cacheCapacity=session&&!session->sourceEpoch.empty()?std::min(session->sourceSlots,size_t(session->sourceBytes/frameBytes)):0;
 bool sourceManifest=cacheCapacity>=size_t(n)&&env("FABIOCOLOR_DEFLICKER_DISABLE_SOURCE_CACHE")!="1";
 if(!sourceManifest&&session){session->sourceEntries={};session->sourceScope.clear();}
 auto sourceScope=sourceScopeIdentity(i,current,range,fps,session);
 auto plannedSlots=sourceManifest&&session->sourceScope==sourceScope?session->sourceEntries:std::array<SourceSlot,16>{};
 uint64_t plannedAge=sourceManifest?session->sourceAge:0;std::set<size_t>usedSlots;
 const auto inputPackStarted=RenderClock::now();double temporalFetchSeconds=0.;uint64_t freshFrames=0,reusedFrames=0;
 std::ofstream input;if(!sourceManifest){input.open(work->path/"input.rgb32",std::ios::binary);require(bool(input),"cannot write worker input",kOfxStatFailed);}std::vector<float> row(inputPackingSamples(current));
 std::ostringstream inputIdentifiers,sourceFrames;inputIdentifiers<<'[';sourceFrames<<'[';
 // Fetch every host image on this thread (host suites are not called concurrently).
 std::vector<std::unique_ptr<Image>> heldImages;std::vector<Image*> images;std::vector<std::string> keys;
 for(int f=lo;f<=hi;++f){
  if(fx->abort(e)){fcd::log::info("render_aborted","frame="+std::to_string(t));return kOfxStatFailed;}std::unique_ptr<Image> other;if(f!=t){const auto fetchStarted=RenderClock::now();other=fetch(i.source,f,"temporal_source");temporalFetchSeconds+=std::chrono::duration<double>(RenderClock::now()-fetchStarted).count();if(other->b!=current.b)other=std::make_unique<Image>(*other,current.b);}Image&im=f==t?current:*other;
  require(im.b==current.b&&im.channels==current.channels&&im.depth==current.depth,"temporal images changed bounds, components or depth");std::string identifier;if(f!=lo)inputIdentifiers<<',';inputIdentifiers<<inputImageIdentity(im,f,&identifier);
  if(!sourceManifest){writeInputPixels(im,input,row);++freshFrames;continue;}
  // Both sample conversion and premult guards are bound to each actual image.
  keys.push_back(std::to_string(f)+":"+std::to_string(im.premult));images.push_back(&im);if(other)heldImages.push_back(std::move(other));
 }
 if(sourceManifest){
  // Compare (or pack) every frame in parallel. Keys contain the frame number, so
  // two frames can never claim the same slot; every frame is validated either by
  // the comparison or by packing. Exceptions surface through the futures.
  const size_t count=images.size(),packedSamples=size_t(w)*h*3;
  std::vector<size_t> hitSlot(count,cacheCapacity);std::vector<std::shared_ptr<const std::vector<float>>> packed(count);
  auto examine=[&](size_t j){
   std::vector<float> buffer(inputPackingSamples(current));
   for(size_t k=0;k<cacheCapacity;++k)if(plannedSlots[k].key==keys[j]&&plannedSlots[k].pixels&&plannedSlots[k].pixels->size()==packedSamples&&packedEquals(*images[j],*plannedSlots[k].pixels,buffer)){hitSlot[j]=k;packed[j]=plannedSlots[k].pixels;return;}
   packed[j]=packInputPixels(*images[j],buffer);
  };
  {std::vector<std::future<void>> pending;for(size_t j=0;j<count;++j)pending.push_back(std::async(std::launch::async,examine,j));for(auto&task:pending)task.get();}
  std::set<size_t> reserved;for(size_t j=0;j<count;++j)if(hitSlot[j]<cacheCapacity)reserved.insert(hitSlot[j]);
  for(size_t j=0;j<count;++j){
   const int f=lo+int(j);const bool hit=hitSlot[j]<cacheCapacity;size_t slot=hitSlot[j];
   if(!hit)for(size_t k=0;k<cacheCapacity;++k)if(!usedSlots.count(k)&&!reserved.count(k)&&(slot==cacheCapacity||plannedSlots[k].key.empty()||plannedSlots[k].age<plannedSlots[slot].age)){slot=k;if(plannedSlots[k].key.empty())break;}
   auto token=hit?plannedSlots[slot].token:opaqueToken();if(slot<cacheCapacity){usedSlots.insert(slot);plannedSlots[slot]={keys[j],token,++plannedAge,packed[j]};}
   if(f!=lo)sourceFrames<<',';sourceFrames<<"{\"frame\":"<<f<<",\"slot\":"<<(slot<cacheCapacity?std::to_string(slot):"null")<<",\"token\":\""<<token<<"\",\"file\":";
   if(hit){sourceFrames<<"null}";++reusedFrames;}
   else{auto name="frame-"+std::to_string(f-lo)+".rgb32";auto path=work->path/name;ExclusiveFrameBuffer freshBuffer(path);std::ostream fresh(&freshBuffer);fresh.write(reinterpret_cast<const char*>(packed[j]->data()),std::streamsize(packed[j]->size()*sizeof(float)));require(bool(fresh),"fresh source frame write failed",kOfxStatFailed);freshBuffer.finish();sourceFrames<<'"'<<name<<"\"}";++freshFrames;}
  }
 }
 if(!sourceManifest){input.close();require(bool(input),"input write failed",kOfxStatFailed);}inputIdentifiers<<']';sourceFrames<<']';
 const auto inputPackFinished=RenderClock::now();
 std::random_device random;uint64_t nonce=(uint64_t(random())<<32)|random();auto device=config.device;
 std::ofstream request(work->path/"request.json");request.precision(17);request<<"{\"protocol\":1,\"nonce\":"<<nonce<<",\"width\":"<<w<<",\"height\":"<<h<<",\"count\":"<<n<<",\"center\":"<<t-lo<<",\"first\":"<<range[0]<<",\"last\":"<<range[1]<<",\"time\":"<<t<<",\"motion_range\":\""<<std::array<const char*,3>{"small","medium","large"}[mr]<<"\",\"detail\":"<<detail<<",\"detail_model\":\""<<(legacy?"legacy":"modern")<<"\""<<",\"luma_threshold\":"<<ly<<",\"chroma_threshold\":"<<lc<<",\"motion_threshold\":"<<lm<<",\"fps\":"<<fps<<",\"device\":\""<<device<<"\"";if(!config.profile.empty())request<<",\"profile\":\""<<config.profile<<"\"";if(sourceManifest)request<<",\"source_transport\":{\"schema\":1,\"epoch\":\""<<session->sourceEpoch<<"\",\"scope\":\""<<sourceScope<<"\",\"frames\":"<<sourceFrames.str()<<"}";request<<"}\n";request.close();require(bool(request),"request write failed",kOfxStatFailed);
 const auto workerCallStarted=RenderClock::now();runWorker(e,work->path,config,nonce,sourceManifest);require(!fx->abort(e),"render aborted",kOfxStatFailed);const auto workerCallFinished=RenderClock::now();
 auto output=work->path/"output.rgb32";require(fs::is_regular_file(output)&&!fs::is_symlink(output)&&fs::file_size(output)==32+uint64_t(w)*h*12,"worker output size invalid");std::ifstream result(output,std::ios::binary);std::array<char,8>magic{};std::array<uint32_t,4>header{};uint64_t gotNonce=0;result.read(magic.data(),8);result.read(reinterpret_cast<char*>(header.data()),16);result.read(reinterpret_cast<char*>(&gotNonce),8);require(std::memcmp(magic.data(),"FCDOUT1\0",8)==0&&header==std::array<uint32_t,4>{uint32_t(w),uint32_t(h),3,1}&&gotNonce==nonce,"worker output identity mismatch");std::vector<float>pixels(size_t(w)*h*3);result.read(reinterpret_cast<char*>(pixels.data()),pixels.size()*4);require(bool(result)&&std::all_of(pixels.begin(),pixels.end(),[](float v){return std::isfinite(v);}),"invalid worker output pixels");
 const auto outputReadFinished=RenderClock::now();
 // Validate everything before touching the host's output buffer.

 uint64_t clippedLow=0,clippedHigh=0;double maxQuantizationError=0.,squaredQuantizationError=0.;
 if(out.depth==PixelDepth::Short)for(float v:pixels){clippedLow+=v<0.f;clippedHigh+=v>1.f;double error=double(decodeShort(encodeShort(v)))-double(v);maxQuantizationError=std::max(maxQuantizationError,std::abs(error));squaredQuantizationError+=error*error;}
 if(out.depth==PixelDepth::Half)for(float v:pixels){auto encoded=encodeHalf(v);double error=double(decodeHalf(encoded))-double(v);maxQuantizationError=std::max(maxQuantizationError,std::abs(error));squaredQuantizationError+=error*error;}
 const auto publicationStarted=RenderClock::now();
 for(int y=0;y<h;++y)for(int x=0;x<w;++x){for(int c=0;c<3;++c)out.write(x,y,c,pixels[(size_t(y)*w+x)*3+c]);if(out.channels==4)std::memcpy(out.sample(x,y,3),&alpha[(size_t(y)*w+x)*out.sampleBytes],out.sampleBytes);}
 const auto publicationFinished=RenderClock::now();
 std::ostringstream precision;precision.precision(17);precision<<",\"host_precision\":{\"depth\":\""<<(out.depth==PixelDepth::Float?"Float":out.depth==PixelDepth::Half?"Half":"Short")<<"\",\"sample_bytes\":"<<out.sampleBytes<<",\"input_conversion\":\""<<(out.depth==PixelDepth::Float?"bit_preserving_float32":out.depth==PixelDepth::Half?"finite_binary16_to_float32_exact":"uint16_div_65535_float32")<<"\",\"output_conversion\":\""<<(out.depth==PixelDepth::Float?"bit_preserving_float32":out.depth==PixelDepth::Half?"finite_binary16_round_nearest_ties_even_no_unit_clamp":"clamp_0_1_times_65535_round_nearest_ties_even")<<"\",\"clipped_low_components\":"<<clippedLow<<",\"clipped_high_components\":"<<clippedHigh<<",\"max_abs_publication_error\":"<<maxQuantizationError<<",\"rms_publication_error\":"<<std::sqrt(squaredQuantizationError/pixels.size())<<",\"alpha_raw_bits_preserved\":true}";
 std::string timing;if(sharedWorker){std::ostringstream value;value.precision(17);value<<",\"transport\":\"anonymous_stdio_persistent_v1\",\"session_pid\":"<<sharedWorker->child.pid()<<",\"session_creation_ticks\":"<<sharedWorker->child.creationTicks()<<",\"worker_request_sequence\":"<<sharedWorker->sequence<<",\"reused\":"<<(sharedWorker->lastReused?"true":"false")<<",\"spawn_seconds\":"<<(sharedWorker->lastReused?0:sharedWorker->spawnSeconds)<<",\"readiness_seconds\":"<<(sharedWorker->lastReused?0:sharedWorker->readySeconds)<<",\"request_seconds\":"<<sharedWorker->lastRequestSeconds<<lifecycleFields();timing=value.str();}
 const auto phasesCaptured=RenderClock::now();auto elapsed=[](auto begin,auto end){return std::chrono::duration<double>(end-begin).count();};
 std::ostringstream phases;phases.precision(17);phases<<",\"adapter_timings\":{\"schema\":1,\"clock\":\"steady_clock\",\"scope\":\"render entry through phase capture; excludes status write, RAII teardown and host export outside this callback\",\"lock_wait_seconds\":"<<elapsed(renderEntered,renderLocked)<<",\"setup_seconds\":"<<elapsed(renderLocked,initialFetchStarted)<<",\"current_output_fetch_seconds\":"<<elapsed(initialFetchStarted,initialFetchFinished)<<",\"input_prepare_seconds\":"<<elapsed(initialFetchFinished,inputPackStarted)<<",\"temporal_fetch_seconds\":"<<temporalFetchSeconds<<",\"input_pack_write_excluding_fetch_seconds\":"<<std::max(0.,elapsed(inputPackStarted,inputPackFinished)-temporalFetchSeconds)<<",\"request_prepare_seconds\":"<<elapsed(inputPackFinished,workerCallStarted)<<",\"worker_call_seconds\":"<<elapsed(workerCallStarted,workerCallFinished)<<",\"output_read_validate_seconds\":"<<elapsed(workerCallFinished,outputReadFinished)<<",\"output_precision_validate_seconds\":"<<elapsed(outputReadFinished,publicationStarted)<<",\"publication_seconds\":"<<elapsed(publicationStarted,publicationFinished)<<",\"receipt_prepare_seconds\":"<<elapsed(publicationFinished,phasesCaptured)<<",\"elapsed_before_phase_receipt_seconds\":"<<elapsed(renderEntered,phasesCaptured)<<",\"input_frames\":"<<n<<",\"input_RGB32_bytes\":"<<uint64_t(w)*h*n*12<<",\"fresh_input_frames\":"<<freshFrames<<",\"reused_input_frames\":"<<reusedFrames<<",\"fresh_input_RGB32_bytes\":"<<freshFrames*frameBytes<<",\"reused_input_RGB32_bytes\":"<<reusedFrames*frameBytes<<",\"source_transport_schema\":"<<(sourceManifest?1:0)<<",\"output_RGB32_bytes\":"<<uint64_t(w)*h*12<<"}";
 std::ostringstream status;status.precision(17);status<<"{\"state\":\"published\",\"protocol\":1,\"nonce\":"<<nonce<<",\"source_instance_id\":"<<i.sourceIdentity<<",\"source_generation\":"<<i.sourceGeneration<<",\"fps_source\":\""<<cadence.source<<"\",\"fps\":"<<fps<<",\"frame_rate_override\":"<<cadence.overrideRate<<",\"fps_host_properties\":"<<cadence.hostJson<<",\"input_image_identifiers\":"<<inputIdentifiers.str()<<",\"host_gpu_capabilities\":"<<hostGpu<<",\"host_supported_pixel_depths\":"<<hostDepths<<timing<<phases.str()<<precision.str()<<",\"alpha_preserved\":true,\"row_order\":\"top_down_worker\"}\n";
 if(sourceManifest){session->sourceEntries=std::move(plannedSlots);session->sourceScope=sourceScope;session->sourceAge=plannedAge;}
 commitOutput();publishRender(work,status.str(),renderSummary("worker",elapsed(workerCallStarted,workerCallFinished)));workerGuard.published=true;idleReaper.deferLocked("render_complete");return kOfxStatOK;
}
void defineCadenceParam(OfxParamSetHandle set){
 OfxPropertySetHandle p;check(params->paramDefine(set,kOfxParamTypeDouble,"frame_rate_override",&p),"define source frame rate override");
 ss(p,kOfxPropLabel,"Frame rate override (0 = host)");ss(p,kOfxParamPropHint,"Use the source frame rate when the host reports it incorrectly. Zero uses the host rate. This declares cadence only; frames are not retimed.");si(p,kOfxParamPropAnimates,0);
 check(prop->propSetDouble(p,kOfxParamPropDefault,0,0.),"cadence default");check(prop->propSetDouble(p,kOfxParamPropMin,0,0.),"cadence minimum");check(prop->propSetDouble(p,kOfxParamPropMax,0,240.),"cadence maximum");
}
void defineLegacyParam(OfxParamSetHandle set){OfxPropertySetHandle p;check(params->paramDefine(set,kOfxParamTypeBoolean,"legacy_detail",&p),"define legacy detail");ss(p,kOfxPropLabel,"Legacy detail");ss(p,kOfxParamPropHint,"Use the older height-based detail-restoration scale. Off uses the modern resolution-based scale; temporal filtering and motion estimation are unchanged.");si(p,kOfxParamPropAnimates,0);si(p,kOfxParamPropDefault,0);}
void defineParam(OfxParamSetHandle set,const char*name,const char*type,const char*label,const std::vector<const char*>&choices={}){OfxPropertySetHandle p;check(params->paramDefine(set,type,name,&p),"define parameter");ss(p,kOfxPropLabel,label);si(p,kOfxParamPropAnimates,0);if(choices.empty()){check(prop->propSetDouble(p,kOfxParamPropDefault,0,100.),"default");check(prop->propSetDouble(p,kOfxParamPropMin,0,0.),"min");check(prop->propSetDouble(p,kOfxParamPropMax,0,100.),"max");}else{for(size_t j=0;j<choices.size();++j)ss(p,kOfxParamPropChoiceOption,choices[j],int(j));si(p,kOfxParamPropDefault,std::strcmp(name,"detail")==0?2:0);}}
void defineDetailSlider(OfxParamSetHandle set){
 OfxPropertySetHandle p;check(params->paramDefine(set,kOfxParamTypeDouble,"detail",&p),"define detail slider");
 ss(p,kOfxPropLabel,"Detail to Restore");ss(p,kOfxParamPropHint,"Continuous detail restoration from 0 (temporal filtering only) to 1. Default 1; values such as 0.5 and 0.75 retain their exact processing values.");ss(p,kOfxParamPropDoubleType,kOfxParamDoubleTypePlain);si(p,kOfxParamPropAnimates,0);
 for(auto setting:{std::make_pair(kOfxParamPropDefault,1.),{kOfxParamPropMin,0.},{kOfxParamPropMax,1.},{kOfxParamPropDisplayMin,0.},{kOfxParamPropDisplayMax,1.},{kOfxParamPropIncrement,.01}})check(prop->propSetDouble(p,setting.first,0,setting.second),"detail slider property");
 // Digits is a presentation hint: Nucoda reports ErrUnknown for it. Only
 // absence is optional; every other error and every numeric property is fatal.
 auto digitsStatus=prop->propSetInt(p,kOfxParamPropDigits,0,3);
 if(digitsStatus!=kOfxStatErrUnknown)check(digitsStatus,kOfxParamPropDigits);
}
// Project rectangle in canonical coordinates: the OFX project extent runs from
// (0,0); ProjectOffset positions the letterboxed project size, not the extent.
OfxRectD projectRect(OfxImageEffectHandle e){
 double extent[2]={0,0};check(prop->propGetDoubleN(properties(e),kOfxImageEffectPropProjectExtent,2,extent),"project extent");
 require(std::isfinite(extent[0])&&std::isfinite(extent[1])&&extent[0]>0&&extent[1]>0,"invalid project extent");
 return OfxRectD{0.,0.,extent[0],extent[1]};
}
#ifndef FCD_PLUGIN_VERSION
#define FCD_PLUGIN_VERSION "unversioned"
#endif
#ifndef FCD_BUILD_ID
#define FCD_BUILD_ID "unknown"
#endif
std::string pluginModulePath(){
#ifdef _WIN32
 HMODULE own=nullptr;if(!GetModuleHandleExW(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS|GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,reinterpret_cast<LPCWSTR>(&pluginModulePath),&own))return "?";
 std::vector<wchar_t> name(32768);DWORD count=GetModuleFileNameW(own,name.data(),DWORD(name.size()));return count&&count<name.size()?fs::path(std::wstring(name.data(),count)).u8string():"?";
#else
 Dl_info info{};return dladdr(reinterpret_cast<void*>(&pluginModulePath),&info)&&info.dli_fname?std::string(info.dli_fname):"?";
#endif
}
std::string operatingSystem(){
#ifdef _WIN32
 // RtlGetVersion reports the real version (GetVersionEx is manifest-capped).
 struct Version{ULONG size,major,minor,build,platform;WCHAR csd[128];} v{sizeof(Version),0,0,0,0,{}};
 using Get=LONG(WINAPI*)(Version*);auto get=reinterpret_cast<Get>(reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"),"RtlGetVersion")));
 if(!get||get(&v)!=0)return "Windows";return "Windows "+std::to_string(v.major)+"."+std::to_string(v.minor)+"."+std::to_string(v.build);
#else
 struct utsname u{};if(uname(&u)!=0)return "unknown";return std::string(u.sysname)+" "+u.release+" "+u.machine;
#endif
}
std::string hostVersionLabel(){
 if(!host||!host->host||!prop)return {};
 char*v=nullptr;if(prop->propGetString&&prop->propGetString(host->host,kOfxPropVersionLabel,0,&v)==kOfxStatOK&&v&&*v)return v;
 // Hosts without a label (Nuke) may still give the numeric version.
 int n=0;if(!prop->propGetDimension||!prop->propGetInt||prop->propGetDimension(host->host,kOfxPropVersion,&n)!=kOfxStatOK||n<1)return {};
 std::string out;for(int k=0;k<std::min(n,4);++k){int x=0;if(prop->propGetInt(host->host,kOfxPropVersion,k,&x)!=kOfxStatOK)break;out+=(k?".":"")+std::to_string(x);}return out;
}
void logSession(int version){
 std::ostringstream o;o<<"plugin="<<(version==1?"com.fabiocolor.deflicker.slider":"com.fabiocolor.deflicker")<<" version="<<FCD_PLUGIN_VERSION<<" build="<<FCD_BUILD_ID<<" engines=";
#if defined(FCD_WITH_METAL_ENGINE)
 o<<"metal";
#elif defined(FCD_WITH_CUDA_ENGINE)
 o<<"cuda";
#ifdef FCD_WITH_OPENCL_ENGINE
 o<<"+opencl";
#endif
#else
 o<<"worker-only";
#endif
 o<<" host=\""<<hostName()<<"\" host_version=\""<<hostVersionLabel()<<"\" os=\""<<operatingSystem()<<"\" cpu_threads="<<std::thread::hardware_concurrency()<<" module=\""<<pluginModulePath()<<"\" log_level="<<fcd::log::configuredLevel();
 for(const char*k:{"FABIOCOLOR_DEFLICKER_ENGINE","FABIOCOLOR_DEFLICKER_HOST_CUDA","FABIOCOLOR_DEFLICKER_HOST_OPENCL","FABIOCOLOR_DEFLICKER_PYTHON","FABIOCOLOR_DEFLICKER_DEVICE","FABIOCOLOR_DEFLICKER_AUDIT_DIR","FABIOCOLOR_DEFLICKER_WORKER_SCRIPT",
                   "FABIOCOLOR_DEFLICKER_IMAGE_DIAGNOSTICS","FABIOCOLOR_DEFLICKER_INPUT_REUSE","FABIOCOLOR_DEFLICKER_DISABLE_INPUT_REUSE","FABIOCOLOR_DEFLICKER_DISABLE_SOURCE_CACHE","FABIOCOLOR_DEFLICKER_LOG","FABIOCOLOR_DEFLICKER_LOG_DIR",
                   "FCD_OPENCL_DEVICE","FCD_OPENCL_OPTIONS","FCD_OPENCL_SOURCE_FILE","FCD_OPENCL_PROFILE","FCD_OPENCL_SEPARATE_LAGS","FCD_OPENCL_HALF_TEXTURES"})
  if(auto*v=std::getenv(k))o<<" "<<k<<"=\""<<v<<"\"";
 fcd::log::info("load",o.str());
}
OfxStatus entryVersion(int version,const char*action,const void*handle,OfxPropertySetHandle in,OfxPropertySetHandle out){auto e=(OfxImageEffectHandle)handle;try{
 if(std::strcmp(action,kOfxActionLoad)==0){
  std::lock_guard<std::mutex>lifecycleLock(moduleLifecycleMutex);
  auto requestedHost=versionHosts[version];require(requestedHost,"host missing");
  if(loadedVersions[0]||loadedVersions[1]){require(host&&host->host==requestedHost->host&&host->fetchSuite==requestedHost->fetchSuite,"plugin majors require the same host provider",kOfxStatErrMissingHostFeature);loadedVersions[version]=true;logSession(version);return kOfxStatOK;}
  host=requestedHost;
  auto nextFx=(OfxImageEffectSuiteV1*)host->fetchSuite(host->host,kOfxImageEffectSuite,1);
  auto nextProp=(OfxPropertySuiteV1*)host->fetchSuite(host->host,kOfxPropertySuite,1);
  auto nextParams=(OfxParameterSuiteV1*)host->fetchSuite(host->host,kOfxParameterSuite,1);
  require(nextFx&&nextProp&&nextParams,"required OFX suites missing",kOfxStatErrMissingHostFeature);
  int temporal=0;check(nextProp->propGetInt(host->host,kOfxImageEffectPropTemporalClipAccess,0,&temporal),"host temporal clip access");require(temporal!=0,"host temporal clip access unsupported",kOfxStatErrMissingHostFeature);
  // Publish suites and load ownership only after complete admission. Failed
  // first Loads leave neither a phantom owner nor a partially replaced suite.
  fx=nextFx;prop=nextProp;params=nextParams;
  messages=(OfxMessageSuiteV1*)host->fetchSuite(host->host,kOfxMessageSuite,1);timeline=(OfxTimeLineSuiteV1*)host->fetchSuite(host->host,kOfxTimeLineSuite,1);
  {std::lock_guard<std::mutex>lock(renderMutex);idleReaper.enableLocked();
#ifdef FCD_WITH_CUDA_ENGINE
  engineIdleTrimmer.enableLocked();
#endif
  loadedVersions[version]=true;}logSession(version);return kOfxStatOK;
 }
 if(std::strcmp(action,kOfxActionUnload)==0){fcd::log::info("unload","plugin_major="+std::to_string(version));std::lock_guard<std::mutex>lifecycleLock(moduleLifecycleMutex);if(!loadedVersions[version])return kOfxStatReplyDefault;loadedVersions[version]=false;if(loadedVersions[0]||loadedVersions[1])return workerCleanupFailed?kOfxStatFailed:kOfxStatOK;idleReaper.stop();
#ifdef FCD_WITH_CUDA_ENGINE
 engineIdleTrimmer.stop();
#endif
 std::lock_guard<std::mutex>lock(renderMutex);closeWorker("unload_close");
#ifdef FCD_WITH_ENGINE
 destroyMetalEngine();
#endif
return workerCleanupFailed?kOfxStatFailed:kOfxStatOK;}
 if(std::strcmp(action,kOfxActionDescribe)==0){auto p=properties(e);
#ifdef FCD_WITH_METAL_ENGINE
 // Host Metal buffers go straight to the in-process engine (no CPU readback).
 if(env("FABIOCOLOR_DEFLICKER_ENGINE")!="worker")ss(p,"OfxImageEffectPropMetalRenderSupported","true");
#endif
#ifdef FCD_WITH_CUDA_ENGINE
 // Host CUDA buffers go straight to the in-process engine; hosts
 // without OFX CUDA (Nuke, Nucoda, DIAMANT) keep supplying CPU images.
 // Hosts without OFX CUDA may not know these properties (Nucoda reports
 // ErrUnknown); that only means CPU images, never a failed Describe.
 if(env("FABIOCOLOR_DEFLICKER_ENGINE")!="worker"&&env("FABIOCOLOR_DEFLICKER_ENGINE")!="opencl"&&env("FABIOCOLOR_DEFLICKER_HOST_CUDA")!="0")
  for(const char*name:{"OfxImageEffectPropCudaRenderSupported","OfxImageEffectPropCudaStreamSupported"}){auto status=prop->propSetString(p,name,0,"true");if(status!=kOfxStatErrUnknown)check(status,name);}
#endif
#ifdef FCD_WITH_OPENCL_ENGINE
 // Host OpenCL buffers (AMD/Intel GPUs) go to the OpenCL engine.
 if(env("FABIOCOLOR_DEFLICKER_ENGINE")!="worker"&&env("FABIOCOLOR_DEFLICKER_ENGINE")!="cuda"&&env("FABIOCOLOR_DEFLICKER_HOST_OPENCL")!="0"){
  auto status=prop->propSetString(p,"OfxImageEffectPropOpenCLRenderSupported",0,"true");if(status!=kOfxStatErrUnknown)check(status,"OfxImageEffectPropOpenCLRenderSupported");}
#endif
ss(p,kOfxPropLabel,version==0?"Fabiocolor Deflicker (0.1)":"Fabiocolor Deflicker");ss(p,kOfxImageEffectPluginPropGrouping,"Fabiocolor");ss(p,kOfxImageEffectPropSupportedContexts,kOfxImageEffectContextFilter);ss(p,kOfxImageEffectPropSupportedPixelDepths,kOfxBitDepthFloat,0);ss(p,kOfxImageEffectPropSupportedPixelDepths,kOfxBitDepthHalf,1);ss(p,kOfxImageEffectPropSupportedPixelDepths,kOfxBitDepthShort,2);ss(p,kOfxImageEffectPluginRenderThreadSafety,kOfxImageEffectRenderInstanceSafe);si(p,kOfxImageEffectPluginPropHostFrameThreading,0);si(p,kOfxImageEffectPropSupportsTiles,0);si(p,kOfxImageEffectPropSupportsMultiResolution,0);si(p,kOfxImageEffectPropTemporalClipAccess,1);si(p,kOfxImageEffectPropSupportsMultipleClipPARs,0);si(p,kOfxImageEffectPropSupportsMultipleClipDepths,0);return kOfxStatOK;}
 if(std::strcmp(action,kOfxImageEffectActionDescribeInContext)==0){require(str(in,kOfxImageEffectPropContext)==kOfxImageEffectContextFilter,"Filter context required");for(auto name:{kOfxImageEffectSimpleSourceClipName,kOfxImageEffectOutputClipName}){OfxPropertySetHandle p;check(fx->clipDefine(e,name,&p),"define clip");ss(p,kOfxImageEffectPropSupportedComponents,kOfxImageComponentRGB,0);ss(p,kOfxImageEffectPropSupportedComponents,kOfxImageComponentRGBA,1);si(p,kOfxImageEffectPropSupportsTiles,0);if(std::strcmp(name,"Source")==0)si(p,kOfxImageEffectPropTemporalClipAccess,1);}OfxParamSetHandle ps;check(fx->getParamSet(e,&ps),"parameter set");defineParam(ps,"motion_range",kOfxParamTypeChoice,"Motion Range",{"Small","Medium","Large"});if(version==0)defineParam(ps,"detail",kOfxParamTypeChoice,"Detail to Restore",{"0.5","0.75","1.0"});else defineDetailSlider(ps);defineLegacyParam(ps);defineCadenceParam(ps);defineParam(ps,"luma",kOfxParamTypeDouble,"Luma Threshold");defineParam(ps,"chroma",kOfxParamTypeDouble,"Chroma Threshold");defineParam(ps,"motion",kOfxParamTypeDouble,"Motion Threshold");return kOfxStatOK;}
 if(std::strcmp(action,kOfxActionCreateInstance)==0){auto i=std::make_unique<Instance>();i->continuousDetail=version==1;check(fx->clipGetHandle(e,"Source",&i->source,nullptr),"source clip");check(fx->clipGetHandle(e,"Output",&i->output,nullptr),"output clip");OfxParamSetHandle ps;check(fx->getParamSet(e,&ps),"parameters");for(auto pair:{std::make_pair("motion_range",&i->range),{"detail",&i->detail},{"luma",&i->luma},{"chroma",&i->chroma},{"motion",&i->motion},{"legacy_detail",&i->legacy},{"frame_rate_override",&i->cadence}})check(params->paramGetHandle(ps,pair.first,pair.second,nullptr),"parameter handle");check(prop->propSetPointer(properties(e),kOfxPropInstanceData,0,i.get()),"set instance");fcd::log::info("instance_create","instance="+std::to_string(i->sourceIdentity)+" plugin_major="+std::to_string(version));i.release();return kOfxStatOK;}
 if(std::strcmp(action,kOfxImageEffectActionBeginSequenceRender)==0){
  // Diagnostic: the frame range the host announces for this render sequence.
  auto&i=instance(e);double r[2]={std::nan(""),std::nan("")};i.sequenceStatus=prop->propGetDoubleN(in,kOfxImageEffectPropFrameRange,2,r);i.sequenceFirst=r[0];i.sequenceLast=r[1];
  if(prop->propGetInt(in,kOfxPropIsInteractive,0,&i.sequenceInteractive)!=kOfxStatOK)i.sequenceInteractive=-1;
  if(fcd::log::enabled(fcd::log::Debug)){std::ostringstream o;o<<"instance="<<i.sourceIdentity<<" range=["<<r[0]<<","<<r[1]<<"] status="<<i.sequenceStatus<<" interactive="<<i.sequenceInteractive;fcd::log::debug("sequence_begin",o.str());}
  return kOfxStatReplyDefault;}
 if(std::strcmp(action,kOfxImageEffectActionEndSequenceRender)==0){std::lock_guard<std::mutex>lock(renderMutex);idleReaper.deferLocked("end_sequence");return workerCleanupFailed?kOfxStatFailed:kOfxStatOK;}
 if(std::strcmp(action,kOfxActionPurgeCaches)==0){fcd::log::info("purge_caches","host asked for memory back");std::lock_guard<std::mutex>lock(renderMutex);idleReaper.cancelLocked();closeWorker("host_purge_caches");
#ifdef FCD_WITH_CUDA_ENGINE
 destroyMetalEngine();  // the host asked for its memory back
#endif
return workerCleanupFailed?kOfxStatFailed:kOfxStatOK;}
 if(std::strcmp(action,kOfxActionInstanceChanged)==0){std::lock_guard<std::mutex>lock(renderMutex);if(sourceChangeInvalidates(in))++instance(e).sourceGeneration;return kOfxStatReplyDefault;}
 if(std::strcmp(action,kOfxActionDestroyInstance)==0){std::lock_guard<std::mutex>lock(renderMutex);auto&i=instance(e);fcd::log::info("instance_destroy","instance="+std::to_string(i.sourceIdentity));
#ifdef FCD_WITH_ENGINE
 destroyInstanceEngines(i.sourceIdentity);
#endif
idleReaper.deferLocked("destroy_instance");delete &i;prop->propSetPointer(properties(e),kOfxPropInstanceData,0,nullptr);return workerCleanupFailed?kOfxStatFailed:kOfxStatOK;}
 if(std::strcmp(action,kOfxImageEffectActionGetClipPreferences)==0){
  // Filter clips use the host's common format negotiation. Float/Half/Short support
  // is declared above; do not inspect provisional components or remap depths.
  // Actual image depth/components remain strictly checked by Image at render.
  si(out,kOfxImageEffectFrameVarying,1);
  // Phoenix/Nucoda (re)bind an instance to a timeline segment with this call:
  // isIdentity pairs seen before it may belong to another segment.
  if(filmworkzHost()){auto&i=instance(e);std::lock_guard<std::mutex>identityLock(i.identityMutex);i.identityTimes.clear();}
  return kOfxStatOK;
 }
 if(std::strcmp(action,kOfxImageEffectActionGetFramesNeeded)==0){int t=frameTime(in);auto r=sourceRange(instance(e),e,kOfxImageEffectActionGetFramesNeeded,t);require(t>=r[0]&&t<=r[1],"time outside source clip");double v[2]={double(std::max(r[0],t-5)),double(std::min(r[1],t+5))};return prop->propSetDoubleN(out,"OfxImageClipPropFrameRange_Source",2,v);}
 if(std::strcmp(action,kOfxImageEffectActionGetRegionOfDefinition)==0||std::strcmp(action,kOfxImageEffectActionGetRegionsOfInterest)==0){scaleOne(in);OfxRectD rod;check(fx->clipGetRegionOfDefinition(instance(e).source,number(in,kOfxPropTime),&rod),"source RoD");if(nukeHost())rod=projectRect(e);double v[]={rod.x1,rod.y1,rod.x2,rod.y2};return prop->propSetDoubleN(out,std::strcmp(action,kOfxImageEffectActionGetRegionOfDefinition)==0?kOfxImageEffectPropRegionOfDefinition:"OfxImageClipPropRoI_Source",4,v);}
 if(std::strcmp(action,kOfxImageEffectActionIsIdentity)==0){if(filmworkzHost()){const double t=number(in,kOfxPropTime);if(t==std::round(t)&&std::abs(t)<=1e9){auto&i=instance(e);std::lock_guard<std::mutex>lock(i.identityMutex);if(i.identityTimes.size()>=256)i.identityTimes.erase(i.identityTimes.begin(),i.identityTimes.begin()+128);i.identityTimes.push_back(int(t));}}return kOfxStatReplyDefault;}
 if(std::strcmp(action,kOfxImageEffectActionRender)==0)return render(e,in);
 return kOfxStatReplyDefault;
 }catch(const HostImageUnavailable&ex){
  recordFailure(action,ex.what());const bool aborted=std::strcmp(action,kOfxImageEffectActionRender)==0&&fx->abort(e);
  fcd::log::warn("host_image_unavailable","action="+std::string(action)+" status="+std::to_string(ex.status)+" host_aborted="+(aborted?"1":"0")+" host=\""+hostName()+"\" message="+ex.what());
  if(messages&&!aborted)messages->message(e,kOfxMessageError,"fabiocolor-worker","%s",ex.what());return ex.status;
 }catch(const Error&ex){recordFailure(action,ex.what());fcd::log::error("action_failed","action="+std::string(action)+" status="+std::to_string(ex.status)+" host=\""+hostName()+"\" message="+ex.what());if(messages)messages->message(e,kOfxMessageError,"fabiocolor-worker","%s",ex.what());return ex.status;}catch(const std::bad_alloc&){fcd::log::error("action_failed","action="+std::string(action)+" out of memory");return kOfxStatErrMemory;}catch(const std::exception&ex){recordFailure(action,ex.what());fcd::log::error("action_failed","action="+std::string(action)+" host=\""+hostName()+"\" message="+ex.what());if(messages)messages->message(e,kOfxMessageError,"fabiocolor-worker","%s",ex.what());return kOfxStatFailed;}catch(...){fcd::log::error("action_failed","action="+std::string(action)+" unknown exception");return kOfxStatFailed;}}
OfxStatus entry(const char*a,const void*h,OfxPropertySetHandle i,OfxPropertySetHandle o){return entryVersion(0,a,h,i,o);}
OfxStatus sliderEntry(const char*a,const void*h,OfxPropertySetHandle i,OfxPropertySetHandle o){return entryVersion(1,a,h,i,o);}
void setHost(OfxHost*h){std::lock_guard<std::mutex>lock(moduleLifecycleMutex);versionHosts[0]=h;}
void setSliderHost(OfxHost*h){std::lock_guard<std::mutex>lock(moduleLifecycleMutex);versionHosts[1]=h;}
// Some hosts do not preserve major-version bindings for the same ID.
// Keep the old ID/Choice unchanged and give the slider a distinct durable ID.
OfxPlugin plugin={kOfxImageEffectPluginApi,1,"com.fabiocolor.deflicker",0,1,setHost,entry};
OfxPlugin sliderPlugin={kOfxImageEffectPluginApi,1,"com.fabiocolor.deflicker.slider",1,0,setSliderHost,sliderEntry};
}
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT __attribute__((visibility("default")))
#endif
extern "C" EXPORT int OfxGetNumberOfPlugins(){return 2;}
extern "C" EXPORT OfxPlugin* OfxGetPlugin(int index){return index==0?&plugin:index==1?&sliderPlugin:nullptr;}
