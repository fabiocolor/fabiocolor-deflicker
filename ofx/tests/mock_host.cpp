// CPU-only OFX host scaffolding (image, property and parameter suites) shared by the test hosts.
#include "../src/deflicker.cpp"
#include <map>
#include <cstdarg>
#include <iostream>
#include <cassert>
#ifndef _WIN32
#include <dlfcn.h>
#endif
struct Properties {std::map<std::string,std::vector<int>> ints;std::map<std::string,std::vector<double>> doubles;std::map<std::string,std::vector<std::string>> strings;std::map<std::string,std::vector<void*>> pointers;};
Properties& P(OfxPropertySetHandle p){return *reinterpret_cast<Properties*>(p);}OfxPropertySetHandle H(Properties&p){return reinterpret_cast<OfxPropertySetHandle>(&p);}
#define SCALAR(NAME,TYPE,FIELD) \
OfxStatus set##NAME(OfxPropertySetHandle p,const char*k,int i,TYPE v){auto&a=P(p).FIELD[k];a.resize(std::max(a.size(),size_t(i+1)));a[i]=v;return 0;} \
OfxStatus get##NAME(OfxPropertySetHandle p,const char*k,int i,TYPE*v){auto it=P(p).FIELD.find(k);if(it==P(p).FIELD.end()||i<0||i>=int(it->second.size()))return kOfxStatErrUnknown;*v=it->second[i];return 0;}
SCALAR(Int,int,ints) SCALAR(Double,double,doubles) SCALAR(Pointer,void*,pointers)
OfxPropertySetHandle strictPreferences=nullptr;int forbiddenPreferenceWrites=0;
OfxStatus setString(OfxPropertySetHandle p,const char*k,int i,const char*v){if(p==strictPreferences&&(std::string(k).find("OfxImageClipPropDepth_")==0||std::string(k).find("OfxImageClipPropComponents_")==0)){++forbiddenPreferenceWrites;return kOfxStatErrValue;}auto&a=P(p).strings[k];a.resize(std::max(a.size(),size_t(i+1)));a[i]=v;return 0;}
OfxStatus getString(OfxPropertySetHandle p,const char*k,int i,char**v){auto it=P(p).strings.find(k);if(it==P(p).strings.end()||i<0||i>=int(it->second.size()))return kOfxStatErrUnknown;*v=it->second[i].data();return 0;}
#define ARRAY(NAME,TYPE) \
OfxStatus set##NAME##N(OfxPropertySetHandle p,const char*k,int n,const TYPE*v){for(int i=0;i<n;++i)set##NAME(p,k,i,v[i]);return 0;} \
OfxStatus get##NAME##N(OfxPropertySetHandle p,const char*k,int n,TYPE*v){for(int i=0;i<n;++i){auto s=get##NAME(p,k,i,&v[i]);if(s)return s;}return 0;}
ARRAY(Int,int) ARRAY(Double,double)
struct Parameter {Properties props;bool choice=false;};
struct TestImage {Properties props;std::vector<float> backing;};
struct Clip {Properties props;std::map<int,std::unique_ptr<TestImage>> images;bool output=false;};
struct Effect {Properties props;std::map<std::string,Parameter> parameters;Clip source,output;};
Effect& E(OfxImageEffectHandle e){return *reinterpret_cast<Effect*>(e);}
std::vector<int> fetched;int acquired=0,released=0,abortCount=0;bool abortEnabled=false,slowImageOnce=false;int missing=-999;
OfxStatus effectProps(OfxImageEffectHandle e,OfxPropertySetHandle*p){*p=H(E(e).props);return 0;}
OfxStatus paramSet(OfxImageEffectHandle e,OfxParamSetHandle*p){*p=reinterpret_cast<OfxParamSetHandle>(&E(e).parameters);return 0;}
OfxStatus defineClip(OfxImageEffectHandle e,const char*n,OfxPropertySetHandle*p){*p=H(std::string(n)=="Source"?E(e).source.props:E(e).output.props);return 0;}
OfxStatus clipHandle(OfxImageEffectHandle e,const char*n,OfxImageClipHandle*c,OfxPropertySetHandle*p){auto&clip=std::string(n)=="Source"?E(e).source:E(e).output;*c=reinterpret_cast<OfxImageClipHandle>(&clip);if(p)*p=H(clip.props);return 0;}
OfxStatus clipProps(OfxImageClipHandle c,OfxPropertySetHandle*p){*p=H(reinterpret_cast<Clip*>(c)->props);return 0;}
OfxStatus getImage(OfxImageClipHandle c,double t,const OfxRectD*,OfxPropertySetHandle*p){auto&clip=*reinterpret_cast<Clip*>(c);if(slowImageOnce){slowImageOnce=false;std::this_thread::sleep_for(std::chrono::milliseconds(5300));}if(!clip.output)fetched.push_back(int(t));if(!clip.output&&int(t)==missing)return kOfxStatFailed;auto it=clip.images.find(int(t));if(it==clip.images.end())return kOfxStatFailed;*p=H(it->second->props);++acquired;return 0;}
OfxStatus releaseImage(OfxPropertySetHandle){++released;return 0;}
OfxStatus rod(OfxImageClipHandle,double,OfxRectD*r){*r={-7,11,-3,14};return 0;}
int aborted(OfxImageEffectHandle){return abortEnabled&&++abortCount>12;}
OfxStatus defineParameter(OfxParamSetHandle s,const char*t,const char*n,OfxPropertySetHandle*p){auto&v=(*reinterpret_cast<std::map<std::string,Parameter>*>(s))[n];v.choice=std::string(t)==kOfxParamTypeChoice||std::string(t)==kOfxParamTypeBoolean;*p=H(v.props);return 0;}
OfxStatus parameterHandle(OfxParamSetHandle s,const char*n,OfxParamHandle*h,OfxPropertySetHandle*p){auto&v=(*reinterpret_cast<std::map<std::string,Parameter>*>(s))[n];*h=reinterpret_cast<OfxParamHandle>(&v);if(p)*p=H(v.props);return 0;}
OfxStatus value(OfxParamHandle h,OfxTime t,...){auto&p=*reinterpret_cast<Parameter*>(h);va_list a;va_start(a,t);if(p.choice)*va_arg(a,int*)=p.props.ints[kOfxParamPropDefault][0];else *va_arg(a,double*)=p.props.doubles[kOfxParamPropDefault][0];va_end(a);return 0;}
std::string lastHostMessage,lastCadenceMessage,lastRenderActionMessage;
std::string progressiveBothMessage;
OfxStatus message(void*,const char*,const char*,const char*format,...){char buffer[4096];va_list args;va_start(args,format);std::vsnprintf(buffer,sizeof(buffer),format,args);va_end(args);lastHostMessage=buffer;if(lastHostMessage.find("Fabiocolor cadence diagnostic:")!=std::string::npos)lastCadenceMessage=buffer;if(lastHostMessage.find("Fabiocolor render action diagnostic:")!=std::string::npos)lastRenderActionMessage=buffer;if(lastHostMessage.find("Fabiocolor progressive action quirk admitted:")!=std::string::npos)progressiveBothMessage=buffer;return kOfxStatOK;}
OfxStatus timeBounds(void*,double*a,double*b){*a=0;*b=24;return kOfxStatOK;}
OfxStatus timeCursor(void*,double*t){*t=12;return kOfxStatOK;}
OfxTimeLineSuiteV1 ts{};OfxMessageSuiteV1 ms{};
OfxPropertySuiteV1 ps{};OfxParameterSuiteV1 pas{};OfxImageEffectSuiteV1 es{};
const void* fetch(OfxPropertySetHandle,const char*s,int v){if(v!=1)return nullptr;if(std::strcmp(s,kOfxPropertySuite)==0)return &ps;if(std::strcmp(s,kOfxParameterSuite)==0)return &pas;if(std::strcmp(s,kOfxImageEffectSuite)==0)return &es;if(std::strcmp(s,kOfxTimeLineSuite)==0)return &ts;if(std::strcmp(s,kOfxMessageSuite)==0)return &ms;return nullptr;}
void environment(const char*k,const std::string&v){
#ifdef _WIN32
 _putenv_s(k,v.c_str());
#else
 setenv(k,v.c_str(),1);
#endif
}
std::unique_ptr<TestImage> image(int f,int channels,bool negative,bool output=false){auto im=std::make_unique<TestImage>();int w=4,h=3,stride=(w*channels+5);im->backing.resize(size_t(stride)*h,-1234);float*data=im->backing.data()+(negative?stride*(h-1):0);auto p=H(im->props);setString(p,kOfxImageEffectPropPixelDepth,0,kOfxBitDepthFloat);setString(p,kOfxImageEffectPropComponents,0,channels==3?kOfxImageComponentRGB:kOfxImageComponentRGBA);setString(p,kOfxImageEffectPropPreMultiplication,0,kOfxImageUnPreMultiplied);setDouble(p,kOfxImagePropPixelAspectRatio,0,1.);setDouble(p,kOfxImageEffectPropRenderScale,0,1.);setDouble(p,kOfxImageEffectPropRenderScale,1,1.);setString(p,kOfxImagePropField,0,kOfxImageFieldNone);int b[]={-7,11,-3,14};setIntN(p,kOfxImagePropBounds,4,b);setIntN(p,kOfxImagePropRegionOfDefinition,4,b);setInt(p,kOfxImagePropRowBytes,0,stride*4*(negative?-1:1));setPointer(p,kOfxImagePropData,0,data);for(int y=0;y<h;++y)for(int x=0;x<w;++x)for(int c=0;c<channels;++c)data[(negative?-1:1)*y*stride+x*channels+c]=output?-999.f:c==3?(x+.25f):(f-12.f)*.125f+y*.25f+x*.5f+c*.0625f;return im;}
void verify(bool okay,const char*m){if(!okay){std::cerr<<"FAIL: "<<m<<"\n";std::exit(1);}}
void configureSuites(){ts.getTime=timeCursor;ts.getTimeBounds=timeBounds;ms.message=message;ps.propSetInt=setInt;ps.propGetInt=getInt;ps.propSetDouble=setDouble;ps.propGetDouble=getDouble;ps.propSetString=setString;ps.propGetString=getString;ps.propSetPointer=setPointer;ps.propGetPointer=getPointer;ps.propSetIntN=setIntN;ps.propGetIntN=getIntN;ps.propSetDoubleN=setDoubleN;ps.propGetDoubleN=getDoubleN;pas.paramDefine=defineParameter;pas.paramGetHandle=parameterHandle;pas.paramGetValueAtTime=value;es.getPropertySet=effectProps;es.getParamSet=paramSet;es.clipDefine=defineClip;es.clipGetHandle=clipHandle;es.clipGetPropertySet=clipProps;es.clipGetImage=getImage;es.clipReleaseImage=releaseImage;es.clipGetRegionOfDefinition=rod;es.abort=aborted;}
uint64_t receiptInteger(const fs::path&path,const std::string&key){std::ifstream f(path);std::string s((std::istreambuf_iterator<char>(f)),{});auto at=s.find("\""+key+"\":");verify(at!=std::string::npos,"transport receipt field");return std::stoull(s.substr(at+key.size()+3));}
bool childExists(uint64_t pid,uint64_t creation=0){
#ifdef _WIN32
 auto handle=OpenProcess(SYNCHRONIZE|PROCESS_QUERY_LIMITED_INFORMATION,FALSE,DWORD(pid));if(!handle)return false;if(creation){FILETIME c{},x{},k{},u{};if(!GetProcessTimes(handle,&c,&x,&k,&u)){CloseHandle(handle);return false;}auto actual=(uint64_t(c.dwHighDateTime)<<32|c.dwLowDateTime)+504911232000000000ULL;if(actual!=creation){CloseHandle(handle);return false;}}bool alive=WaitForSingleObject(handle,0)==WAIT_TIMEOUT;CloseHandle(handle);return alive;
#else
 return kill(pid_t(pid),0)==0||errno==EPERM;
#endif
}
void persistentContract(OfxPlugin*plugin,const fs::path&audit,bool parentDeath=false,bool idleFailure=false){
 environment("FABIOCOLOR_DEFLICKER_WORKER_SCRIPT","");auto control=audit/"mock-control.txt";environment("FCD_MOCK_CONTROL",control.u8string());auto mode=[&](const char*v){std::ofstream(control)<<v;};mode("ok");
 Effect e;e.output.output=true;auto handle=reinterpret_cast<OfxImageEffectHandle>(&e);Properties in,out;auto ip=H(in);
 setString(ip,kOfxImageEffectPropContext,0,kOfxImageEffectContextFilter);verify(plugin->mainEntry(kOfxActionDescribe,handle,nullptr,nullptr)==0,"persistent describe");verify(plugin->mainEntry(kOfxImageEffectActionDescribeInContext,handle,ip,nullptr)==0,"persistent context");verify(plugin->mainEntry(kOfxActionCreateInstance,handle,nullptr,nullptr)==0,"persistent create");
 setDouble(H(e.source.props),kOfxImageEffectPropFrameRate,0,25.);double range[]={10,20};setDoubleN(H(e.source.props),kOfxImageEffectPropFrameRange,2,range);for(int f=10;f<=20;++f){e.source.images[f]=image(f,4,true);e.output.images[f]=image(f,4,false,true);}setString(ip,kOfxImageEffectPropFieldToRender,0,kOfxImageFieldNone);double scale[]={1.,1.};setDoubleN(ip,kOfxImageEffectPropRenderScale,2,scale);int bounds[]={-7,11,-3,14};setIntN(ip,kOfxImageEffectPropRenderWindow,4,bounds);
 std::vector<uint64_t> pids;
 auto renderFrame=[&](int t,bool success){
  std::vector<fs::path> before;for(auto&p:fs::directory_iterator(audit))if(p.is_directory())before.push_back(p.path());auto saved=e.output.images[t]->backing;setDouble(ip,kOfxPropTime,0,t);
  auto status=plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr);verify((status==0)==success,"persistent success/failure result");fs::path request;
  for(auto&p:fs::directory_iterator(audit))if(p.is_directory()&&std::find(before.begin(),before.end(),p.path())==before.end()){verify(request.empty(),"one workspace per render");request=p.path();}
  verify(!request.empty(),"persistent workspace created");
  if(success){
   auto pid=receiptInteger(request/"worker-transport.json","session_pid");auto created=receiptInteger(request/"worker-transport.json","session_creation_ticks");
#ifdef _WIN32
   verify(created>504911232000000000ULL&&childExists(pid,created),"compiled exact owned HANDLE creation identity matches live process");
#else
   verify(created==0,"POSIX creation identity explicitly zero");
#endif
   pids.push_back(pid);
   Image source(reinterpret_cast<OfxImageClipHandle>(&e.source),t),first(reinterpret_cast<OfxImageClipHandle>(&e.source),std::max(10,t-5)),result(reinterpret_cast<OfxImageClipHandle>(&e.output),t);
   for(int y=0;y<3;++y)for(int x=0;x<4;++x)for(int c=0;c<4;++c){float a,b,v;std::memcpy(&a,source.row(y)+(x*4+c)*4,4);std::memcpy(&b,first.row(y)+(x*4+c)*4,4);std::memcpy(&v,result.row(y)+(x*4+c)*4,4);verify(v==(c==3?a:a+.25f*b),"persistent nonidentity exact pixels/alpha");}
  }else verify(saved==e.output.images[t]->backing,"persistent failure cannot publish pixels");
  return request;
 };
 auto a=renderFrame(10,true);if(parentDeath){std::ofstream(audit/"parent-death-child-pid.txt")<<pids.back();std::this_thread::sleep_for(std::chrono::seconds(60));std::_Exit(7);}
 if(idleFailure){
  mode("ignore_quit");verify(plugin->mainEntry(kOfxImageEffectActionEndSequenceRender,handle,nullptr,nullptr)==0,"idle shutdown deferred");
  auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(13);while(childExists(pids.back())&&std::chrono::steady_clock::now()<deadline)std::this_thread::sleep_for(std::chrono::milliseconds(20));
  verify(!childExists(pids.back()),"stalled idle child terminated");auto unchanged=e.output.images[15]->backing;setDouble(ip,kOfxPropTime,0,15);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0&&unchanged==e.output.images[15]->backing,"idle cleanup failure rejects new output without pixels");
  verify(plugin->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr)!=0,"idle shutdown failure remains visible");
  std::ofstream(audit/"idle-failure-report.json")<<"{\"state\":\"idle_shutdown_failure_fail_closed\",\"all_owned_children_exited\":true,\"GPU_used\":false}\n";
  return;
 }
 auto callbackCycle=[&](){
  verify(plugin->mainEntry(kOfxImageEffectActionEndSequenceRender,handle,nullptr,nullptr)==0&&childExists(pids.back()),"per-frame EndSequence defers owned close");
  Effect transient;Properties transientIn;auto th=reinterpret_cast<OfxImageEffectHandle>(&transient);auto tip=H(transientIn);setString(tip,kOfxImageEffectPropContext,0,kOfxImageEffectContextFilter);
  verify(plugin->mainEntry(kOfxActionDescribe,th,nullptr,nullptr)==0&&plugin->mainEntry(kOfxImageEffectActionDescribeInContext,th,tip,nullptr)==0&&plugin->mainEntry(kOfxActionCreateInstance,th,nullptr,nullptr)==0,"transient unrelated instance create");
  verify(plugin->mainEntry(kOfxActionDestroyInstance,th,nullptr,nullptr)==0&&childExists(pids.back()),"unrelated Destroy defers one shared owned worker");
 };
 callbackCycle();auto b=renderFrame(15,true);callbackCycle();auto c=renderFrame(20,true);
 verify(pids[0]==pids[1]&&pids[1]==pids[2],"three frames reuse one persistent process");verify(receiptInteger(a/"worker-transport.json","worker_request_sequence")==1&&receiptInteger(c/"worker-transport.json","worker_request_sequence")==3,"request sequence monotonic");
 // Two normal-module instances share one child, with serialized GPU/host access and fresh per-request context.
 Effect second;second.output.output=true;Properties secondIn;auto secondHandle=reinterpret_cast<OfxImageEffectHandle>(&second);auto sip=H(secondIn);setString(sip,kOfxImageEffectPropContext,0,kOfxImageEffectContextFilter);
 verify(plugin->mainEntry(kOfxActionDescribe,secondHandle,nullptr,nullptr)==0&&plugin->mainEntry(kOfxImageEffectActionDescribeInContext,secondHandle,sip,nullptr)==0&&plugin->mainEntry(kOfxActionCreateInstance,secondHandle,nullptr,nullptr)==0,"second persistent instance");
 setDouble(H(second.source.props),kOfxImageEffectPropFrameRate,0,25.);double secondRange[]={100,110};setDoubleN(H(second.source.props),kOfxImageEffectPropFrameRange,2,secondRange);for(int f=100;f<=110;++f)second.source.images[f]=image(f,3,false);second.output.images[105]=image(105,3,true,true);
 second.parameters["movement"].props.ints[kOfxParamPropDefault][0]=2;second.parameters["texture_recovery"].props.ints[kOfxParamPropDefault][0]=0;second.parameters["texture_scale"].props.ints[kOfxParamPropDefault][0]=1;second.parameters["brightness_tolerance"].props.doubles[kOfxParamPropDefault][0]=42.;setDouble(sip,kOfxPropTime,0,105);setString(sip,kOfxImageEffectPropFieldToRender,0,kOfxImageFieldNone);setDoubleN(sip,kOfxImageEffectPropRenderScale,2,scale);setIntN(sip,kOfxImageEffectPropRenderWindow,4,bounds);
 mode("concurrent");setDouble(ip,kOfxPropTime,0,15);int firstStatus=-1,secondStatus=-1;std::thread firstThread([&](){firstStatus=plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr);});std::thread secondThread([&](){secondStatus=plugin->mainEntry(kOfxImageEffectActionRender,secondHandle,sip,nullptr);});firstThread.join();secondThread.join();verify(firstStatus==0&&secondStatus==0,"simultaneous persistent instances serialized");mode("ok");
 {Image center(reinterpret_cast<OfxImageClipHandle>(&second.source),105),first(reinterpret_cast<OfxImageClipHandle>(&second.source),100),outImage(reinterpret_cast<OfxImageClipHandle>(&second.output),105);for(int y=0;y<3;++y)for(int x=0;x<4;++x)for(int channel=0;channel<3;++channel){float a,b,v;std::memcpy(&a,center.row(y)+(x*3+channel)*4,4);std::memcpy(&b,first.row(y)+(x*3+channel)*4,4);std::memcpy(&v,outImage.row(y)+(x*3+channel)*4,4);verify(v==a+.25f*b,"no persistent cross-instance contamination");}}
 verify(plugin->mainEntry(kOfxActionDestroyInstance,secondHandle,nullptr,nullptr)==0&&childExists(pids[0]),"destroy of either instance defers shared child");
 slowImageOnce=true;renderFrame(15,true);verify(pids.back()==pids[0],"idle expiry cannot close while source packing holds render lock");
 auto idlePID=pids.back();verify(plugin->mainEntry(kOfxImageEffectActionEndSequenceRender,handle,nullptr,nullptr)==0&&childExists(idlePID),"endSequence grace retains live child");
 auto idleDeadline=std::chrono::steady_clock::now()+std::chrono::seconds(8);while(childExists(idlePID)&&std::chrono::steady_clock::now()<idleDeadline)std::this_thread::sleep_for(std::chrono::milliseconds(20));
 verify(!childExists(idlePID),"idle deadline closes and reaps child without another callback");renderFrame(15,true);verify(pids.back()!=idlePID,"post-expiry sequence starts fresh PID");
 auto prior=pids.back();environment("FABIOCOLOR_DEFLICKER_AUDIT_DIR",(audit/"other").u8string());fs::create_directory(audit/"other");
 setDouble(ip,kOfxPropTime,0,15);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0&&!childExists(prior),"changed audit config closes old PID before restart");
 environment("FABIOCOLOR_DEFLICKER_AUDIT_DIR",audit.u8string());mode("ok");renderFrame(15,true);
 for(auto failure:{"reply_nonce","nonce","fail","crash","partial_reply","oversized_reply","wait"}){
  auto active=pids.back();mode(failure);abortEnabled=std::string(failure)=="wait";abortCount=0;renderFrame(15,false);abortEnabled=false;verify(!childExists(active),"failed or aborted child killed and reaped");mode("ok");renderFrame(15,true);verify(pids.back()!=active,"failure never reused suspect child");
 }
 verify(plugin->mainEntry(kOfxImageEffectActionEndSequenceRender,handle,nullptr,nullptr)==0&&childExists(pids.back()),"EndSequence defers before invalid output");mode("nonce");renderFrame(15,false);mode("bad_ready");renderFrame(15,false);mode("ready_wait");abortEnabled=true;abortCount=0;renderFrame(15,false);abortEnabled=false;mode("ok");renderFrame(15,true);
 auto active=pids.back();verify(plugin->mainEntry(kOfxActionDestroyInstance,handle,nullptr,nullptr)==0&&childExists(active),"Destroy keeps bounded idle worker");verify(acquired==released,"persistent images released");
 mode("ok");verify(plugin->mainEntry(kOfxActionCreateInstance,handle,nullptr,nullptr)==0,"instance before unload");renderFrame(15,true);verify(pids.back()==active,"recreated instance reuses within grace");auto unloadPID=pids.back();verify(plugin->mainEntry(kOfxActionUnload,nullptr,nullptr,nullptr)==0&&!childExists(unloadPID),"Unload closes the shared worker even without EndSequence");verify(plugin->mainEntry(kOfxActionDestroyInstance,handle,nullptr,nullptr)==0,"destroy after unload");
 // Test the same owned pipe receive deadline without waiting for the 30-minute production limit.
 mode("ready_wait");fcd::WorkerProcess timeout;timeout.start({env("FABIOCOLOR_DEFLICKER_PYTHON"),"-I","-m","fabiocolor_deflicker.ofx_worker","--serve"},audit/"timeout-session.log");auto timeoutPID=timeout.pid();bool rejected=false;try{timeout.receive(std::chrono::steady_clock::now()+std::chrono::milliseconds(60),[](){return false;});}catch(const std::exception&){rejected=true;}verify(rejected,"bounded readiness timeout");timeout.terminate();verify(!childExists(timeoutPID),"timed out owned process reaped");
 mode("ready_wait");fcd::WorkerProcess noReader;noReader.start({env("FABIOCOLOR_DEFLICKER_PYTHON"),"-I","-m","fabiocolor_deflicker.ofx_worker","--serve"},audit/"no-reader-session.log");auto noReaderPID=noReader.pid();std::string bounded(32767,'x');bounded+='\n';auto start=std::chrono::steady_clock::now();try{noReader.send(bounded,start+std::chrono::seconds(1),[](){return false;});}catch(const std::exception&){}bool duplicate=false;try{noReader.send(bounded,start+std::chrono::seconds(1),[](){return false;});}catch(const std::exception&){duplicate=true;}verify(duplicate&&std::chrono::steady_clock::now()-start<std::chrono::seconds(2),"nonreading child cannot saturate repeated-send control pipe");verify(noReader.terminate()&&!childExists(noReaderPID),"nonreading child termination verified");
 std::ofstream report(audit/"persistent-host-report.json");report<<"{\"state\":\"CPU_persistent_transport_contract_passed\",\"initial_reuse_pid\":"<<pids[0]<<",\"initial_reuse_creation_ticks\":"<<receiptInteger(a/"worker-transport.json","session_creation_ticks")<<",\"idle_grace_seconds\":5,\"per_frame_callbacks_reuse\":true,\"idle_expiry_verified\":true,\"packing_guard_verified\":true,\"pids\":[";for(size_t j=0;j<pids.size();++j){if(j)report<<',';report<<pids[j];}report<<"],\"all_owned_children_exited\":true,\"all_images_released\":true,\"GPU_used\":false}\n";
 std::cout<<"PASS: persistent PID reuse, per-frame context/pixels, config restart, EndSequence/Destroy, nonce/output/error/crash/partial/oversize/abort/timeout, exact alpha and cleanup\n";
}
// Negotiation can expose provisional clip formats. A Filter must leave format
// mapping to the host, and must not fetch pixels or start a worker here.
void preferenceContract(OfxPlugin*plugin,const fs::path&audit){
 Effect e;auto handle=reinterpret_cast<OfxImageEffectHandle>(&e);Properties in;auto ip=H(in);
 setString(ip,kOfxImageEffectPropContext,0,kOfxImageEffectContextFilter);
 verify(plugin->mainEntry(kOfxActionDescribe,handle,nullptr,nullptr)==0,"preference describe");
 verify(e.props.ints[kOfxImageEffectPropSupportsMultipleClipDepths]==std::vector<int>{0},"common clip depths explicitly declared");
 verify(e.props.strings[kOfxImageEffectPropSupportedPixelDepths]==std::vector<std::string>{kOfxBitDepthFloat,kOfxBitDepthHalf,kOfxBitDepthShort},"Float and unsigned Short supported depths advertised");
 verify(plugin->mainEntry(kOfxImageEffectActionDescribeInContext,handle,ip,nullptr)==0,"preference context");
 verify(plugin->mainEntry(kOfxActionCreateInstance,handle,nullptr,nullptr)==0,"preference create with null action arguments");
 const int before=acquired;const auto previousMessage=lastHostMessage;
 for(const char*components:{"",kOfxImageComponentNone,kOfxImageComponentAlpha,kOfxImageComponentRGB,kOfxImageComponentRGBA}){
  if(*components)setString(H(e.source.props),kOfxImageEffectPropComponents,0,components);else e.source.props.strings.erase(kOfxImageEffectPropComponents);
  Properties preferences;setString(H(preferences),"OfxImageClipPropDepth_Output",0,kOfxBitDepthFloat);setString(H(preferences),"OfxImageClipPropComponents_Output",0,kOfxImageComponentRGBA);
  auto defaults=preferences.strings;strictPreferences=H(preferences);
  verify(plugin->mainEntry(kOfxImageEffectActionGetClipPreferences,handle,nullptr,strictPreferences)==0,"provisional components do not fail preference negotiation");
  strictPreferences=nullptr;
  verify(preferences.strings==defaults&&forbiddenPreferenceWrites==0,"Filter leaves host clip depth/components untouched");
  verify(preferences.ints[kOfxImageEffectFrameVarying]==std::vector<int>{1},"temporal output marked frame varying");
 }
 verify(acquired==before&&lastHostMessage==previousMessage,"preferences neither fetch images nor report premature format errors");
 verify(fs::is_empty(audit),"preferences create no worker workspace");
 verify(plugin->mainEntry(kOfxActionDestroyInstance,handle,nullptr,nullptr)==0,"preference destroy without render");
 verify(e.props.pointers[kOfxPropInstanceData]==std::vector<void*>{nullptr},"instance cleared after preference-only lifecycle");
}
int main(int argc,char**argv){verify(argc==4||argc==5||argc==6,"python worker audit [compiled-library] [--persistent-contract] arguments");environment("FABIOCOLOR_DEFLICKER_PYTHON",argv[1]);environment("FABIOCOLOR_DEFLICKER_WORKER_SCRIPT",argv[2]);environment("FABIOCOLOR_DEFLICKER_AUDIT_DIR",argv[3]);environment("FABIOCOLOR_DEFLICKER_DEVICE",env("FCD_TEST_CUDA_PROFILE")=="1"?"cuda":"mps");configureSuites();
 Properties hp;setInt(H(hp),kOfxImageEffectPropTemporalClipAccess,0,1);OfxHost hostAPI{H(hp),fetch};auto plugin=OfxGetPlugin(0);
 if(argc>=5){
#ifdef _WIN32
 auto library=LoadLibraryW(fs::path(argv[4]).c_str());verify(library!=nullptr,"load compiled plugin");auto getPlugin=reinterpret_cast<OfxPlugin*(*)(int)>(GetProcAddress(library,"OfxGetPlugin"));
#else
 auto library=dlopen(argv[4],RTLD_NOW|RTLD_LOCAL);verify(library!=nullptr,"load compiled plugin");auto getPlugin=reinterpret_cast<OfxPlugin*(*)(int)>(dlsym(library,"OfxGetPlugin"));
#endif
 verify(getPlugin!=nullptr,"compiled export");plugin=getPlugin(0);fx=&es;prop=&ps;params=&pas;
 }
 plugin->setHost(&hostAPI);verify(plugin->mainEntry(kOfxActionLoad,nullptr,nullptr,nullptr)==0,"load");
 if(argc==6){auto flag=std::string(argv[5]);verify(flag=="--persistent-contract"||flag=="--parent-death-contract"||flag=="--idle-failure-contract","persistent contract selector");persistentContract(plugin,fs::u8path(argv[3]),flag=="--parent-death-contract",flag=="--idle-failure-contract");return 0;}
 preferenceContract(plugin,fs::u8path(argv[3]));
 for(int channels:{3,4})for(bool negative:{false,true}){
 Effect e;e.output.output=true;auto handle=reinterpret_cast<OfxImageEffectHandle>(&e);Properties in,out;auto ip=H(in),op=H(out);setString(ip,kOfxImageEffectPropContext,0,kOfxImageEffectContextFilter);verify(plugin->mainEntry(kOfxActionDescribe,handle,nullptr,nullptr)==0,"describe");verify(plugin->mainEntry(kOfxImageEffectActionDescribeInContext,handle,ip,nullptr)==0,"context");verify(plugin->mainEntry(kOfxActionCreateInstance,handle,nullptr,nullptr)==0,"create");setDouble(H(e.source.props),kOfxImageEffectPropFrameRate,0,25.);setString(ip,kOfxImageEffectPropFieldToRender,0,kOfxImageFieldNone);double range[]={10,20};setDoubleN(H(e.source.props),kOfxImageEffectPropFrameRange,2,range);for(int f=10;f<=20;++f){e.source.images[f]=image(f,channels,negative);e.output.images[f]=image(f,channels,!negative,true);}double scale[]={1.,1.};setDoubleN(ip,kOfxImageEffectPropRenderScale,2,scale);int bounds[]={-7,11,-3,14};setIntN(ip,kOfxImageEffectPropRenderWindow,4,bounds);
 // Preference deferral must not weaken admission of actual rendered images.
 setDouble(ip,kOfxPropTime,0,15);auto beforeFormatFailure=e.output.images[15]->backing;
 auto source15=H(e.source.images[15]->props);
 setString(source15,kOfxImageEffectPropPixelDepth,0,kOfxBitDepthHalf);
 verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"actual HALF image still rejected");
 setString(source15,kOfxImageEffectPropPixelDepth,0,kOfxBitDepthFloat);
 setString(source15,kOfxImageEffectPropComponents,0,kOfxImageComponentAlpha);
 verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"actual Alpha-only image still rejected");
 setString(source15,kOfxImageEffectPropComponents,0,channels==3?kOfxImageComponentRGB:kOfxImageComponentRGBA);
 verify(e.output.images[15]->backing==beforeFormatFailure&&acquired==released,"invalid actual formats publish no pixels and release images");
 for(int t:{10,15,20}){setDouble(ip,kOfxPropTime,0,t);verify(plugin->mainEntry(kOfxImageEffectActionGetFramesNeeded,handle,ip,op)==0,"frames needed");verify(out.doubles["OfxImageClipPropFrameRange_Source"]==std::vector<double>({double(std::max(10,t-5)),double(std::min(20,t+5))}),"bounded handles");environment("FCD_MOCK_MODE","ok");fetched.clear();verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0,"render");Image source(reinterpret_cast<OfxImageClipHandle>(&e.source),t),first(reinterpret_cast<OfxImageClipHandle>(&e.source),std::max(10,t-5)),result(reinterpret_cast<OfxImageClipHandle>(&e.output),t);for(int y=0;y<3;++y)for(int x=0;x<4;++x)for(int c=0;c<channels;++c){float a,b,v;std::memcpy(&a,source.row(y)+(x*channels+c)*4,4);std::memcpy(&b,first.row(y)+(x*channels+c)*4,4);std::memcpy(&v,result.row(y)+(x*channels+c)*4,4);verify(v==(c==3?a:a+.25f*b),"exact signed pixels / alpha / row orientation");}}
 for(auto& item:e.output.images){int stride=4*channels+5;for(int y=0;y<3;++y)for(int j=4*channels;j<stride;++j)verify(item.second->backing[size_t(y)*stride+j]==-1234.f,"output padding canary");}
 setDouble(ip,kOfxPropTime,0,15);auto saved=e.output.images[15]->backing;verify(e.parameters["texture_scale"].props.ints[kOfxParamPropDefault][0]==0,"legacy defaults off");verify(e.parameters["texture_scale"].props.ints[kOfxParamPropAnimates][0]==0,"legacy nonanimated");e.parameters["texture_scale"].props.ints[kOfxParamPropDefault][0]=2;verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"invalid legacy Boolean rejected");verify(saved==e.output.images[15]->backing,"invalid legacy cannot publish");e.parameters["texture_scale"].props.ints[kOfxParamPropDefault][0]=0;missing=12;verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"missing inrange fails");missing=-999;verify(saved==e.output.images[15]->backing,"missing frame cannot publish");for(auto mode:{"fail","nonce","wait"}){environment("FCD_MOCK_MODE",mode);abortEnabled=std::string(mode)=="wait";abortCount=0;verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"failed/mismatched/aborted worker fails");abortEnabled=false;verify(saved==e.output.images[15]->backing,"failed worker cannot publish");}if(channels==4){environment("FCD_MOCK_MODE","ok");auto& neighbor=*e.source.images[12];setString(H(neighbor.props),kOfxImageEffectPropPreMultiplication,0,kOfxImagePreMultiplied);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0,"nonopaque premult neighbor processed as delivered");setString(H(neighbor.props),kOfxImageEffectPropPreMultiplication,0,kOfxImageUnPreMultiplied);}
 setDouble(ip,kOfxPropTime,0,15.5);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"fractional time rejected");setDouble(ip,kOfxPropTime,0,15);
 // Raw action diagnostics never weaken the field gate or create a workspace.
 auto workspaceCount=[&](){return std::distance(fs::directory_iterator(fs::u8path(argv[3])),fs::directory_iterator{});};
 auto beforeFieldWorkspaces=workspaceCount();auto beforeFieldImages=acquired;
 for(auto field:{kOfxImageFieldLower,kOfxImageFieldUpper,kOfxImageFieldBoth,"OfxImageFieldNone",""}){
  setString(ip,kOfxImageEffectPropFieldToRender,0,field);lastRenderActionMessage.clear();
  verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"field/unknown action rejected");
  verify(lastRenderActionMessage.find(std::string(kOfxImageEffectPropFieldToRender)+"="+field+" status=0")!=std::string::npos,"raw field token and status logged without aliases");
  verify(lastRenderActionMessage.find("action=OfxImageEffectActionRender")!=std::string::npos&&lastRenderActionMessage.find("action_time=15 status=0")!=std::string::npos,"action and unmodified time logged");
  verify(lastRenderActionMessage.find("render_window=[-7,11,-3,14] status=0")!=std::string::npos&&lastRenderActionMessage.find("render_scale[0]=1 status=0")!=std::string::npos&&lastRenderActionMessage.find("render_scale[1]=1 status=0")!=std::string::npos,"raw window and both scale components logged");
 }
 in.strings.erase(kOfxImageEffectPropFieldToRender);lastRenderActionMessage.clear();
 verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"missing action field rejected");
 verify(lastRenderActionMessage.find(std::string(kOfxImageEffectPropFieldToRender)+"=<absent> status="+std::to_string(kOfxStatErrUnknown))!=std::string::npos,"absent token distinguished from empty token");
 verify(workspaceCount()==beforeFieldWorkspaces&&acquired==beforeFieldImages&&acquired==released&&saved==e.output.images[15]->backing,"unsupported fields never fetch images or publish");
 // Both is admitted for progressive clips on any host; the inclusive-window
 // exception requires the exact observed Dustbuster host.
 setString(ip,kOfxImageEffectPropFieldToRender,0,kOfxImageFieldBoth);
 setString(H(hp),kOfxPropName,0,"Dustbuster");setString(H(hp),kOfxPropLabel,0,"Dustbuster");setString(H(hp),kOfxPropVersionLabel,0,"15.0");int dustVersion[]={15,0,154};setIntN(H(hp),kOfxPropVersion,3,dustVersion);
 setString(H(e.source.props),kOfxImageClipPropFieldOrder,0,kOfxImageFieldNone);setString(H(e.output.props),kOfxImageClipPropFieldOrder,0,kOfxImageFieldNone);
 environment("FCD_MOCK_MODE","ok");progressiveBothMessage.clear();
 verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0,"exact progressive Dustbuster Both exception succeeds");
 verify(progressiveBothMessage.find("version=15.0.154")!=std::string::npos,"accepted quirk explicitly logged");auto progressiveSaved=e.output.images[15]->backing;
 int inclusiveBounds[]={-7,11,-4,13};setIntN(ip,kOfxImageEffectPropRenderWindow,4,inclusiveBounds);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0,"exact Dustbuster Both inclusive full-window succeeds");verify(e.output.images[15]->backing==progressiveSaved,"inclusive convention writes identical full image");int ordinaryBounds[]={-7,11,-3,14};setIntN(ip,kOfxImageEffectPropRenderWindow,4,ordinaryBounds);
 for(auto key:{kOfxPropName,kOfxPropLabel,kOfxPropVersionLabel}){auto old=hp.strings[key][0];setString(H(hp),key,0,"other");verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0,"other host progressive Both full window succeeds");verify(e.output.images[15]->backing==progressiveSaved,"other host Both writes identical full image");setIntN(ip,kOfxImageEffectPropRenderWindow,4,inclusiveBounds);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"wrong host string rejects inclusive window");setIntN(ip,kOfxImageEffectPropRenderWindow,4,ordinaryBounds);setString(H(hp),key,0,old.c_str());}
 setIntN(ip,kOfxImageEffectPropRenderWindow,4,inclusiveBounds);
 for(int index=0;index<3;++index){int old=hp.ints[kOfxPropVersion][index];setInt(H(hp),kOfxPropVersion,index,old+1);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"wrong host version rejects inclusive window");setInt(H(hp),kOfxPropVersion,index,old);}
 hp.ints.erase(kOfxPropVersion);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"missing host version rejects inclusive window");setIntN(H(hp),kOfxPropVersion,3,dustVersion);setIntN(ip,kOfxImageEffectPropRenderWindow,4,ordinaryBounds);
 for(auto cp:{H(e.source.props),H(e.output.props)}){
  for(auto field:{kOfxImageFieldLower,kOfxImageFieldUpper,kOfxImageFieldBoth,""}){setString(cp,kOfxImageClipPropFieldOrder,0,field);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"nonprogressive clip rejects Both");}
  P(cp).strings.erase(kOfxImageClipPropFieldOrder);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"absent clip field rejects Both");setString(cp,kOfxImageClipPropFieldOrder,0,kOfxImageFieldNone);
 }
 setDouble(ip,kOfxPropTime,0,15.5);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"Both fractional time rejected");setDouble(ip,kOfxPropTime,0,15);
 for(auto im:{H(e.source.images[15]->props),H(e.output.images[15]->props)}){setString(im,kOfxImagePropField,0,kOfxImageFieldBoth);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"Both exception never accepts interlaced image");setString(im,kOfxImagePropField,0,kOfxImageFieldNone);}
 int partialBounds[]={-7,11,-5,12};setIntN(ip,kOfxImageEffectPropRenderWindow,4,partialBounds);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"Both exception rejects upper endpoints minus two");int fullBounds[]={-7,11,-3,14};setIntN(ip,kOfxImageEffectPropRenderWindow,4,fullBounds);

 int offsetBounds[]={-6,11,-4,13};setIntN(ip,kOfxImageEffectPropRenderWindow,4,offsetBounds);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"offset inclusive window rejected");setIntN(ip,kOfxImageEffectPropRenderWindow,4,fullBounds);
 // A partial source (DustBuster+ region of interest) is processed as the picture;
 // a region output inside a whole-frame window (the same host) renders the region.
 setIntN(H(e.source.images[15]->props),kOfxImagePropBounds,4,offsetBounds);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0,"partial source image processed as the region");setIntN(H(e.source.images[15]->props),kOfxImagePropBounds,4,fullBounds);
 {auto&o=e.output.images[15]->backing;const int ch=e.output.images[15]->props.strings[kOfxImageEffectPropComponents][0]==kOfxImageComponentRGB?3:4,stride=4*ch+5;int zeros=0;for(int y=0;y<3;++y)for(int x=0;x<4*ch;++x)zeros+=o[size_t(y)*stride+x]==0.f;verify(zeros>=(12-2*2)*ch,"output outside the region is transparent black");o=progressiveSaved;}
 setIntN(H(e.output.images[15]->props),kOfxImagePropBounds,4,offsetBounds);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0,"region output inside a whole-frame window renders the region");e.output.images[15]->backing=progressiveSaved;
 int innerWindow[]={-6,11,-5,13};setIntN(ip,kOfxImageEffectPropRenderWindow,4,innerWindow);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"region output with a smaller window rejected");setIntN(ip,kOfxImageEffectPropRenderWindow,4,fullBounds);setIntN(H(e.output.images[15]->props),kOfxImagePropBounds,4,fullBounds);
 setString(ip,kOfxImageEffectPropFieldToRender,0,kOfxImageFieldNone);setIntN(ip,kOfxImageEffectPropRenderWindow,4,inclusiveBounds);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"ordinary None action cannot use inclusive exception");setString(ip,kOfxImageEffectPropFieldToRender,0,kOfxImageFieldBoth);setIntN(ip,kOfxImageEffectPropRenderWindow,4,fullBounds);
 verify(acquired==released&&progressiveSaved==e.output.images[15]->backing,"hostile Both cases release handles and preserve pixels");hp.strings.clear();hp.ints.erase(kOfxPropVersion);
 setString(ip,kOfxImageEffectPropFieldToRender,0,kOfxImageFieldNone);
 environment("FCD_MOCK_MODE","ok");
 // Mapped/absent-source cadence and explicit instance-project provenance.
 setDouble(H(e.props),kOfxImageEffectPropFrameRate,0,25.);
 e.source.props.doubles.erase(kOfxImageEffectPropFrameRate);
 verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0,"documented instance project cadence used only when source properties absent");
 setDouble(H(e.source.props),kOfxImageEffectPropFrameRate,0,0.);
 verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"invalid present mapped cadence must not fall back to project");
 e.source.props.doubles.erase(kOfxImageEffectPropFrameRate);setDouble(H(e.source.props),kOfxImageEffectPropUnmappedFrameRate,0,0.);
 verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"invalid present unmapped cadence must not fall back to project");
 e.source.props.doubles.erase(kOfxImageEffectPropUnmappedFrameRate);setDouble(H(e.source.props),kOfxImageEffectPropFrameRate,0,25.);
 // Explicit source cadence corrects a known host declaration without retiming.
 auto& cadenceParam=e.parameters["source_frame_rate"].props;
 verify(cadenceParam.doubles[kOfxParamPropDefault][0]==0.,"cadence override defaults to host");
 setDouble(H(e.source.props),kOfxImageEffectPropFrameRate,0,24.);
 for(double rate:{25.,29.97,30000./1001.,240.}){
  setDouble(H(cadenceParam),kOfxParamPropDefault,0,rate);
  verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0,"finite explicit cadence accepted");
  verify(lastCadenceMessage.find("explicit_override")!=std::string::npos,"explicit cadence provenance logged");
 }
 for(double rate:{-1.,241.,std::numeric_limits<double>::infinity(),std::numeric_limits<double>::quiet_NaN()}){
  setDouble(H(cadenceParam),kOfxParamPropDefault,0,rate);
  verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"invalid explicit cadence rejected");
 }
 setDouble(H(cadenceParam),kOfxParamPropDefault,0,0.);setDouble(H(e.source.props),kOfxImageEffectPropFrameRate,0,25.);
 // Continuous source intervals select only their contained integer samples.
 for(auto raw:std::vector<std::array<double,2>>{{0.,24.9999},{.25,24.75},{-24.75,-.25},{-24.,0.}}){
  setDoubleN(H(e.source.props),kOfxImageEffectPropFrameRange,2,raw.data());
  const int first=int(std::ceil(raw[0])),last=int(std::floor(raw[1]));
  for(int time:{first,last}){setDouble(ip,kOfxPropTime,0,time);verify(plugin->mainEntry(kOfxImageEffectActionGetFramesNeeded,handle,ip,op)==0,"continuous source interval admitted");// The timeline bounds (0..24 here) are the edit: the window is clamped to them
   // when they overlap the source and contain the frame,.
   int lo=first,hi=last;const int bl=std::max(first,0),bh=std::min(last,24);if(bl<=bh&&time>=bl&&time<=bh){lo=bl;hi=bh;}
   verify(out.doubles["OfxImageClipPropFrameRange_Source"]==std::vector<double>({double(std::max(lo,time-5)),double(std::min(hi,time+5))}),"ceil/floor integer subset clamped to the edit, no endpoint rounding");}
 }
 {const std::array<double,2> shortClip{.25,4.75};setDoubleN(H(e.source.props),kOfxImageEffectPropFrameRange,2,shortClip.data());setDouble(ip,kOfxPropTime,0,1);verify(plugin->mainEntry(kOfxImageEffectActionGetFramesNeeded,handle,ip,op)==0,"short clips are admitted");}
 for(auto raw:std::vector<std::array<double,2>>{{.25,.75},{4.,0.},{0.,std::numeric_limits<double>::infinity()},{std::numeric_limits<double>::quiet_NaN(),24.}}){setDoubleN(H(e.source.props),kOfxImageEffectPropFrameRange,2,raw.data());setDouble(ip,kOfxPropTime,0,1);verify(plugin->mainEntry(kOfxImageEffectActionGetFramesNeeded,handle,ip,op)!=0,"empty reversed or nonfinite interval rejected");}
 setDouble(ip,kOfxPropTime,0,15);
 double sentinel[]={-1e10,1e10};setDoubleN(H(e.source.props),kOfxImageEffectPropFrameRange,2,sentinel);
 verify(plugin->mainEntry(kOfxImageEffectActionGetFramesNeeded,handle,ip,op)!=0,"finite timeline does not replace invalid source range");
 verify(lastHostMessage.find("source_range=[-10000000000,10000000000]")!=std::string::npos&&lastHostMessage.find("timeline_bounds=[0,24]")!=std::string::npos&&lastHostMessage.find("action_time=15")!=std::string::npos,"range diagnostic includes exact source, timeline and action time");
 setDoubleN(H(e.source.props),kOfxImageEffectPropFrameRange,2,range);
 // Reduced render scales (node thumbnails) render the delivered pixels; invalid scales fail.
 setDouble(ip,kOfxImageEffectPropRenderScale,0,.5);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)==0,"reduced render scale renders");
 for(double bad:{0.,1.5,std::numeric_limits<double>::quiet_NaN()}){setDouble(ip,kOfxImageEffectPropRenderScale,0,bad);verify(plugin->mainEntry(kOfxImageEffectActionRender,handle,ip,nullptr)!=0,"invalid render scale rejected");}
 setDouble(ip,kOfxImageEffectPropRenderScale,0,1.);verify(plugin->mainEntry(kOfxActionDestroyInstance,handle,nullptr,nullptr)==0,"destroy");
 }
 verify(acquired==released,"all acquired host images released");std::cout<<"PASS: RGB/RGBA, signed padded strides, origins, endpoint ranges, temporal nonidentity transport, alpha, failed fetch, nonce, worker failure, abort, render scale, image lifetime\n";return 0;
}
