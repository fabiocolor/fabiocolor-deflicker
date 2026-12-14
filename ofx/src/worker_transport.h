// Anonymous-stdio process transport for the optional external worker. No pixels or math here.
#pragma once
#include <cerrno>
#include <functional>
#include <iomanip>
#include "worker_environment.h"
#ifndef _WIN32
#include <poll.h>
#include <pthread.h>
#endif
namespace fcd {
class WorkerProcess {
 using Clock=std::chrono::steady_clock;
#ifdef _WIN32
 HANDLE process_=nullptr,input_=nullptr,output_=nullptr,job_=nullptr;
 DWORD code_=1;bool jobAssigned_=false;
#else
 pid_t process_=-1;
 int input_=-1,output_=-1,status_=0;
#endif
 bool reaped_=false,outstanding_=false,cleanupVerified_=true;
 uint64_t pid_=0,creationTicks_=0;
 std::string buffered_;
 static void verify(bool ok,const char*message){if(!ok)throw std::runtime_error(message);}
#ifdef _WIN32
 static std::wstring quoteArgument(const std::wstring&s){std::wstring o=L"\"";size_t n=0;for(auto c:s){if(c==L'\\'){++n;continue;}if(c==L'\"'){o.append(n*2+1,L'\\');o+=c;}else{o.append(n,L'\\');o+=c;}n=0;}o.append(n*2,L'\\');return o+L"\"";}
 void closePipes(){if(input_){CloseHandle(input_);input_=nullptr;}if(output_){CloseHandle(output_);output_=nullptr;}}
#else
 static void closeFd(int&fd){if(fd>=0){close(fd);fd=-1;}}
 void closePipes(){closeFd(input_);closeFd(output_);}
 // Never change a multithreaded host's global SIGPIPE disposition.
 static ssize_t pipeWrite(int fd,const void*data,size_t bytes){
#ifdef F_SETNOSIGPIPE
  return write(fd,data,bytes);
#else
  sigset_t block,old,pending;sigemptyset(&block);sigaddset(&block,SIGPIPE);pthread_sigmask(SIG_BLOCK,&block,&old);sigpending(&pending);bool previous=sigismember(&pending,SIGPIPE);
  auto n=write(fd,data,bytes);int error=errno;
  if(n<0&&error==EPIPE&&!previous){timespec zero{};sigtimedwait(&block,nullptr,&zero);}
  pthread_sigmask(SIG_SETMASK,&old,nullptr);errno=error;return n;
#endif
 }
#endif
 void checkDeadline(Clock::time_point deadline,const std::function<bool()>&abort){verify(!abort(),"persistent worker aborted");verify(Clock::now()<deadline,"persistent worker timed out");}
public:
 WorkerProcess()=default;WorkerProcess(const WorkerProcess&)=delete;WorkerProcess&operator=(const WorkerProcess&)=delete;
 ~WorkerProcess(){terminate();}
 uint64_t pid()const{return pid_;}
 uint64_t creationTicks()const{return creationTicks_;}
 bool started()const{
#ifdef _WIN32
  return process_!=nullptr;
#else
  return process_>0;
#endif
 }
 bool exited(){
  if(!started()||reaped_)return true;
#ifdef _WIN32
  auto result=WaitForSingleObject(process_,0);verify(result!=WAIT_FAILED,"persistent worker wait failed");if(result==WAIT_OBJECT_0){verify(GetExitCodeProcess(process_,&code_)!=0,"persistent worker exit code failed");reaped_=true;}
#else
  auto result=waitpid(process_,&status_,WNOHANG);if(result<0&&errno==EINTR)return false;verify(result==0||result==process_,"persistent worker wait failed");reaped_=result==process_;
#endif
  return reaped_;
 }
 bool success()const{
#ifdef _WIN32
  return reaped_&&code_==0;
#else
  return reaped_&&WIFEXITED(status_)&&WEXITSTATUS(status_)==0;
#endif
 }
 void start(const std::vector<std::string>&args,const std::filesystem::path&log,const WorkerEnvironment&environment={}){
  verify(cleanupVerified_,"prior persistent child exit unverified");verify(!started()&&!args.empty(),"persistent worker already started");
#ifdef _WIN32
  auto childEnvironment=windowsWorkerEnvironment(environment);
  SECURITY_ATTRIBUTES security{sizeof(SECURITY_ATTRIBUTES),nullptr,TRUE};HANDLE childInput=nullptr,childOutput=nullptr,childError=nullptr;PROCESS_INFORMATION pi{};
  auto clean=[&](){if(childInput){CloseHandle(childInput);childInput=nullptr;}if(childOutput){CloseHandle(childOutput);childOutput=nullptr;}if(childError&&childError!=INVALID_HANDLE_VALUE){CloseHandle(childError);childError=nullptr;}if(pi.hThread){CloseHandle(pi.hThread);pi.hThread=nullptr;}};
  try{
   verify(CreatePipe(&childInput,&input_,&security,65536)&&CreatePipe(&output_,&childOutput,&security,65536),"persistent worker pipes failed");
   verify(SetHandleInformation(input_,HANDLE_FLAG_INHERIT,0)&&SetHandleInformation(output_,HANDLE_FLAG_INHERIT,0),"persistent parent pipe inheritance failed");
   childError=CreateFileW(log.c_str(),GENERIC_WRITE,FILE_SHARE_READ,&security,CREATE_NEW,FILE_ATTRIBUTE_NORMAL,nullptr);verify(childError!=INVALID_HANDLE_VALUE,"persistent session log failed");
   job_=CreateJobObjectW(nullptr,nullptr);verify(job_!=nullptr,"persistent owned job allocation failed");JOBOBJECT_EXTENDED_LIMIT_INFORMATION limits{};limits.BasicLimitInformation.LimitFlags=JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;verify(SetInformationJobObject(job_,JobObjectExtendedLimitInformation,&limits,sizeof(limits))!=0,"persistent kill-on-close job setup failed");
   STARTUPINFOEXW si{};si.StartupInfo.cb=sizeof(si);si.StartupInfo.dwFlags=STARTF_USESTDHANDLES;si.StartupInfo.hStdInput=childInput;si.StartupInfo.hStdOutput=childOutput;si.StartupInfo.hStdError=childError;
   SIZE_T bytes=0;InitializeProcThreadAttributeList(nullptr,1,0,&bytes);std::vector<unsigned char> attributes(bytes);si.lpAttributeList=reinterpret_cast<LPPROC_THREAD_ATTRIBUTE_LIST>(attributes.data());
   verify(InitializeProcThreadAttributeList(si.lpAttributeList,1,0,&bytes)!=0,"persistent handle list allocation failed");
   HANDLE inherited[]={childInput,childOutput,childError};BOOL admitted=UpdateProcThreadAttribute(si.lpAttributeList,0,PROC_THREAD_ATTRIBUTE_HANDLE_LIST,inherited,sizeof(inherited),nullptr,nullptr);
   std::wstring command;for(auto&a:args){if(!command.empty())command+=L' ';command+=quoteArgument(std::filesystem::u8path(a).wstring());}
   BOOL launched=admitted&&CreateProcessW(std::filesystem::u8path(args[0]).c_str(),command.data(),nullptr,nullptr,TRUE,CREATE_NO_WINDOW|EXTENDED_STARTUPINFO_PRESENT|CREATE_SUSPENDED|(childEnvironment.empty()?0:CREATE_UNICODE_ENVIRONMENT),childEnvironment.empty()?nullptr:childEnvironment.data(),nullptr,&si.StartupInfo,&pi);
   DeleteProcThreadAttributeList(si.lpAttributeList);verify(launched,"cannot start persistent GPU worker");
   process_=pi.hProcess;pid_=pi.dwProcessId;
   FILETIME creation{},exit{},kernel{},user{};verify(GetProcessTimes(process_,&creation,&exit,&kernel,&user)!=0,"persistent owned creation identity failed");creationTicks_=(uint64_t(creation.dwHighDateTime)<<32|creation.dwLowDateTime)+504911232000000000ULL;
   BOOL owned=AssignProcessToJobObject(job_,process_);jobAssigned_=owned!=FALSE;DWORD resumed=owned?ResumeThread(pi.hThread):DWORD(-1);verify(owned&&resumed!=DWORD(-1),"persistent owned job assignment or resume failed");clean();
  }catch(...){clean();terminate();throw;}
#else
  verify(environment.empty(),"worker environment overlays are Windows-only");
  int in[2]={-1,-1},out[2]={-1,-1};posix_spawn_file_actions_t actions{};posix_spawnattr_t attributes{};bool initialized=false,attrInitialized=false;
  auto clean=[&](){for(auto&fd:in)closeFd(fd);for(auto&fd:out)closeFd(fd);if(initialized)posix_spawn_file_actions_destroy(&actions);if(attrInitialized)posix_spawnattr_destroy(&attributes);};
  try{
   verify(pipe(in)==0&&pipe(out)==0,"persistent worker pipes failed");for(auto*fd:{&in[0],&in[1],&out[0],&out[1]}){if(*fd<=STDERR_FILENO){int moved=fcntl(*fd,F_DUPFD,3);verify(moved>=3,"persistent stdio descriptor relocation failed");close(*fd);*fd=moved;}verify(fcntl(*fd,F_SETFD,FD_CLOEXEC)==0,"persistent pipe close-on-exec failed");}
   verify(posix_spawn_file_actions_init(&actions)==0,"persistent spawn action allocation failed");initialized=true;
   verify(posix_spawn_file_actions_adddup2(&actions,in[0],STDIN_FILENO)==0&&posix_spawn_file_actions_adddup2(&actions,out[1],STDOUT_FILENO)==0,"persistent stdio actions failed");
   verify(posix_spawn_file_actions_addopen(&actions,STDERR_FILENO,log.c_str(),O_WRONLY|O_CREAT|O_EXCL,0600)==0,"persistent stderr action failed");
   for(int fd:{in[0],in[1],out[0],out[1]})verify(posix_spawn_file_actions_addclose(&actions,fd)==0,"persistent close action failed");
   verify(posix_spawnattr_init(&attributes)==0,"persistent spawn attribute allocation failed");attrInitialized=true;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
   verify(posix_spawnattr_setflags(&attributes,POSIX_SPAWN_CLOEXEC_DEFAULT)==0,"persistent private descriptor inheritance failed");
#endif
   std::vector<char*> argv;for(auto&a:args)argv.push_back(const_cast<char*>(a.c_str()));argv.push_back(nullptr);pid_t child=0;
   verify(posix_spawn(&child,args[0].c_str(),&actions,&attributes,argv.data(),environ)==0,"cannot start persistent GPU worker");process_=child;pid_=uint64_t(child);
   input_=in[1];in[1]=-1;output_=out[0];out[0]=-1;
   verify(fcntl(input_,F_SETFL,O_NONBLOCK)==0&&fcntl(output_,F_SETFL,O_NONBLOCK)==0,"persistent nonblocking pipes failed");
#ifdef F_SETNOSIGPIPE
   verify(fcntl(input_,F_SETNOSIGPIPE,1)==0,"persistent SIGPIPE suppression failed");
#endif
   clean();
  }catch(...){clean();terminate();throw;}
#endif
 }
 void send(const std::string&line,Clock::time_point deadline,const std::function<bool()>&abort){
  verify(!outstanding_,"persistent command already outstanding");
  verify(started()&&line.size()<=32768&&!line.empty()&&line.back()=='\n',"invalid persistent control line");size_t offset=0;outstanding_=true;
  while(offset<line.size()){
   checkDeadline(deadline,abort);verify(!exited(),"persistent worker exited before command");
#ifdef _WIN32
   // A single outstanding <=32KiB command fits the owned 64KiB stdin pipe.
   DWORD written=0;verify(WriteFile(input_,line.data()+offset,DWORD(line.size()-offset),&written,nullptr)&&written,"persistent command write failed");offset+=written;
#else
   auto written=pipeWrite(input_,line.data()+offset,line.size()-offset);
   if(written>0)offset+=size_t(written);else if(written<0&&(errno==EAGAIN||errno==EWOULDBLOCK||errno==EINTR))std::this_thread::sleep_for(std::chrono::milliseconds(10));else throw std::runtime_error("persistent command write failed");
#endif
  }
 }
 std::string receive(Clock::time_point deadline,const std::function<bool()>&abort){
  for(;;){
   checkDeadline(deadline,abort);auto newline=buffered_.find('\n');
   if(newline!=std::string::npos){auto line=buffered_.substr(0,newline+1);buffered_.erase(0,newline+1);verify(line.size()<=32768,"oversized persistent reply");outstanding_=false;return line;}
   verify(buffered_.size()<32768,"unterminated persistent reply too long");char bytes[4096];
#ifdef _WIN32
   DWORD available=0;verify(PeekNamedPipe(output_,nullptr,0,nullptr,&available,nullptr)!=0,"persistent worker stdout closed");if(available){DWORD count=0;verify(ReadFile(output_,bytes,std::min<DWORD>(available,sizeof(bytes)),&count,nullptr)&&count,"persistent reply read failed");buffered_.append(bytes,count);continue;}
#else
   auto count=read(output_,bytes,sizeof(bytes));if(count>0){buffered_.append(bytes,size_t(count));continue;}verify(count!=0,"persistent worker stdout closed");if(errno!=EAGAIN&&errno!=EWOULDBLOCK&&errno!=EINTR)throw std::runtime_error("persistent reply read failed");
#endif
   verify(!exited(),"persistent worker exited without reply");std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
 }
 void finish(std::chrono::milliseconds timeout){
  auto deadline=Clock::now()+timeout;while(!exited()&&Clock::now()<deadline)std::this_thread::sleep_for(std::chrono::milliseconds(10));verify(reaped_&&success(),"persistent worker shutdown exit not successful");release();
 }
 void release(){closePipes();
#ifdef _WIN32
  if(process_){CloseHandle(process_);process_=nullptr;}if(job_){CloseHandle(job_);job_=nullptr;}jobAssigned_=false;
#else
  process_=-1;
#endif
  buffered_.clear();reaped_=false;outstanding_=false;
 }
 bool terminate()noexcept{
  closePipes();bool verified=true;
#ifdef _WIN32
  if(process_){
   auto stopped=WaitForSingleObject(process_,0);
   if(stopped!=WAIT_OBJECT_0){BOOL requested=(jobAssigned_&&job_)?TerminateJobObject(job_,1):TerminateProcess(process_,1);(void)requested;stopped=WaitForSingleObject(process_,5000);}
   if(job_){CloseHandle(job_);job_=nullptr;} // Parent-death/failure cleanup applies only to this owned tree.
   if(stopped!=WAIT_OBJECT_0)stopped=WaitForSingleObject(process_,5000);
   verified=stopped==WAIT_OBJECT_0;CloseHandle(process_);process_=nullptr;
  }else if(job_){CloseHandle(job_);job_=nullptr;}jobAssigned_=false;
#else
  if(process_>0){
   if(!reaped_){kill(process_,SIGTERM);auto deadline=Clock::now()+std::chrono::seconds(1);pid_t done=0;do{done=waitpid(process_,&status_,WNOHANG);if(done==process_||(done<0&&errno==ECHILD))break;std::this_thread::sleep_for(std::chrono::milliseconds(10));}while(Clock::now()<deadline);if(done!=process_&&!(done<0&&errno==ECHILD)){kill(process_,SIGKILL);do{done=waitpid(process_,&status_,0);}while(done<0&&errno==EINTR);}verified=done==process_||(done<0&&errno==ECHILD);}process_=-1;
  }
#endif
  buffered_.clear();reaped_=false;outstanding_=false;cleanupVerified_=cleanupVerified_&&verified;return cleanupVerified_;
 }

};
}
