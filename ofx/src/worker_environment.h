// Private compiler environment for owned Windows children; never mutates the host.
#pragma once
#include <map>
#include <string>
#include <vector>
#include <stdexcept>
#include <filesystem>
#include <fstream>
namespace fcd {
using WorkerEnvironment=std::map<std::string,std::string>;
inline void environmentCheck(bool ok,const char*message){if(!ok)throw std::runtime_error(message);}
inline std::string environmentKey(std::string value){for(auto&c:value)if(c>='a'&&c<='z')c=char(c-'a'+'A');return value;}
inline bool allowedEnvironmentKey(const std::string&key){
 for(auto name:{"PATH","INCLUDE","LIB","LIBPATH","CUDA_PATH","CUDA_PATH_V13_0","VSINSTALLDIR","VCINSTALLDIR","VCTOOLSINSTALLDIR","WINDOWSSDKDIR","WINDOWSSDKVERSION","WINDOWSLIBPATH","VSCMD_ARG_HOST_ARCH","VSCMD_ARG_TGT_ARCH","TORCH_EXTENSIONS_DIR"})if(key==name)return true;
 return false;
}
inline bool validEnvironmentUTF8(const std::string&s){
 for(size_t i=0;i<s.size();){unsigned char c=s[i++];if(c<128)continue;unsigned n=0,value=0,min=0;
  if(c>=0xc2&&c<=0xdf){n=1;value=c&31;min=128;}else if(c>=0xe0&&c<=0xef){n=2;value=c&15;min=2048;}else if(c>=0xf0&&c<=0xf4){n=3;value=c&7;min=65536;}else return false;
  if(i+n>s.size())return false;while(n--){unsigned char b=s[i++];if((b&0xc0)!=0x80)return false;value=(value<<6)|(b&63);}if(value<min||value>0x10ffff||(value>=0xd800&&value<=0xdfff))return false;
 }return true;
}
inline WorkerEnvironment parseWorkerEnvironment(const std::string&s){
 environmentCheck(s.size()<=131072&&validEnvironmentUTF8(s),"invalid worker environment size/UTF-8");
 size_t i=0;auto ws=[&](){while(i<s.size()&&(s[i]==' '||s[i]=='\n'||s[i]=='\r'||s[i]=='\t'))++i;};
 auto text=[&](){ws();environmentCheck(i<s.size()&&s[i++]=='"',"worker environment requires strings");std::string v;bool closed=false;
  while(i<s.size()){char c=s[i++];if(c=='"'){closed=true;break;}if(c=='\\'){environmentCheck(i<s.size(),"invalid environment escape");c=s[i++];environmentCheck(c=='"'||c=='\\'||c=='/',"environment requires literal UTF-8");}environmentCheck(static_cast<unsigned char>(c)>=32&&c!=127,"control characters forbidden in worker environment");v+=c;}
  environmentCheck(closed,"unterminated worker environment string");return v;};
 ws();environmentCheck(i<s.size()&&s[i++]=='{',"worker environment must be string map");WorkerEnvironment result;ws();
 if(i<s.size()&&s[i]=='}')++i;else for(;;){auto key=environmentKey(text());environmentCheck(allowedEnvironmentKey(key),"unknown worker environment key");ws();environmentCheck(i<s.size()&&s[i++]==':',"invalid worker environment");auto value=text();environmentCheck(!value.empty(),"empty worker environment value");environmentCheck(result.emplace(key,value).second,"duplicate worker environment key");ws();environmentCheck(i<s.size(),"truncated worker environment");char c=s[i++];if(c=='}')break;environmentCheck(c==',',"invalid worker environment separator");}
 ws();environmentCheck(i==s.size(),"trailing worker environment data");return result;
}
inline WorkerEnvironment readWorkerEnvironment(const std::filesystem::path&path,std::string&identity){
 namespace fs=std::filesystem;auto status=fs::symlink_status(path);if(status.type()==fs::file_type::not_found)return {};
 environmentCheck(fs::is_regular_file(status)&&!fs::is_symlink(status)&&fs::file_size(path)<=131072,"unsafe worker environment file");
#ifdef _WIN32
 auto attributes=GetFileAttributesW(path.c_str());environmentCheck(attributes!=INVALID_FILE_ATTRIBUTES&&!(attributes&FILE_ATTRIBUTE_REPARSE_POINT),"worker environment reparse point refused");
#endif
 std::ifstream input(path,std::ios::binary);environmentCheck(bool(input),"cannot open worker environment");std::string bytes;char block[4096];
 while(input.read(block,sizeof(block))||input.gcount()){bytes.append(block,size_t(input.gcount()));environmentCheck(bytes.size()<=131072,"worker environment too large");}environmentCheck(input.eof(),"cannot read worker environment");auto values=parseWorkerEnvironment(bytes);identity="present:"+bytes;return values;
}
#ifdef _WIN32
inline std::wstring environmentWide(const std::string&s){int n=MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),int(s.size()),nullptr,0);environmentCheck(n>0,"worker environment UTF-8 conversion failed");std::wstring w(size_t(n),L'\0');environmentCheck(MultiByteToWideChar(CP_UTF8,MB_ERR_INVALID_CHARS,s.data(),int(s.size()),w.data(),n)==n,"worker environment UTF-8 conversion failed");return w;}
struct EnvironmentLess {bool operator()(const std::wstring&a,const std::wstring&b)const{return CompareStringOrdinal(a.c_str(),int(a.size()),b.c_str(),int(b.size()),TRUE)==CSTR_LESS_THAN;}};
inline std::vector<wchar_t> windowsWorkerEnvironment(const WorkerEnvironment&overrides){
 if(overrides.empty())return {}; // Preserve the original inheritance path without a configured overlay.
 std::map<std::wstring,std::wstring,EnvironmentLess> values;LPWCH block=GetEnvironmentStringsW();environmentCheck(block!=nullptr,"cannot snapshot child environment");
 try{for(auto p=block;*p;){std::wstring row(p);p+=row.size()+1;auto split=row.find(L'=',row[0]==L'='?1:0);environmentCheck(split!=std::wstring::npos,"invalid inherited environment");values[row.substr(0,split)]=row.substr(split+1);}}catch(...){FreeEnvironmentStringsW(block);throw;}FreeEnvironmentStringsW(block);
 for(auto&row:overrides){environmentCheck(allowedEnvironmentKey(row.first)&&!row.second.empty()&&validEnvironmentUTF8(row.second),"invalid child environment override");values[environmentWide(row.first)]=environmentWide(row.second);}
 std::vector<wchar_t> result;for(auto&row:values){auto text=row.first+L"="+row.second;result.insert(result.end(),text.begin(),text.end());result.push_back(0);environmentCheck(result.size()<=1048576,"merged child environment too large");}result.push_back(0);return result;
}
#endif
} // namespace fcd
