// Always-on plugin log: one size-capped text file per user, so a problem seen
// in any host can be traced afterwards (many hosts show no OFX log
// messages). Lines are flushed as written, so the last line before a hang or
// crash survives.
//
// Location (FABIOCOLOR_DEFLICKER_LOG_DIR overrides):
//   Windows  %LOCALAPPDATA%\Fabiocolor\Deflicker\Logs\deflicker.log
//   macOS    ~/Library/Logs/Fabiocolor/Deflicker/deflicker.log
//   Linux    $XDG_STATE_HOME/fabiocolor/deflicker/deflicker.log (~/.local/state)
// FABIOCOLOR_DEFLICKER_LOG: unset or "full" (default) logs lifecycle, engine,
// one line per rendered frame and every error; "debug" adds the host
// diagnostics and the full per-frame receipt; "errors" logs errors only;
// "0" turns the file off. deflicker.log rolls to .1 ... .4 at 10 MiB.
#pragma once
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <filesystem>
#include <mutex>
#include <string>
#include <system_error>
#include <thread>
#ifdef _WIN32
#include <share.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace fcd::log {
enum Level { Errors = 0, Full = 1, Debug = 2 };

inline int configuredLevel() {
  static const int level = [] {
    const char* v = std::getenv("FABIOCOLOR_DEFLICKER_LOG");
    if (!v || !*v || !std::strcmp(v, "full") || !std::strcmp(v, "1")) return int(Full);
    if (!std::strcmp(v, "0") || !std::strcmp(v, "off")) return -1;
    if (!std::strcmp(v, "debug") || !std::strcmp(v, "2")) return int(Debug);
    if (!std::strcmp(v, "errors")) return int(Errors);
    return int(Full);
  }();
  return level;
}
inline bool enabled(Level l) { return configuredLevel() >= int(l); }

inline std::filesystem::path directory() {
  namespace fs = std::filesystem;
  auto envPath = [](const char* k) -> fs::path {
#ifdef _WIN32
    // Wide read: user names are often non-ASCII.
    std::wstring name(k, k + std::strlen(k));
    DWORD n = GetEnvironmentVariableW(name.c_str(), nullptr, 0);
    if (!n) return {};
    std::wstring value(n, L'\0');
    value.resize(GetEnvironmentVariableW(name.c_str(), &value[0], n));
    return fs::path(value);
#else
    const char* v = std::getenv(k);
    return v && *v ? fs::path(v) : fs::path();
#endif
  };
  if (auto o = envPath("FABIOCOLOR_DEFLICKER_LOG_DIR"); !o.empty()) return o;
#if defined(_WIN32)
  auto base = envPath("LOCALAPPDATA");
  if (base.empty()) base = fs::temp_directory_path();
  return base / "Fabiocolor" / "Deflicker" / "Logs";
#elif defined(__APPLE__)
  auto home = envPath("HOME");
  if (home.empty()) return fs::temp_directory_path() / "Fabiocolor-Deflicker";
  return home / "Library" / "Logs" / "Fabiocolor" / "Deflicker";
#else
  auto state = envPath("XDG_STATE_HOME");
  if (state.empty()) {
    auto home = envPath("HOME");
    if (home.empty()) return fs::temp_directory_path() / "fabiocolor-deflicker";
    state = home / ".local" / "state";
  }
  return state / "fabiocolor" / "deflicker";
#endif
}

class Sink {
  std::mutex mutex_;
  std::FILE* file_ = nullptr;
  std::filesystem::path path_;
  bool failed_ = false;
  std::uintmax_t size_ = 0, limit_ = kMaxBytes;  // bytes this process knows of; next rotation point
  static constexpr std::uintmax_t kMaxBytes = std::uintmax_t(10) << 20;
  static constexpr int kKeep = 4;

  static std::FILE* openAppend(const std::filesystem::path& p) {
#ifdef _WIN32
    return _wfsopen(p.c_str(), L"ab", _SH_DENYNO);  // several host processes may share it
#else
    return std::fopen(p.c_str(), "ab");
#endif
  }
  bool reopen() {
    file_ = openAppend(path_);
    if (!file_) { failed_ = true; return false; }  // logging must never affect rendering
    std::error_code ec;
    size_ = std::filesystem::file_size(path_, ec);
    if (ec) size_ = 0;
    return true;
  }
  bool ensureOpen() {
    if (file_) return true;
    if (failed_) return false;
    std::error_code ec;
    auto dir = directory();
    std::filesystem::create_directories(dir, ec);
    path_ = dir / "deflicker.log";
    return reopen();
  }
  void rotateIfNeeded() {
    if (size_ < limit_) return;
    std::fclose(file_); file_ = nullptr;
    std::error_code ec;
    auto numbered = [&](const std::string& k) { auto p = path_; p += "." + k; return p; };
    // Another process holding the file (Windows) makes the first rename fail;
    // then nothing is shifted and the next attempt waits another 10 MiB.
    std::filesystem::rename(path_, numbered("rotating"), ec);
    const bool moved = !ec;
    if (moved) {
      std::filesystem::remove(numbered(std::to_string(kKeep)), ec);
      for (int k = kKeep - 1; k >= 1; --k) std::filesystem::rename(numbered(std::to_string(k)), numbered(std::to_string(k + 1)), ec);
      std::filesystem::rename(numbered("rotating"), numbered("1"), ec);
    }
    if (!reopen()) return;
    limit_ = moved ? kMaxBytes : size_ + kMaxBytes;
  }

 public:
  ~Sink() { if (file_) std::fclose(file_); }
  std::filesystem::path path() { std::lock_guard<std::mutex> lock(mutex_); ensureOpen(); return path_; }
  void write(const char* level, const char* event, const std::string& message) noexcept {
    try {
      using namespace std::chrono;
      const auto now = system_clock::now();
      const std::time_t seconds = system_clock::to_time_t(now);
      const int millis = int(duration_cast<milliseconds>(now.time_since_epoch()).count() % 1000);
      std::tm utc{};
#ifdef _WIN32
      gmtime_s(&utc, &seconds);
      const unsigned long pid = GetCurrentProcessId();
#else
      gmtime_r(&seconds, &utc);
      const unsigned long pid = (unsigned long)getpid();
#endif
      char stamp[40];
      std::snprintf(stamp, sizeof stamp, "%04d-%02d-%02dT%02d:%02d:%02d.%03dZ", utc.tm_year + 1900, utc.tm_mon + 1,
                    utc.tm_mday, utc.tm_hour, utc.tm_min, utc.tm_sec, millis);
      const size_t tid = std::hash<std::thread::id>{}(std::this_thread::get_id()) % 100000;
      std::string line;
      line.reserve(message.size() + 96);
      line += stamp; line += " pid="; line += std::to_string(pid); line += " tid="; line += std::to_string(tid);
      line += ' '; line += level; line += ' '; line += event; line += ' ';
      for (char c : message) line += (c == '\n' || c == '\r') ? ' ' : c;  // one record per line
      line += '\n';
      std::lock_guard<std::mutex> lock(mutex_);
      if (!ensureOpen()) return;
      rotateIfNeeded();
      if (!file_) return;
      size_ += std::fwrite(line.data(), 1, line.size(), file_);
      std::fflush(file_);
    } catch (...) {
    }
  }
};
inline Sink& sink() { static Sink s; return s; }

inline void error(const char* event, const std::string& m) noexcept { if (enabled(Errors)) sink().write("ERROR", event, m); }
inline void warn(const char* event, const std::string& m) noexcept { if (enabled(Errors)) sink().write("WARN", event, m); }
inline void info(const char* event, const std::string& m) noexcept { if (enabled(Full)) sink().write("INFO", event, m); }
inline void debug(const char* event, const std::string& m) noexcept { if (enabled(Debug)) sink().write("DEBUG", event, m); }
}  // namespace fcd::log
