/**
 * @file foilcfd_live.cpp
 * @brief foilcfd_live: run one JSON case on the GPU without end and stream
 *        what the flow is doing, many times a second, to whoever watches:
 *        a plane of speed, pressure or vorticity, every body's loads, the
 *        rotors' thrust, torque and power, and the pressure on every
 *        triangle. Commands come back as text lines (pause, a rotor's rpm,
 *        the inflow, the plane, the pace). docs/LIVE.md is the contract.
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 *   foilcfd_live <case.json> [options]
 *     --connect <host>:<port>  stream over a TCP connection to the viewer
 *                              (loopback only) instead of stdout/stdin
 *     --token <text>           sent first on --connect, so the viewer knows
 *                              the connection is the one it started
 *     --fps <n>                frames per second to aim at (1 .. 60, 20)
 *     --axis x|y|z             the plane's normal (default: the case's
 *                              "preview" block, else z)
 *     --position <m>           the plane's tunnel-frame coordinate (default:
 *                              through the first rotor's point, else the
 *                              bodies' middle)
 *     --quantity speed|pressure|vorticity|q
 *     --max-pixels <n>         longest side of the plane (32 .. 1024, 256)
 *     --no-surface             leave out the per-triangle pressure
 *     --no-velocity            leave out the two in-plane velocity planes
 *                              (sent by default, for a viewer's tracers)
 *     --shear                  also send each triangle's wall shear (off by
 *                              default; a structural solver wants it)
 *     --volume <stride>        also send the whole flow downsampled into a
 *                              volume (u, v, w, Q, |omega|), at most ten
 *                              times a second; 0 picks the finest stride
 *                              the 5 MiB budget allows
 *     --quiet                  no progress lines on stderr
 *   foilcfd_live --version | --build-info
 *
 * The case is the one foilcfd_run reads (the same parser, foilcfd_case.h);
 * its run, history, surface_loads and field_frames keys are accepted and
 * left unused, because a live run lasts until it is told to stop. Speed
 * tables (motion.speed_ms, motion.yaw_deg, a rotor's rpm table) play over
 * simulated time until a command sets that speed (or the yaw) by hand. Every speed a command sets stays
 * at or under the one the case built for (the time step was fixed by it).
 *
 * Threads. The solver thread owns the simulation: it steps in chunks sized
 * from the measured steps/s, applies commands between chunks and captures a
 * frame when one is due. A writer thread owns the output: the solver hands
 * it the newest frame through a single slot (a frame not yet written is
 * replaced and counted as dropped), so a slow viewer never stalls the
 * solver; hello and event messages queue and are never dropped. A reader
 * thread turns input bytes into bounded command lines. The end of input
 * (the viewer gone) is a quit.
 *
 * Exit codes: 0 a quit; 1 the library refused or the flow diverged (an
 * "error" or "diverged" event says why first); 2 usage or an invalid case.
 */
#if defined(_WIN32)
#  ifndef NOMINMAX
#    define NOMINMAX
#  endif
#  ifndef WIN32_LEAN_AND_MEAN
#    define WIN32_LEAN_AND_MEAN
#  endif
#  include <winsock2.h>
#  include <ws2tcpip.h>
#  include <fcntl.h>
#  include <io.h>
#else
#  include <arpa/inet.h>
#  include <netinet/in.h>
#  include <netinet/tcp.h>
#  include <sys/socket.h>
#  include <unistd.h>
#endif

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "foilcfd/foilcfd.h"
#include "foilcfd_case.h"
#include "json_lite.h"
#include "live_frames.h"

namespace fs = std::filesystem;
using foilcfd::json::Value;
using namespace foilcfd::cases;
using namespace foilcfd::live;

namespace {

/// Longest command line kept; anything longer is refused whole.
constexpr std::size_t kMaxLine = 256;

/// Commands waiting at most (older ones are dropped past it, and said so).
constexpr std::size_t kMaxCommands = 64;

/// Hello and event messages waiting at most for the writer.
constexpr std::size_t kMaxControl = 256;

/// Share of wall time frame capture may take before frames thin out.
constexpr double kCaptureShare = 0.15;

/// Slowest and fastest pace a `pace` command takes [simulated s per real s].
constexpr double kPaceMin = 1e-6;
constexpr double kPaceMax = 1e3;
/// Simulated time a paced run may still owe after a stall, in real seconds of
/// its pace: a run held up (a busy card, a slow viewer) never bursts ahead.
constexpr double kPaceCatchUpS = 0.25;
/// Longest a paced run waits for its next step before it looks at its
/// commands again [s].
constexpr double kPaceWaitS = 0.02;
/// Longest solver chunk [s]: commands wait at most about this long.
constexpr double kMaxChunkS = 0.05;

/// How long the writer may take to drain at the end before it is cut off [s].
constexpr double kDrainS = 2.0;

/// @brief Seconds on a monotonic clock.
double nowS() {
    using namespace std::chrono;
    return duration<double>(steady_clock::now().time_since_epoch()).count();
}

// ===========================================================================
// Transport: stdio, or a loopback TCP connection to the viewer
// ===========================================================================

/// @brief Where frames go and commands come from.
class Transport {
public:
    virtual ~Transport() = default;
    /// @brief Write all of @p n bytes; false when the other side is gone.
    virtual bool writeAll(const char* p, std::size_t n) = 0;
    /// @brief Read some bytes; 0 at the end of input, < 0 on an error.
    virtual long long readSome(char* p, std::size_t n) = 0;
    /// @brief Unblock a pending read or write (the end of the run).
    virtual void abort() = 0;
};

/// @brief Frames on stdout (binary), commands on stdin.
class StdioTransport final : public Transport {
public:
    StdioTransport() {
#if defined(_WIN32)
        // Text mode would turn every 0x0A into 0x0D 0x0A and end input at 0x1A.
        _setmode(_fileno(stdout), _O_BINARY);
        _setmode(_fileno(stdin), _O_BINARY);
#endif
    }
    bool writeAll(const char* p, std::size_t n) override {
        if (n > 0 && std::fwrite(p, 1, n, stdout) != n) return false;
        return std::fflush(stdout) == 0;
    }
    long long readSome(char* p, std::size_t n) override {
        // Block for the first byte, then take the rest of the line: the CRT's
        // own buffer makes each further fgetc a memory read.
        const int c = std::fgetc(stdin);
        if (c == EOF) return std::ferror(stdin) ? -1 : 0;
        p[0] = static_cast<char>(c);
        std::size_t k = 1;
        // Take what is already buffered without blocking past a newline.
        while (k < n && p[k - 1] != '\n') {
            const int d = std::fgetc(stdin);
            if (d == EOF) break;
            p[k++] = static_cast<char>(d);
        }
        return static_cast<long long>(k);
    }
    void abort() override {}
};

#if defined(_WIN32)
using SocketHandle = SOCKET;
constexpr SocketHandle kNoSocket = INVALID_SOCKET;
inline void closeSocket(SocketHandle s) { closesocket(s); }
#else
using SocketHandle = int;
constexpr SocketHandle kNoSocket = -1;
inline void closeSocket(SocketHandle s) { ::close(s); }
#endif

/// @brief A loopback TCP connection to the viewer (the viewer listens).
class SocketTransport final : public Transport {
public:
    ~SocketTransport() override {
        if (sock_ != kNoSocket) closeSocket(sock_);
#if defined(_WIN32)
        if (wsa_) WSACleanup();
#endif
    }
    /// @brief Connect to @p host:@p port and send the greeting line.
    /// @return An empty string on success, else why not.
    std::string open(const std::string& host, int port, const std::string& token) {
#if defined(_WIN32)
        WSADATA d;
        if (WSAStartup(MAKEWORD(2, 2), &d) != 0) return "WSAStartup failed";
        wsa_ = true;
#endif
        // ---- loopback only: a live stream is a local viewer's business ----
        if (host != "127.0.0.1" && host != "localhost")
            return "--connect takes 127.0.0.1 or localhost only";
        sockaddr_in a{};
        a.sin_family = AF_INET;
        a.sin_port = htons(static_cast<unsigned short>(port));
        a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        sock_ = ::socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (sock_ == kNoSocket) return "cannot make a socket";
        if (::connect(sock_, reinterpret_cast<const sockaddr*>(&a), sizeof a) != 0)
            return "cannot connect to " + host + ":" + std::to_string(port);
        // ---- small frames go out at once ----
        int one = 1;
        ::setsockopt(sock_, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&one), sizeof one);
        const std::string hello = "FOILCFD_LIVE 1 " + token + "\n";
        if (!writeAll(hello.data(), hello.size())) return "the viewer closed the connection at once";
        return {};
    }
    bool writeAll(const char* p, std::size_t n) override {
        while (n > 0) {
            const int chunk = static_cast<int>(std::min<std::size_t>(n, 1u << 20));
            const int k = ::send(sock_, p, chunk, 0);
            if (k <= 0) return false;
            p += k;
            n -= static_cast<std::size_t>(k);
        }
        return true;
    }
    long long readSome(char* p, std::size_t n) override {
        const int k = ::recv(sock_, p, static_cast<int>(std::min<std::size_t>(n, 1u << 16)), 0);
        return k;
    }
    void abort() override {
#if defined(_WIN32)
        if (sock_ != kNoSocket) ::shutdown(sock_, SD_BOTH);
#else
        if (sock_ != kNoSocket) ::shutdown(sock_, SHUT_RDWR);
#endif
    }

private:
    SocketHandle sock_ = kNoSocket;
#if defined(_WIN32)
    bool wsa_ = false;
#endif
};

// ===========================================================================
// Output: a queue of control messages and one slot for the newest frame
// ===========================================================================

/// @brief What the writer thread sends, and how it went.
struct Outbox {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::pair<std::uint16_t, std::string>> control; ///< Hello and events, in order.
    std::string frame;            ///< The newest frame payload.
    bool frameReady = false;
    bool closing = false;         ///< Drain the control queue, then stop.
    bool done = false;            ///< The writer has stopped.
    std::atomic<bool> broken{false};       ///< A write failed: the viewer is gone.
    std::atomic<std::uint32_t> dropped{0}; ///< Frames replaced before they were written.
    std::atomic<double> framesPerS{0.0};   ///< Frames written per second (smoothed).
};

/// @brief Queue a hello or an event (never dropped while there is room).
void postControl(Outbox& o, std::uint16_t kind, std::string payload) {
    {
        std::lock_guard<std::mutex> lk(o.m);
        if (o.control.size() >= kMaxControl) o.control.pop_front(); // a stuck viewer: keep the newest
        o.control.emplace_back(kind, std::move(payload));
    }
    o.cv.notify_one();
}

/// @brief Hand the writer the newest frame; @p buf gets the old buffer back
/// (reused for the next frame, so no allocation once warm).
void postFrame(Outbox& o, std::string& buf) {
    {
        std::lock_guard<std::mutex> lk(o.m);
        if (o.frameReady) o.dropped.fetch_add(1);
        o.frame.swap(buf);
        o.frameReady = true;
    }
    o.cv.notify_one();
}

/// @brief A number as a person reads it in a message (six significant digits).
std::string shortNumber(double v) {
    char b[32];
    std::snprintf(b, sizeof b, "%.6g", v);
    return b;
}

/// @brief An event as one line of JSON.
std::string eventJson(const char* event, const std::string& command = {}, const std::string& message = {}) {
    Value v = Value::object();
    v.set("event", Value::string(event));
    if (!command.empty()) v.set("command", Value::string(command));
    if (!message.empty()) v.set("message", Value::string(message));
    return foilcfd::json::dump(v, 0);
}

/// @brief The writer thread: control messages first, then the newest frame.
void writerLoop(Outbox& o, Transport& t) {
    std::string local;
    std::uint32_t seq = 0;
    double lastFrameAt = 0.0;
    double meanGap = 0.0; // smoothed seconds between frames written
    std::string env;
    for (;;) {
        std::uint16_t kind = 0;
        {
            std::unique_lock<std::mutex> lk(o.m);
            o.cv.wait(lk, [&] { return !o.control.empty() || o.frameReady || o.closing; });
            if (!o.control.empty()) {
                kind = o.control.front().first;
                local = std::move(o.control.front().second);
                o.control.pop_front();
            } else if (o.frameReady && !o.closing) {
                kind = kKindFrame;
                local.swap(o.frame);
                o.frameReady = false;
            } else {
                break; // closing and the control queue is empty
            }
        }
        // ---- envelope, then the payload, outside the lock ----
        env.clear();
        env.append("FLV1", 4);
        put<std::uint16_t>(env, kVersion);
        put<std::uint16_t>(env, kind);
        put<std::uint32_t>(env, static_cast<std::uint32_t>(local.size()));
        put<std::uint32_t>(env, seq++);
        if (!t.writeAll(env.data(), env.size()) || !t.writeAll(local.data(), local.size())) {
            o.broken.store(true);
            break;
        }
        if (kind == kKindFrame) {
            // ---- frames/s, smoothed over about ten frames. The interval is
            //      what is averaged, not its inverse: two frames written
            //      back to back would otherwise spike the rate a thousandfold ----
            const double now = nowS();
            if (lastFrameAt > 0.0 && now > lastFrameAt) {
                const double gap = now - lastFrameAt;
                meanGap = meanGap > 0.0 ? meanGap + 0.1 * (gap - meanGap) : gap;
                if (meanGap > 0.0) o.framesPerS.store(1.0 / meanGap);
            }
            lastFrameAt = now;
        }
    }
    {
        std::lock_guard<std::mutex> lk(o.m);
        o.done = true;
    }
    o.cv.notify_all();
}

// ===========================================================================
// Input: bounded command lines
// ===========================================================================

/// @brief Command lines from the reader thread to the solver thread.
struct Inbox {
    std::mutex m;
    std::condition_variable cv;
    std::deque<std::string> lines;
    std::uint32_t droppedLines = 0;
    bool ended = false; ///< End of input: the viewer is gone.
};

/// @brief The reader thread: bytes to lines of at most kMaxLine printable
/// characters; a longer line is replaced by a marker the solver refuses.
void readerLoop(Inbox& in, Transport& t) {
    std::string line;
    bool tooLong = false;
    char buf[4096];
    auto push = [&](std::string s) {
        {
            std::lock_guard<std::mutex> lk(in.m);
            if (in.lines.size() >= kMaxCommands) {
                in.lines.pop_front();
                ++in.droppedLines;
            }
            in.lines.push_back(std::move(s));
        }
        in.cv.notify_one();
    };
    for (;;) {
        const long long k = t.readSome(buf, sizeof buf);
        if (k <= 0) break;
        for (long long i = 0; i < k; ++i) {
            const char ch = buf[i];
            if (ch == '\n') {
                push(tooLong ? std::string("\x01too-long") : line);
                line.clear();
                tooLong = false;
            } else if (ch == '\r') {
                continue;
            } else if (line.size() >= kMaxLine) {
                tooLong = true; // the rest of this line is thrown away
            } else if (static_cast<unsigned char>(ch) < 0x20 || static_cast<unsigned char>(ch) > 0x7e) {
                line.push_back('?'); // a control or non-ASCII byte: the line will not parse as a command
            } else {
                line.push_back(ch);
            }
        }
    }
    {
        std::lock_guard<std::mutex> lk(in.m);
        in.ended = true;
    }
    in.cv.notify_all();
}

/// @brief Split a line into words.
std::vector<std::string> words(const std::string& s) {
    std::vector<std::string> w;
    std::string cur;
    for (char c : s) {
        if (c == ' ' || c == '\t') {
            if (!cur.empty()) w.push_back(std::move(cur));
            cur.clear();
        } else {
            cur.push_back(c);
        }
    }
    if (!cur.empty()) w.push_back(std::move(cur));
    return w;
}

/// @brief A finite number from a whole word (no trailing characters).
bool parseNumber(const std::string& s, double& out) {
    if (s.empty() || s.size() > 64) return false;
    char* end = nullptr;
    const double v = std::strtod(s.c_str(), &end);
    if (!end || *end != '\0' || !std::isfinite(v)) return false;
    out = v;
    return true;
}

// ===========================================================================
// The run
// ===========================================================================

/// @brief Options from the command line.
struct Options {
    std::string casePath;
    std::string host;
    int port = 0;
    std::string token;
    double fps = 20.0;
    int axis = -1;               ///< -1: the case's preview block, else z.
    bool hasPosition = false;
    double position = 0.0;
    int quantity = -1;           ///< -1: the case's preview block, else speed.
    int maxPixels = 0;           ///< 0: the case's preview block, else 256.
    bool surface = true;
    bool velocity = true;        ///< Send the in-plane velocity planes (kFlagVelocity).
    bool shear = false;          ///< Send each triangle's wall shear (kBodyShear).
    int volume = -1;             ///< -1: no volume; 0: the finest the budget allows; else the stride asked.
    bool quiet = false;
};

/// @brief Live speed state: what the tables and the commands have set.
struct Speeds {
    bool inflowManual = false;
    double inflow = 0.0;                 ///< Inflow in effect [m/s].
    bool yawManual = false;              ///< A command set the inflow's yaw.
    double yawDeg = 0.0;                 ///< Inflow yaw in effect [degrees].
    std::vector<bool> rotorManual;       ///< Per body: a command set its speed.
    std::vector<double> rotorOmega;      ///< Per body: the speed a command set [rad/s].
};

/// @brief Everything the solver thread needs to answer a command.
struct RunState {
    foilcfd_sim* sim = nullptr;
    const CaseSpec* cs = nullptr;
    foilcfd_info info{};
    Slice slice;
    Speeds speeds;
    double groundUnit[3] = {0, 0, 0};
    bool paused = false;
    bool quit = false;
    bool stillDirty = false;  ///< Paused, and the plane changed: send a still.
    double fps = 20.0;
    /// Simulated seconds per real second the solver is held to; 0 runs as
    /// fast as the card goes (the start of every run).
    double pace = 0.0;
    /// The pace changed (or the run resumed): the loop starts its budget over.
    bool paceReset = true;
};

/// @brief Set the inflow (and a moving ground with it) to @p v [m/s].
void setInflow(RunState& rs, double v) {
    check(foilcfd_set_inflow_speed(rs.sim, v), rs.sim, "inflow speed");
    if (rs.cs->groundOn && rs.cs->inflowLen > 0.0) {
        double g[3];
        for (int q = 0; q < 3; ++q) g[q] = rs.groundUnit[q] * v;
        check(foilcfd_set_ground(rs.sim, 1, g), rs.sim, "ground speed");
    }
    rs.speeds.inflow = v;
}

/// @brief Play the case's tables at simulated time @p t, for every speed no
/// command has taken over.
void applyTables(RunState& rs, double t) {
    const CaseSpec& cs = *rs.cs;
    if (cs.speedTable.on() && !rs.speeds.inflowManual) setInflow(rs, cs.speedTable.at(t));
    if (cs.yawTable.on() && !rs.speeds.yawManual) {
        // The yaw table holds radians (the parser converted the degrees).
        const double y = cs.yawTable.at(t);
        check(foilcfd_set_inflow_yaw(rs.sim, y), rs.sim, "inflow yaw");
        rs.speeds.yawDeg = y * 180.0 / 3.14159265358979323846;
    }
    for (std::size_t i = 0; i < cs.specs.size(); ++i) {
        const BodySpec& b = cs.specs[i];
        if (!b.rotor || b.model == kSpecDisk || rs.speeds.rotorManual[i]) continue;
        if (b.omegaTable.t.size() > 1)
            check(foilcfd_set_rotor_speed(rs.sim, static_cast<std::int32_t>(i), b.omegaTable.at(t)), rs.sim,
                  "rotor speed");
    }
}

/// @brief Do one command line; answers with an "ack" or an "error" event.
void doCommand(RunState& rs, Outbox& out, const std::string& line) {
    if (line == "\x01too-long") {
        postControl(out, kKindEvent, eventJson("error", "", "a command line is longer than 256 characters"));
        return;
    }
    const std::vector<std::string> w = words(line);
    if (w.empty()) return;
    const std::string& verb = w[0];
    auto refuse = [&](const std::string& why) { postControl(out, kKindEvent, eventJson("error", line, why)); };
    auto ack = [&](const std::string& note = {}) { postControl(out, kKindEvent, eventJson("ack", line, note)); };
    if (verb == "quit" && w.size() == 1) {
        rs.quit = true;
        ack();
    } else if (verb == "pause" && w.size() == 1) {
        rs.paused = true;
        rs.stillDirty = true;
        postControl(out, kKindEvent, eventJson("paused", line));
    } else if (verb == "resume" && w.size() == 1) {
        rs.paused = false;
        rs.paceReset = true;
        postControl(out, kKindEvent, eventJson("resumed", line));
    } else if (verb == "pace" && w.size() == 2) {
        // ---- pace <max | sim s per real s>: hold the solver to a simulated
        //      rate (slow motion), or let it run as fast as the card goes.
        //      Frames keep their rate either way ----
        if (w[1] == "max") {
            rs.pace = 0.0;
            rs.paceReset = true;
            return ack();
        }
        double x = 0.0;
        if (!parseNumber(w[1], x) || !(x > 0.0) || !std::isfinite(x))
            return refuse("pace wants max, or simulated seconds per real second above 0");
        std::string note;
        if (x < kPaceMin || x > kPaceMax) {
            x = std::clamp(x, kPaceMin, kPaceMax);
            note = "clamped to " + shortNumber(x) + " simulated seconds per real second";
        }
        rs.pace = x;
        rs.paceReset = true;
        ack(note);
    } else if (verb == "rotor" && w.size() == 4 && (w[2] == "rpm" || w[2] == "omega")) {
        // ---- rotor <i> rpm <x>: a body index, then a speed under the build's ----
        double idx = -1.0, val = 0.0;
        if (!parseNumber(w[1], idx) || idx != std::floor(idx) || idx < 0 || idx >= double(rs.cs->specs.size()))
            return refuse("rotor wants a body index from 0 to " + std::to_string(rs.cs->specs.size() - 1));
        if (!parseNumber(w[3], val)) return refuse("the speed must be a number");
        const auto i = static_cast<std::size_t>(idx);
        const BodySpec& b = rs.cs->specs[i];
        if (!b.rotor) return refuse("body " + std::to_string(i) + " (" + b.name + ") is not a rotor");
        if (b.model == kSpecDisk) return refuse(b.name + " is an actuator disk: its loading is one operating point");
        double omega = w[2] == "rpm" ? val * 2.0 * 3.14159265358979323846 / 60.0 : val;
        const double cap = std::fabs(b.omega);
        std::string note;
        if (std::fabs(omega) > cap) {
            omega = std::copysign(cap, omega);
            note = "clamped to the " + shortNumber(cap * 60.0 / (2.0 * 3.14159265358979323846))
                 + " rpm the case was built for";
        }
        check(foilcfd_set_rotor_speed(rs.sim, static_cast<std::int32_t>(i), omega), rs.sim, "rotor speed");
        rs.speeds.rotorManual[i] = true;
        rs.speeds.rotorOmega[i] = omega;
        ack(note);
    } else if (verb == "inflow" && w.size() == 2) {
        // ---- inflow <m/s>: along the case's own inflow direction ----
        double v = 0.0;
        if (!parseNumber(w[1], v) || v < 0.0) return refuse("inflow wants a speed of 0 or more in m/s");
        if (!(rs.cs->inflowLen > 0.0)) return refuse("the case has no inflow direction (its inflow_ms is zero)");
        std::string note;
        const double cap = rs.info.reference_speed_ms;
        if (v > cap) {
            v = cap;
            note = "clamped to the " + shortNumber(cap) + " m/s reference speed the case was built for";
        }
        setInflow(rs, v);
        rs.speeds.inflowManual = true;
        ack(note);
    } else if (verb == "yaw" && w.size() == 2) {
        // ---- yaw <deg>: the inflow turned about the tunnel's up (a body
        //      yawing to its path); the ground turns with it. Clamped to the
        //      library's bound; refused on side walls that are not periodic ----
        double d = 0.0;
        if (!parseNumber(w[1], d)) return refuse("yaw wants an angle in degrees");
        if (!(rs.cs->inflowLen > 0.0)) return refuse("the case has no inflow direction (its inflow_ms is zero)");
        if (rs.cs->cfg.side_walls != FOILCFD_SIDES_PERIODIC)
            return refuse("a yawed inflow crosses the side walls: the case needs domain.side_walls \"periodic\"");
        std::string note;
        if (std::fabs(d) > FOILCFD_MAX_INFLOW_YAW_DEG) {
            d = d < 0.0 ? -FOILCFD_MAX_INFLOW_YAW_DEG : FOILCFD_MAX_INFLOW_YAW_DEG;
            note = "clamped to the " + shortNumber(FOILCFD_MAX_INFLOW_YAW_DEG) + " degrees an inflow may turn";
        }
        check(foilcfd_set_inflow_yaw(rs.sim, d * 3.14159265358979323846 / 180.0), rs.sim, "inflow yaw");
        rs.speeds.yawDeg = d;
        rs.speeds.yawManual = true;
        ack(note);
    } else if (verb == "slice" && w.size() == 3) {
        // ---- slice <x|y|z> <m>: tunnel-frame coordinate of the plane ----
        if (w[1] != "x" && w[1] != "y" && w[1] != "z") return refuse("slice wants an axis x, y or z");
        double pos = 0.0;
        if (!parseNumber(w[2], pos)) return refuse("slice wants a position in metres");
        rs.slice.axis = w[1][0] - 'x';
        placeSlice(rs.slice, rs.info, rs.cs->cfg, pos);
        rs.stillDirty = true;
        ack();
    } else if (verb == "quantity" && w.size() == 2) {
        if (w[1] == "speed") rs.slice.quantity = FOILCFD_SLICE_SPEED;
        else if (w[1] == "pressure") rs.slice.quantity = FOILCFD_SLICE_PRESSURE;
        else if (w[1] == "vorticity") rs.slice.quantity = FOILCFD_SLICE_VORTICITY;
        else if (w[1] == "q") rs.slice.quantity = FOILCFD_SLICE_Q;
        else return refuse("quantity is speed, pressure, vorticity or q");
        rs.stillDirty = true;
        ack();
    } else if (verb == "velocity" && w.size() == 2 && (w[1] == "on" || w[1] == "off")) {
        // ---- velocity on|off: the two in-plane velocity planes for tracers ----
        rs.slice.velocity = w[1] == "on";
        rs.stillDirty = true;
        ack();
    } else if (verb == "shear" && w.size() == 2 && (w[1] == "on" || w[1] == "off")) {
        // ---- shear on|off: each triangle's wall shear after its pressure ----
        rs.slice.shear = w[1] == "on";
        rs.stillDirty = true;
        ack();
    } else if (verb == "volume" && w.size() == 2 && w[1] == "off") {
        // ---- volume off: frames stop carrying the volume ----
        rs.slice.volume = false;
        ack();
    } else if (verb == "volume" && (w.size() == 2 || w.size() == 3) && w[1] == "on") {
        // ---- volume on [stride]: the whole flow, downsampled, at most every
        //      kVolumeMinIntervalS; no stride (or 0) asks for the finest the
        //      budget allows, a finer one is raised to it and the ack says so ----
        double st = 0.0;
        if (w.size() == 3 && (!parseNumber(w[2], st) || st != std::floor(st) || st < 0 || st > 64))
            return refuse("volume on wants a stride of 0 (the finest the budget allows) to 64 cells");
        const bool raised = placeVolume(rs.slice, rs.info, static_cast<int>(st));
        rs.slice.volume = true;
        rs.stillDirty = true;
        ack(raised ? "stride " + std::to_string(rs.slice.volumeStride) + ": the finest a "
                         + std::to_string(kVolumeMaxBlocks) + "-block volume allows on this grid"
                   : "stride " + std::to_string(rs.slice.volumeStride));
    } else if (verb == "fps" && w.size() == 2) {
        double f = 0.0;
        if (!parseNumber(w[1], f) || f < 1.0 || f > 60.0) return refuse("fps wants 1 to 60");
        rs.fps = f;
        ack();
    } else if (verb == "pixels" && w.size() == 2) {
        double p = 0.0;
        if (!parseNumber(w[1], p) || p != std::floor(p) || p < 32 || p > 1024) return refuse("pixels wants 32 to 1024");
        rs.slice.maxPixels = static_cast<int>(p);
        placeSlice(rs.slice, rs.info, rs.cs->cfg, slicePosition(rs.slice, rs.info, rs.cs->cfg));
        rs.stillDirty = true;
        ack();
    } else {
        refuse("unknown command; the commands are pause, resume, rotor <i> rpm <x>, inflow <m/s>, yaw <deg>, "
               "slice <x|y|z> <m>, quantity <speed|pressure|vorticity|q>, velocity <on|off>, shear <on|off>, "
               "volume <on [stride]|off>, pace <max|x>, fps <n>, pixels <n>, "
               "quit");
    }
}

/// @brief Parse the command line into @p o; false on a usage error.
bool parseArgs(int argc, char** argv, Options& o, int& exitNow) {
    exitNow = -1;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i] ? argv[i] : "";
        auto next = [&](std::string& v) {
            if (i + 1 >= argc || !argv[i + 1]) return false;
            v = argv[++i];
            return true;
        };
        std::string v;
        double d = 0.0;
        if (a == "--version") { std::printf("%s\n", foilcfd_version_string()); exitNow = 0; return true; }
        if (a == "--build-info") { std::printf("%s\n", foilcfd_build_info()); exitNow = 0; return true; }
        if (a == "--quiet") { o.quiet = true; continue; }
        if (a == "--no-surface") { o.surface = false; continue; }
        if (a == "--no-velocity") { o.velocity = false; continue; }
        if (a == "--shear") { o.shear = true; continue; }
        if (a == "--volume") {
            if (!next(v) || !parseNumber(v, d) || d < 0 || d > 64 || d != std::floor(d)) return false;
            o.volume = static_cast<int>(d);
            continue;
        }
        if (a == "--connect") {
            if (!next(v)) return false;
            const std::size_t c = v.rfind(':');
            if (c == std::string::npos || !parseNumber(v.substr(c + 1), d) || d < 1 || d > 65535 || d != std::floor(d))
                return false;
            o.host = v.substr(0, c);
            o.port = static_cast<int>(d);
            continue;
        }
        if (a == "--token") {
            if (!next(v) || v.size() > 128) return false;
            for (char ch : v)
                if (!std::isalnum(static_cast<unsigned char>(ch)) && ch != '-' && ch != '_') return false;
            o.token = v;
            continue;
        }
        if (a == "--fps") {
            if (!next(v) || !parseNumber(v, d) || d < 1 || d > 60) return false;
            o.fps = d;
            continue;
        }
        if (a == "--axis") {
            if (!next(v) || (v != "x" && v != "y" && v != "z")) return false;
            o.axis = v[0] - 'x';
            continue;
        }
        if (a == "--position") {
            if (!next(v) || !parseNumber(v, d)) return false;
            o.hasPosition = true;
            o.position = d;
            continue;
        }
        if (a == "--quantity") {
            if (!next(v)) return false;
            if (v == "speed") o.quantity = FOILCFD_SLICE_SPEED;
            else if (v == "pressure") o.quantity = FOILCFD_SLICE_PRESSURE;
            else if (v == "vorticity") o.quantity = FOILCFD_SLICE_VORTICITY;
            else if (v == "q") o.quantity = FOILCFD_SLICE_Q;
            else return false;
            continue;
        }
        if (a == "--max-pixels") {
            if (!next(v) || !parseNumber(v, d) || d < 32 || d > 1024 || d != std::floor(d)) return false;
            o.maxPixels = static_cast<int>(d);
            continue;
        }
        if (!a.empty() && a[0] != '-' && o.casePath.empty()) { o.casePath = a; continue; }
        return false;
    }
    return !o.casePath.empty();
}

/// @brief The solver loop. Throws RunError on a library refusal; returns
/// the exit code.
int runLive(const Options& opt, const CaseSpec& cs, Outbox& out, Inbox& in) {
    // ---- build ----
    if (foilcfd_abi_version() != FOILCFD_ABI_VERSION)
        throw RunError("library ABI " + std::to_string(foilcfd_abi_version()) + " does not match this tool's "
                       + std::to_string(FOILCFD_ABI_VERSION));
    RunState rs;
    rs.cs = &cs;
    rs.fps = opt.fps;
    rs.sim = createSim(cs);
    // RAII close: the device memory is freed on every way out of this function.
    struct Closer { foilcfd_sim* s; ~Closer() { foilcfd_destroy(s); } } closer{rs.sim};
    foilcfd_sim* sim = rs.sim;
    check(foilcfd_step(sim, 0), sim, "build");
    rs.info.struct_size = sizeof(rs.info);
    check(foilcfd_get_info(sim, &rs.info), sim, "info");
    rs.speeds.rotorManual.assign(cs.specs.size(), false);
    rs.speeds.rotorOmega.assign(cs.specs.size(), 0.0);
    rs.speeds.inflow = cs.inflowLen;
    if (cs.inflowLen > 0.0)
        for (int q = 0; q < 3; ++q) rs.groundUnit[q] = cs.groundVel[q] / cs.inflowLen;

    // ---- surfaces: every STL body, armed so each step call measures it ----
    std::vector<Surface> surfaces;
    if (opt.surface)
        for (std::size_t i = 0; i < cs.specs.size(); ++i) {
            if (cs.specs[i].model != kSpecStl) continue;
            surfaces.emplace_back();
            loadSurface(sim, static_cast<std::int32_t>(i), surfaces.back(), true);
        }

    // ---- the first plane: command line, else the case's preview, else defaults ----
    const PreviewSpec& pv = cs.preview;
    rs.slice.axis = opt.axis >= 0 ? opt.axis : pv.on ? pv.axis : 2;
    rs.slice.quantity = opt.quantity >= 0 ? opt.quantity : pv.on ? pv.quantity : FOILCFD_SLICE_SPEED;
    rs.slice.maxPixels = opt.maxPixels > 0 ? opt.maxPixels : pv.on ? pv.maxPixels : 256;
    rs.slice.velocity = opt.velocity;
    rs.slice.shear = opt.shear;
    const double pos = opt.hasPosition         ? opt.position
                       : pv.on && pv.hasPosition ? pv.positionM
                                                 : defaultPosition(sim, cs, rs.info, rs.slice.axis);
    placeSlice(rs.slice, rs.info, cs.cfg, pos);
    // ---- the volume's stride: always fixed (the hello names it), sent only
    //      when asked for ----
    placeVolume(rs.slice, rs.info, opt.volume > 0 ? opt.volume : 0);
    rs.slice.volume = opt.volume >= 0;

    // ---- hello, then ready ----
    postControl(out, kKindHello, helloJson(cs, rs.info, rs.slice, surfaces, false));
    if (!opt.quiet)
        std::fprintf(stderr, "[foilcfd] live: %d x %d x %d cells of %.4g m on %s, dt %.4g s\n", rs.info.nx,
                     rs.info.ny, rs.info.nz, rs.info.cell_size_m, rs.info.device_name, rs.info.time_step_s);

    // ---- the loop ----
    std::vector<std::uint16_t> pixels;
    std::vector<std::uint16_t> volumeBuf; // the volume's five planes, reused frame after frame
    double lastVolumeAt = -1.0;           // wall time of the last frame that carried the volume
    double volumeS = 0.0;                 // smoothed cost of a frame with the volume [s]
    std::size_t volumeBytes = 0;          // the last such frame's payload [bytes]
    std::size_t plainBytes = 0;           // the last frame's payload without it [bytes]
    std::string frameBuf;
    std::vector<std::string> batch;
    std::uint32_t linesLost = 0;   // commands the reader dropped since the last batch
    FrameStats st;
    double stepsPerS = 0.0;        // smoothed
    double captureS = 0.0;         // smoothed cost of one frame
    double congestion = 1.0;       // > 1 while the viewer cannot keep up
    std::uint32_t droppedSeen = 0;
    double nextFrame = nowS();
    double lastLog = nowS();
    std::int64_t chunk = 4;        // grows from the last call's time (nextChunk)
    std::int64_t lastChunk = 0;    // steps of the last foilcfd_step call
    double lastTookS = 0.0;        // wall time that call took [s]
    // ---- the pace's account: simulated seconds earned at rs.pace and not yet
    //      stepped (live_frames.h PaceClock) ----
    foilcfd::live::PaceClock pace;
    pace.reset(nowS());
    applyTables(rs, 0.0);
    auto capture = [&](bool still) {
        const double c0 = nowS();
        // ---- a paced run reports the steps it is held to, not the card's
        //      throughput (the viewer's "x real time" reads this) ----
        st.stepsPerS = rs.pace > 0.0 && rs.info.time_step_s > 0.0 ? std::min(stepsPerS, rs.pace / rs.info.time_step_s)
                                                                    : stepsPerS;
        st.framesPerS = out.framesPerS.load();
        st.inflowMs = rs.speeds.inflow;
        st.flags = still ? kFlagPaused : 0u;
        st.dropped = out.dropped.load();
        // ---- the volume rides at most one frame per kVolumeMinIntervalS (a
        //      still always carries it: a paused picture should be whole) ----
        st.volume = rs.slice.volume && (still || lastVolumeAt < 0.0 || c0 - lastVolumeAt >= kVolumeMinIntervalS);
        buildFrame(sim, cs, rs.info, rs.slice, pixels, surfaces, st, frameBuf, &volumeBuf);
        if (st.volume) lastVolumeAt = c0;
        (st.volume ? volumeBytes : plainBytes) = frameBuf.size();
        ++st.index;
        postFrame(out, frameBuf);
        // ---- every frame's cost feeds the capture budget, the volume's with
        //      it, so frames thin out by themselves when the volume is dear ----
        const double cost = nowS() - c0;
        captureS = captureS > 0.0 ? captureS + 0.2 * (cost - captureS) : cost;
        if (st.volume) volumeS = volumeS > 0.0 ? volumeS + 0.2 * (cost - volumeS) : cost;
    };
    while (!rs.quit) {
        // ---- the viewer gone: stop ----
        if (out.broken.load()) break;
        // ---- commands since the last chunk ----
        {
            std::unique_lock<std::mutex> lk(in.m);
            if (rs.paused && in.lines.empty() && !in.ended && !rs.stillDirty)
                in.cv.wait_for(lk, std::chrono::milliseconds(250));
            batch.assign(std::make_move_iterator(in.lines.begin()), std::make_move_iterator(in.lines.end()));
            in.lines.clear();
            linesLost = in.droppedLines;
            in.droppedLines = 0;
            if (in.ended && batch.empty()) rs.quit = true;
        }
        // ---- commands lost to a full queue are said, once per batch ----
        if (linesLost > 0)
            postControl(out, kKindEvent,
                        eventJson("error", "", std::to_string(linesLost) + " command line(s) were dropped: more than "
                                                   + std::to_string(kMaxCommands) + " waited at once"));
        for (const std::string& line : batch) {
            if (rs.quit) break;
            try {
                doCommand(rs, out, line);
            } catch (const RunError& e) {
                // A refused speed is the command's problem, not the run's.
                postControl(out, kKindEvent, eventJson("error", line, e.what()));
            }
        }
        if (rs.quit) break;
        // ---- paused: hold still, but show a changed plane ----
        if (rs.paused) {
            if (rs.stillDirty) {
                capture(true);
                rs.stillDirty = false;
            }
            rs.paceReset = true;
            continue;
        }
        rs.stillDirty = false;

        // ---- one chunk, sized so it lasts about a frame (never past kMaxChunkS) ----
        const double interval = std::max(congestion / rs.fps, captureS / kCaptureShare);
        const double target = std::min(interval, kMaxChunkS);
        // ---- from the last call's own length and time, never from the
        //      smoothed rate rounded: a call's fixed part (the loads and the
        //      armed surfaces, measured at its end) once held the chunk at 3
        //      steps where 44 filled the target (live_frames.h nextChunk) ----
        if (lastChunk > 0) chunk = nextChunk(lastChunk, lastTookS, target);
        const double dtS = rs.info.time_step_s;

        // ---- the pace: the steps this much real time has earned. None yet:
        //      wait for the next one (or the next frame, which still goes out
        //      on time with the same state, so slow motion stays smooth), with
        //      the commands looked at every kPaceWaitS ----
        if (rs.pace > 0.0 && dtS > 0.0) {
            const double pNow = nowS();
            if (rs.paceReset) {
                pace.reset(pNow);
                rs.paceReset = false;
            }
            const std::int64_t earned = pace.earn(pNow, rs.pace, dtS, kPaceCatchUpS);
            if (earned < 1) {
                if (pNow >= nextFrame) {
                    capture(false);
                    nextFrame += std::max(congestion / rs.fps, captureS / kCaptureShare);
                    if (nextFrame < pNow) nextFrame = pNow;
                }
                const double wait = std::clamp(std::min(pace.untilStep(rs.pace, dtS), nextFrame - pNow), 0.0, kPaceWaitS);
                std::unique_lock<std::mutex> lk(in.m);
                if (in.lines.empty() && !in.ended) in.cv.wait_for(lk, std::chrono::duration<double>(wait));
                continue;
            }
            chunk = std::min(chunk, earned);
            pace.spend(chunk, dtS);
        } else {
            rs.paceReset = true;
        }
        foilcfd_info pre{};
        pre.struct_size = sizeof(pre);
        check(foilcfd_get_info(sim, &pre), sim, "info");
        applyTables(rs, (static_cast<double>(pre.steps) + 0.5 * static_cast<double>(chunk)) * dtS);
        const double t0 = nowS();
        const foilcfd_status s = foilcfd_step(sim, chunk);
        if (s == FOILCFD_ERR_DIVERGED) {
            postControl(out, kKindEvent, eventJson("diverged", "", foilcfd_last_error(sim)));
            if (!opt.quiet) std::fprintf(stderr, "[foilcfd] live: %s\n", foilcfd_last_error(sim));
            return 1;
        }
        check(s, sim, "step");
        const double took = nowS() - t0;
        lastChunk = chunk;
        lastTookS = took;
        if (took > 0.0) {
            const double inst = static_cast<double>(chunk) / took;
            stepsPerS = stepsPerS > 0.0 ? stepsPerS + 0.2 * (inst - stepsPerS) : inst;
        }

        // ---- a frame when one is due; thin out while the viewer lags ----
        const double now = nowS();
        if (now >= nextFrame) {
            const std::uint32_t d = out.dropped.load();
            congestion = d > droppedSeen ? std::min(8.0, congestion * 1.25) : std::max(1.0, congestion * 0.95);
            droppedSeen = d;
            capture(false);
            nextFrame += std::max(congestion / rs.fps, captureS / kCaptureShare);
            if (nextFrame < now) nextFrame = now;
        }
        if (!opt.quiet && now - lastLog >= 2.0) {
            lastLog = now;
            std::fprintf(stderr, "[foilcfd] live: step %lld, %.0f steps/s, %.1f frames/s, %u dropped\n",
                         static_cast<long long>(pre.steps + chunk), stepsPerS, out.framesPerS.load(),
                         static_cast<unsigned>(out.dropped.load()));
            if (rs.slice.volume)
                std::fprintf(stderr,
                             "[foilcfd] live: volume stride %d, frame %.2f ms with it (%zu bytes), %.2f ms mean "
                             "capture, %zu bytes without\n",
                             rs.slice.volumeStride, 1000.0 * volumeS, volumeBytes, 1000.0 * captureS, plainBytes);
            std::fflush(stderr);
        }
    }
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    // ---- arguments ----------------------------------------------------------
    Options opt;
    int exitNow = -1;
    const bool okArgs = parseArgs(argc, argv, opt, exitNow);
    if (exitNow >= 0) return exitNow;
    if (!okArgs) {
        std::fprintf(stderr,
                     "usage: foilcfd_live <case.json> [--connect 127.0.0.1:<port> --token <t>] [--fps n] "
                     "[--axis x|y|z] [--position m] [--quantity speed|pressure|vorticity|q] [--max-pixels n] "
                     "[--no-surface] [--no-velocity] [--shear] [--volume stride] [--quiet]\n");
        return 2;
    }

    // ---- the case (exit 2 when it is not one) --------------------------------
    CaseSpec cs;
    try {
        parseCase(fs::path(reinterpret_cast<const char8_t*>(opt.casePath.c_str())), cs);
    } catch (const CaseError& e) {
        std::fprintf(stderr, "[foilcfd] invalid case: %s\n", e.what());
        return 2;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[foilcfd] invalid case: %s\n", e.what());
        return 2;
    }

    // ---- the transport --------------------------------------------------------
    std::unique_ptr<Transport> t;
    if (!opt.host.empty()) {
        auto s = std::make_unique<SocketTransport>();
        const std::string why = s->open(opt.host, opt.port, opt.token);
        if (!why.empty()) {
            std::fprintf(stderr, "[foilcfd] live: %s\n", why.c_str());
            return 2;
        }
        t = std::move(s);
    } else {
        t = std::make_unique<StdioTransport>();
    }

    // ---- threads: writer and reader around the solver --------------------------
    Outbox out;
    Inbox in;
    std::thread writer(writerLoop, std::ref(out), std::ref(*t));
    std::thread reader(readerLoop, std::ref(in), std::ref(*t));
    int code = 0;
    try {
        code = runLive(opt, cs, out, in);
    } catch (const CaseError& e) {
        postControl(out, kKindEvent, eventJson("error", "", std::string("invalid case: ") + e.what()));
        std::fprintf(stderr, "[foilcfd] invalid case: %s\n", e.what());
        code = 2;
    } catch (const std::exception& e) {
        postControl(out, kKindEvent, eventJson("error", "", e.what()));
        std::fprintf(stderr, "[foilcfd] live: %s\n", e.what());
        code = 1;
    }
    // The simulation is destroyed by now (runLive's closer): the card is free
    // before the stream says goodbye.
    postControl(out, kKindEvent, eventJson("bye"));

    // ---- drain the writer for a moment, then cut the transport ----------------
    {
        std::unique_lock<std::mutex> lk(out.m);
        out.closing = true;
        out.cv.notify_all();
        out.cv.wait_for(lk, std::chrono::duration<double>(kDrainS), [&] { return out.done; });
    }
    t->abort();
    {
        std::unique_lock<std::mutex> lk(out.m);
        out.cv.wait_for(lk, std::chrono::duration<double>(0.5), [&] { return out.done; });
    }
    const bool writerDone = [&] {
        std::lock_guard<std::mutex> lk(out.m);
        return out.done;
    }();
    if (writerDone) writer.join();
    else writer.detach(); // a stdout nobody reads: the process exit ends it
    // The reader may sit in a blocking read of stdin nobody closes; the
    // process exit ends it.
    reader.detach();
    if (!opt.quiet) std::fprintf(stderr, "[foilcfd] live: stopped (%d)\n", code);
    std::fflush(stderr);
    // Leave without running static destructors under threads still blocked
    // in I/O: everything that matters (the device) was released above.
    std::_Exit(code);
}
