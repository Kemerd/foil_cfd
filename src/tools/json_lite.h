/**
 * @file json_lite.h
 * @brief A small, strict JSON reader and writer for the foilcfd_run case and
 *        result files. Header-only; no third-party code (plan section 2).
 *
 * FoilCFD - PolyForm Noncommercial 1.0.0 - see LICENSE
 *
 * Reader: RFC 8259 grammar, UTF-8 input, \uXXXX escapes (surrogate pairs
 * folded to one code point), a nesting cap so a hostile file cannot blow the
 * stack, and errors that name the line and column. Objects keep their key
 * order (a vector of pairs), which also keeps the writer's output stable.
 * Writer: compact or indented, numbers as integers when they are whole and
 * small enough, otherwise with 10 significant digits.
 */
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace foilcfd {
namespace json {

/// @brief One JSON value. Kind decides which member is meaningful.
struct Value {
    enum class Kind { Null, Bool, Number, String, Array, Object };
    Kind kind = Kind::Null;
    bool        b = false;
    double      n = 0.0;
    std::string s;
    std::vector<Value> a;
    std::vector<std::pair<std::string, Value>> o;

    // ---- construction helpers ----
    static Value null() { return Value{}; }
    static Value boolean(bool v) { Value r; r.kind = Kind::Bool; r.b = v; return r; }
    static Value number(double v) { Value r; r.kind = Kind::Number; r.n = v; return r; }
    static Value string(std::string v) { Value r; r.kind = Kind::String; r.s = std::move(v); return r; }
    static Value array() { Value r; r.kind = Kind::Array; return r; }
    static Value object() { Value r; r.kind = Kind::Object; return r; }

    // ---- queries ----
    bool isNull() const { return kind == Kind::Null; }
    bool isBool() const { return kind == Kind::Bool; }
    bool isNumber() const { return kind == Kind::Number; }
    bool isString() const { return kind == Kind::String; }
    bool isArray() const { return kind == Kind::Array; }
    bool isObject() const { return kind == Kind::Object; }

    /// @brief Member lookup; nullptr when absent or not an object.
    const Value* find(const std::string& key) const {
        if (kind != Kind::Object) return nullptr;
        for (const auto& kv : o)
            if (kv.first == key) return &kv.second;
        return nullptr;
    }

    /// @brief Append a member (objects) and return a reference to it.
    Value& set(const std::string& key, Value v) {
        kind = Kind::Object;
        for (auto& kv : o)
            if (kv.first == key) { kv.second = std::move(v); return kv.second; }
        o.emplace_back(key, std::move(v));
        return o.back().second;
    }

    /// @brief Append an element (arrays).
    Value& push(Value v) {
        kind = Kind::Array;
        a.push_back(std::move(v));
        return a.back();
    }
};

/// @brief Parse failure with a position.
struct ParseError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

namespace detail {

/// Deepest nesting the reader accepts (case files are a few levels deep).
inline constexpr int kMaxDepth = 64;

/// @brief Recursive-descent reader over a UTF-8 buffer.
class Reader {
public:
    explicit Reader(const std::string& text) : t_(text) {}

    Value parseDocument() {
        skipWs();
        Value v = parseValue(0);
        skipWs();
        if (i_ != t_.size()) fail("unexpected text after the JSON value");
        return v;
    }

private:
    const std::string& t_;
    std::size_t i_ = 0;

    [[noreturn]] void fail(const std::string& what) const {
        // Line and column of the failure point, 1-based.
        std::size_t line = 1, col = 1;
        for (std::size_t k = 0; k < i_ && k < t_.size(); ++k) {
            if (t_[k] == '\n') { ++line; col = 1; } else { ++col; }
        }
        throw ParseError("JSON error at line " + std::to_string(line) + ", column "
                         + std::to_string(col) + ": " + what);
    }

    void skipWs() {
        while (i_ < t_.size()) {
            const char c = t_[i_];
            if (c == ' ' || c == '\t' || c == '\n' || c == '\r') ++i_;
            else break;
        }
    }

    bool consume(const char* word) {
        std::size_t k = 0;
        while (word[k]) {
            if (i_ + k >= t_.size() || t_[i_ + k] != word[k]) return false;
            ++k;
        }
        i_ += k;
        return true;
    }

    Value parseValue(int depth) {
        if (depth > kMaxDepth) fail("nesting is deeper than 64 levels");
        if (i_ >= t_.size()) fail("unexpected end of input");
        const char c = t_[i_];
        if (c == '{') return parseObject(depth);
        if (c == '[') return parseArray(depth);
        if (c == '"') return Value::string(parseString());
        if (c == 't') { if (consume("true")) return Value::boolean(true); fail("bad literal"); }
        if (c == 'f') { if (consume("false")) return Value::boolean(false); fail("bad literal"); }
        if (c == 'n') { if (consume("null")) return Value::null(); fail("bad literal"); }
        if (c == '-' || (c >= '0' && c <= '9')) return Value::number(parseNumber());
        fail(std::string("unexpected character '") + c + "'");
    }

    Value parseObject(int depth) {
        Value v = Value::object();
        ++i_; // '{'
        skipWs();
        if (i_ < t_.size() && t_[i_] == '}') { ++i_; return v; }
        for (;;) {
            skipWs();
            if (i_ >= t_.size() || t_[i_] != '"') fail("expected a quoted key");
            std::string key = parseString();
            skipWs();
            if (i_ >= t_.size() || t_[i_] != ':') fail("expected ':' after a key");
            ++i_;
            skipWs();
            if (v.find(key)) fail("duplicate key \"" + key + "\"");
            v.o.emplace_back(std::move(key), parseValue(depth + 1));
            skipWs();
            if (i_ < t_.size() && t_[i_] == ',') { ++i_; continue; }
            if (i_ < t_.size() && t_[i_] == '}') { ++i_; return v; }
            fail("expected ',' or '}' in an object");
        }
    }

    Value parseArray(int depth) {
        Value v = Value::array();
        ++i_; // '['
        skipWs();
        if (i_ < t_.size() && t_[i_] == ']') { ++i_; return v; }
        for (;;) {
            skipWs();
            v.a.push_back(parseValue(depth + 1));
            skipWs();
            if (i_ < t_.size() && t_[i_] == ',') { ++i_; continue; }
            if (i_ < t_.size() && t_[i_] == ']') { ++i_; return v; }
            fail("expected ',' or ']' in an array");
        }
    }

    double parseNumber() {
        // Validate the RFC 8259 number grammar, then hand the span to strtod.
        const std::size_t start = i_;
        if (t_[i_] == '-') ++i_;
        if (i_ >= t_.size()) fail("bad number");
        if (t_[i_] == '0') ++i_;
        else if (t_[i_] >= '1' && t_[i_] <= '9') { while (i_ < t_.size() && isDigit(t_[i_])) ++i_; }
        else fail("bad number");
        if (i_ < t_.size() && t_[i_] == '.') {
            ++i_;
            if (i_ >= t_.size() || !isDigit(t_[i_])) fail("bad fraction");
            while (i_ < t_.size() && isDigit(t_[i_])) ++i_;
        }
        if (i_ < t_.size() && (t_[i_] == 'e' || t_[i_] == 'E')) {
            ++i_;
            if (i_ < t_.size() && (t_[i_] == '+' || t_[i_] == '-')) ++i_;
            if (i_ >= t_.size() || !isDigit(t_[i_])) fail("bad exponent");
            while (i_ < t_.size() && isDigit(t_[i_])) ++i_;
        }
        const std::string span = t_.substr(start, i_ - start);
        const double v = std::strtod(span.c_str(), nullptr);
        if (!std::isfinite(v)) fail("number out of range");
        return v;
    }

    static bool isDigit(char c) { return c >= '0' && c <= '9'; }

    unsigned hex4() {
        if (i_ + 4 > t_.size()) fail("short \\u escape");
        unsigned v = 0;
        for (int k = 0; k < 4; ++k) {
            const char c = t_[i_++];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= static_cast<unsigned>(c - '0');
            else if (c >= 'a' && c <= 'f') v |= static_cast<unsigned>(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= static_cast<unsigned>(c - 'A' + 10);
            else fail("bad hex digit in \\u escape");
        }
        return v;
    }

    static void appendUtf8(std::string& out, unsigned cp) {
        if (cp < 0x80) out += static_cast<char>(cp);
        else if (cp < 0x800) {
            out += static_cast<char>(0xC0 | (cp >> 6));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else if (cp < 0x10000) {
            out += static_cast<char>(0xE0 | (cp >> 12));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        } else {
            out += static_cast<char>(0xF0 | (cp >> 18));
            out += static_cast<char>(0x80 | ((cp >> 12) & 0x3F));
            out += static_cast<char>(0x80 | ((cp >> 6) & 0x3F));
            out += static_cast<char>(0x80 | (cp & 0x3F));
        }
    }

    std::string parseString() {
        std::string out;
        ++i_; // opening quote
        for (;;) {
            if (i_ >= t_.size()) fail("unterminated string");
            const char c = t_[i_++];
            if (c == '"') return out;
            if (static_cast<unsigned char>(c) < 0x20) fail("control character in a string");
            if (c != '\\') { out += c; continue; }
            if (i_ >= t_.size()) fail("unterminated escape");
            const char e = t_[i_++];
            switch (e) {
                case '"': out += '"'; break;
                case '\\': out += '\\'; break;
                case '/': out += '/'; break;
                case 'b': out += '\b'; break;
                case 'f': out += '\f'; break;
                case 'n': out += '\n'; break;
                case 'r': out += '\r'; break;
                case 't': out += '\t'; break;
                case 'u': {
                    unsigned cp = hex4();
                    // Surrogate pair: a high surrogate must be followed by a low one.
                    if (cp >= 0xD800 && cp <= 0xDBFF) {
                        if (i_ + 2 > t_.size() || t_[i_] != '\\' || t_[i_ + 1] != 'u')
                            fail("lone high surrogate");
                        i_ += 2;
                        const unsigned lo = hex4();
                        if (lo < 0xDC00 || lo > 0xDFFF) fail("bad low surrogate");
                        cp = 0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00);
                    } else if (cp >= 0xDC00 && cp <= 0xDFFF) {
                        fail("lone low surrogate");
                    }
                    appendUtf8(out, cp);
                    break;
                }
                default: fail("unknown escape");
            }
        }
    }
};

/// @brief Append a JSON string literal with the mandatory escapes.
inline void writeString(std::string& out, const std::string& s) {
    out += '"';
    for (const char ch : s) {
        const auto c = static_cast<unsigned char>(ch);
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof buf, "\\u%04x", c);
                    out += buf;
                } else {
                    out += ch; // UTF-8 bytes pass through unchanged
                }
        }
    }
    out += '"';
}

/// @brief Append a number: whole values as integers, the rest at 10 digits.
/// Non-finite numbers are not JSON; they become null.
inline void writeNumber(std::string& out, double v) {
    if (!std::isfinite(v)) { out += "null"; return; }
    char buf[40];
    if (std::fabs(v) < 9.0e15 && v == std::floor(v))
        std::snprintf(buf, sizeof buf, "%lld", static_cast<long long>(v));
    else
        std::snprintf(buf, sizeof buf, "%.10g", v);
    out += buf;
}

inline void writeValue(std::string& out, const Value& v, int indent, int level) {
    auto newline = [&](int lv) {
        if (indent <= 0) return;
        out += '\n';
        out.append(static_cast<std::size_t>(indent * lv), ' ');
    };
    switch (v.kind) {
        case Value::Kind::Null: out += "null"; break;
        case Value::Kind::Bool: out += v.b ? "true" : "false"; break;
        case Value::Kind::Number: writeNumber(out, v.n); break;
        case Value::Kind::String: writeString(out, v.s); break;
        case Value::Kind::Array: {
            out += '[';
            // Arrays of plain numbers stay on one line (vectors, histories).
            bool flat = true;
            for (const Value& e : v.a) flat = flat && e.isNumber();
            for (std::size_t k = 0; k < v.a.size(); ++k) {
                if (k) out += flat && indent > 0 ? ", " : ",";
                if (!flat) newline(level + 1);
                writeValue(out, v.a[k], indent, level + 1);
            }
            if (!flat && !v.a.empty()) newline(level);
            out += ']';
            break;
        }
        case Value::Kind::Object: {
            out += '{';
            for (std::size_t k = 0; k < v.o.size(); ++k) {
                if (k) out += ',';
                newline(level + 1);
                writeString(out, v.o[k].first);
                out += indent > 0 ? ": " : ":";
                writeValue(out, v.o[k].second, indent, level + 1);
            }
            if (!v.o.empty()) newline(level);
            out += '}';
            break;
        }
    }
}

} // namespace detail

/// @brief Parse a whole JSON document. Throws ParseError.
inline Value parse(const std::string& text) {
    // Tolerate (and drop) a UTF-8 byte-order mark: Windows editors add one.
    if (text.size() >= 3 && static_cast<unsigned char>(text[0]) == 0xEF
        && static_cast<unsigned char>(text[1]) == 0xBB && static_cast<unsigned char>(text[2]) == 0xBF) {
        const std::string rest = text.substr(3);
        return detail::Reader(rest).parseDocument();
    }
    return detail::Reader(text).parseDocument();
}

/// @brief Serialize; @p indent 0 gives one compact line.
inline std::string dump(const Value& v, int indent = 2) {
    std::string out;
    detail::writeValue(out, v, indent, 0);
    return out;
}

} // namespace json
} // namespace foilcfd
