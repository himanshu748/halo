#pragma once

#include <charconv>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>

namespace bpe_json {
using View = std::string_view;
using Object = std::unordered_map<std::string, View>;

inline void require(bool condition) {
    if (!condition) throw std::invalid_argument("Unsupported tokenizer JSON");
}

class Reader {
    View text;
    size_t pos = 0;

    void whitespace() {
        while (pos < text.size() && View(" \t\r\n").find(text[pos]) != View::npos) ++pos;
    }

    unsigned hex4() {
        unsigned value = 0;
        require(text.size() - pos >= 4);
        for (unsigned i = 0; i < 4; ++i) {
            const char ch = text[pos++];
            require((ch >= '0' && ch <= '9') || (ch >= 'a' && ch <= 'f') || (ch >= 'A' && ch <= 'F'));
            value = (value << 4) | (ch <= '9' ? ch - '0' : (ch | 32) - 'a' + 10);
        }
        return value;
    }

    static void utf8(std::string& out, unsigned code) {
        if (code < 0x80) {
            out.push_back(static_cast<char>(code));
        } else {
            const unsigned tails = code < 0x800 ? 1 : code < 0x10000 ? 2 : 3;
            out.push_back(static_cast<char>((0xff << (7 - tails)) | (code >> (6 * tails))));
            for (unsigned i = tails; i-- > 0;) out.push_back(static_cast<char>(0x80 | ((code >> (6 * i)) & 63)));
        }
    }

    void string_body(std::string* out) {
        const auto start = pos;
        for (auto segment = start; pos < text.size();) {
            const unsigned char ch = text[pos++];
            require(ch >= 0x20);
            if (ch == '"' || ch == '\\') {
                if (out) out->append(text.substr(segment, pos - segment - 1));
                if (ch == '"') return;
                require(pos < text.size());
                const char escape = text[pos++];
                if (escape == 'u') {
                    unsigned code = hex4();
                    if (code >= 0xd800 && code <= 0xdbff) {
                        require(text.substr(pos, 2) == "\\u");
                        pos += 2;
                        const auto low = hex4();
                        require(low >= 0xdc00 && low <= 0xdfff);
                        code = 0x10000 + ((code - 0xd800) << 10) + low - 0xdc00;
                    }
                    require(code < 0xd800 || code > 0xdfff);
                    if (out) utf8(*out, code);
                } else {
                    const auto i = View("\\\"/bfnrt").find(escape);
                    require(i != View::npos);
                    if (out) out->push_back("\\\"/\b\f\n\r\t"[i]);
                }
                segment = pos;
            }
        }
        require(false);
    }

public:
    explicit Reader(View text) : text(text) {}

    bool take(char ch) {
        whitespace();
        if (pos == text.size() || text[pos] != ch) return false;
        ++pos;
        return true;
    }

    bool done() {
        whitespace();
        return pos == text.size();
    }

    bool digits() {
        const auto start = pos;
        while (pos < text.size() && text[pos] >= '0' && text[pos] <= '9') ++pos;
        return pos != start;
    }

    std::string string() {
        require(take('"'));
        std::string result;
        string_body(&result);
        return result;
    }

    View value(unsigned depth = 0) {
        require(depth < 64);
        whitespace();
        const auto start = pos;
        if (take('"')) {
            string_body(nullptr);
        } else if (take('{')) {
            if (!take('}')) {
                do {
                    require(take('"'));
                    string_body(nullptr);
                    require(take(':'));
                    value(depth + 1);
                } while (take(','));
                require(take('}'));
            }
        } else if (take('[')) {
            if (!take(']')) {
                do { value(depth + 1); } while (take(','));
                require(take(']'));
            }
        } else if (text.substr(pos, 4) == "null" || text.substr(pos, 4) == "true") {
            pos += 4;
        } else if (text.substr(pos, 5) == "false") {
            pos += 5;
        } else {
            if (pos < text.size() && text[pos] == '-') ++pos;
            if (pos < text.size() && text[pos] == '0') ++pos;
            else require(digits());
            if (pos < text.size() && text[pos] == '.') {
                ++pos;
                require(digits());
            }
            if (pos < text.size() && (text[pos] == 'e' || text[pos] == 'E')) {
                ++pos;
                if (pos < text.size() && (text[pos] == '+' || text[pos] == '-')) ++pos;
                require(digits());
            }
        }
        return text.substr(start, pos - start);
    }
};

template<class Visit>
void fields(View text, Visit visit) {
    Reader json(text);
    require(json.take('{'));
    if (!json.take('}')) {
        do {
            auto name = json.string();
            require(json.take(':'));
            visit(std::move(name), json.value());
        } while (json.take(','));
        require(json.take('}'));
    }
    require(json.done());
}

inline Object object(View text) {
    Object result;
    fields(text, [&](std::string key, View value) { require(result.emplace(std::move(key), value).second); });
    return result;
}

template<class Visit>
void items(View text, Visit visit) {
    Reader json(text);
    require(json.take('['));
    if (!json.take(']')) {
        do { visit(json.value()); } while (json.take(','));
        require(json.take(']'));
    }
    require(json.done());
}

inline std::string string(View text) {
    Reader json(text);
    auto result = json.string();
    require(json.done());
    return result;
}

inline uint32_t id(View text) {
    uint32_t n;
    const auto parsed = std::from_chars(text.data(), text.data() + text.size(), n);
    require(parsed.ec == std::errc{} && parsed.ptr == text.data() + text.size() && n < (1U << 31));
    return n;
}
}
