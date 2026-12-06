#include "fast_bpe_unicode.h"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

namespace {

static constexpr uint32_t NO_RANK = 0xFFFFFFFFu;

static constexpr std::string_view O200K_REGEX =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "\\p{N}{1,3}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|"
    "\\s*[\\r\\n]+|"
    "\\s+(?!\\S)|"
    "\\s+";

// Fast 64-bit hash for short byte slices (wyhash-style mix).
static inline uint64_t hash_bytes(const uint8_t* p, size_t len) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (len * 0xbf58476d1ce4e5b9ULL);
    while (len >= 8) {
        uint64_t v;
        std::memcpy(&v, p, 8);
        h ^= v;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 31;
        p += 8;
        len -= 8;
    }
    uint64_t tail = 0;
    if (len >= 4) {
        uint32_t v;
        std::memcpy(&v, p, 4);
        tail = v;
        p += 4;
        len -= 4;
        for (size_t i = 0; i < len; ++i) {
            tail |= static_cast<uint64_t>(p[i]) << (32 + i * 8);
        }
    } else {
        for (size_t i = 0; i < len; ++i) {
            tail |= static_cast<uint64_t>(p[i]) << (i * 8);
        }
    }
    h ^= tail;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

struct VocabSlot {
    uint32_t hash32;
    uint32_t offset;
    uint32_t len;
    uint32_t rank;  // NO_RANK => empty
};

struct SpecialToken {
    std::string content;
    int32_t id;
};

struct FastBpeEngine {
    uint32_t byte_rank[256];
    uint32_t pair_rank[65536];
    std::vector<uint8_t> arena;
    std::vector<VocabSlot> table;
    uint32_t mask = 0;

    std::vector<SpecialToken> specials;
    uint8_t special_first_byte[256] = {};
    bool has_common_prefix2 = false;
    uint8_t prefix2[2] = {0, 0};

    FastBpeEngine() {
        for (int i = 0; i < 256; ++i) byte_rank[i] = NO_RANK;
        for (int i = 0; i < 65536; ++i) pair_rank[i] = NO_RANK;
    }

    void init_table(size_t expected_entries) {
        size_t cap = 1024;
        while (cap < expected_entries * 2 + expected_entries / 2) cap <<= 1;
        table.assign(cap, VocabSlot{0, 0, 0, NO_RANK});
        mask = static_cast<uint32_t>(cap - 1);
    }

    inline void insert_token(const uint8_t* data, uint32_t len, uint32_t rank) {
        if (len == 1) {
            byte_rank[data[0]] = rank;
            return;
        }
        if (len == 2) {
            pair_rank[(static_cast<uint32_t>(data[0]) << 8) | data[1]] = rank;
            return;
        }
        uint32_t offset = static_cast<uint32_t>(arena.size());
        arena.insert(arena.end(), data, data + len);
        uint64_t h = hash_bytes(data, len);
        uint32_t h32 = static_cast<uint32_t>(h >> 32);
        uint32_t idx = static_cast<uint32_t>(h) & mask;
        while (table[idx].rank != NO_RANK) {
            idx = (idx + 1) & mask;
        }
        table[idx] = VocabSlot{h32, offset, len, rank};
    }

    inline uint32_t lookup(const uint8_t* data, uint32_t len) const {
        if (len == 1) return byte_rank[data[0]];
        if (len == 2) return pair_rank[(static_cast<uint32_t>(data[0]) << 8) | data[1]];
        uint64_t h = hash_bytes(data, len);
        uint32_t h32 = static_cast<uint32_t>(h >> 32);
        uint32_t idx = static_cast<uint32_t>(h) & mask;
        const VocabSlot* slots = table.data();
        const uint8_t* base = arena.data();
        while (true) {
            const VocabSlot& s = slots[idx];
            if (s.rank == NO_RANK) return NO_RANK;
            if (s.hash32 == h32 && s.len == len && std::memcmp(base + s.offset, data, len) == 0) {
                return s.rank;
            }
            idx = (idx + 1) & mask;
        }
    }

    void finalize_specials() {
        std::memset(special_first_byte, 0, sizeof(special_first_byte));
        if (specials.empty()) return;
        for (const auto& sp : specials) {
            if (!sp.content.empty()) {
                special_first_byte[static_cast<uint8_t>(sp.content[0])] = 1;
            }
        }
        if (specials[0].content.size() >= 2) {
            uint8_t b0 = static_cast<uint8_t>(specials[0].content[0]);
            uint8_t b1 = static_cast<uint8_t>(specials[0].content[1]);
            bool all_same = true;
            for (const auto& sp : specials) {
                if (sp.content.size() < 2 || static_cast<uint8_t>(sp.content[0]) != b0 ||
                    static_cast<uint8_t>(sp.content[1]) != b1) {
                    all_same = false;
                    break;
                }
            }
            if (all_same) {
                has_common_prefix2 = true;
                prefix2[0] = b0;
                prefix2[1] = b1;
            }
        }
    }
};

struct ByteDecoder {
    int16_t map[512];
    ByteDecoder() {
        for (int i = 0; i < 512; ++i) map[i] = -1;
        bool in_direct[256] = {};
        for (int b = '!'; b <= '~'; ++b) {
            map[b] = static_cast<int16_t>(b);
            in_direct[b] = true;
        }
        for (int b = 0xA1; b <= 0xAC; ++b) {
            map[b] = static_cast<int16_t>(b);
            in_direct[b] = true;
        }
        for (int b = 0xAE; b <= 0xFF; ++b) {
            map[b] = static_cast<int16_t>(b);
            in_direct[b] = true;
        }
        int extra = 0;
        for (int b = 0; b < 256; ++b) {
            if (!in_direct[b]) {
                map[256 + extra] = static_cast<int16_t>(b);
                ++extra;
            }
        }
    }
};

static const ByteDecoder BYTE_DECODER;

struct JsonCursor {
    const char* p;
    const char* end;

    inline void skip_ws() {
        while (p < end && (*p == ' ' || *p == '\t' || *p == '\n' || *p == '\r')) ++p;
    }

    inline bool consume(char c) {
        skip_ws();
        if (p < end && *p == c) {
            ++p;
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t& out) {
        if (end - p < 4) return false;
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = p[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= (c - '0');
            else if (c >= 'a' && c <= 'f') v |= (c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= (c - 'A' + 10);
            else return false;
        }
        p += 4;
        out = v;
        return true;
    }

    static void append_utf8(std::string& out, uint32_t cp) {
        if (cp < 0x80) {
            out.push_back(static_cast<char>(cp));
        } else if (cp < 0x800) {
            out.push_back(static_cast<char>(0xC0 | (cp >> 6)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else if (cp < 0x10000) {
            out.push_back(static_cast<char>(0xE0 | (cp >> 12)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        } else {
            out.push_back(static_cast<char>(0xF0 | (cp >> 18)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 12) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | ((cp >> 6) & 0x3F)));
            out.push_back(static_cast<char>(0x80 | (cp & 0x3F)));
        }
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        const char* seg = p;
        while (p < end) {
            char c = *p++;
            if (c == '"') {
                out.append(seg, p - 1 - seg);
                return true;
            }
            if (c == '\\') {
                out.append(seg, p - 1 - seg);
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t u1 = 0;
                        if (!parse_hex4(u1)) return false;
                        if (u1 >= 0xD800 && u1 <= 0xDBFF) {
                            if (end - p >= 2 && p[0] == '\\' && p[1] == 'u') {
                                p += 2;
                                uint32_t u2 = 0;
                                if (!parse_hex4(u2)) return false;
                                if (u2 >= 0xDC00 && u2 <= 0xDFFF) {
                                    u1 = 0x10000 + (((u1 - 0xD800) << 10) | (u2 - 0xDC00));
                                }
                            }
                        }
                        append_utf8(out, u1);
                        break;
                    }
                    default: return false;
                }
                seg = p;
            }
        }
        return false;
    }

    inline bool parse_byte_level_string(std::vector<uint8_t>& out) {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        out.clear();
        while (p < end) {
            uint8_t c = static_cast<uint8_t>(*p++);
            if (c == '"') return true;
            uint32_t cp = 0;
            if (c == '\\') {
                if (p >= end) return false;
                char e = *p++;
                switch (e) {
                    case '"': cp = '"'; break;
                    case '\\': cp = '\\'; break;
                    case '/': cp = '/'; break;
                    case 'b': cp = '\b'; break;
                    case 'f': cp = '\f'; break;
                    case 'n': cp = '\n'; break;
                    case 'r': cp = '\r'; break;
                    case 't': cp = '\t'; break;
                    case 'u': {
                        if (!parse_hex4(cp)) return false;
                        break;
                    }
                    default: return false;
                }
            } else if (c < 0x80) {
                cp = c;
            } else if ((c & 0xE0) == 0xC0) {
                if (p >= end) return false;
                uint8_t c1 = static_cast<uint8_t>(*p++);
                cp = ((c & 0x1F) << 6) | (c1 & 0x3F);
            } else {
                return false;
            }
            if (cp >= 512) return false;
            int16_t decoded = BYTE_DECODER.map[cp];
            if (decoded < 0) return false;
            out.push_back(static_cast<uint8_t>(decoded));
        }
        return false;
    }

    inline bool parse_int(int64_t& out) {
        skip_ws();
        if (p >= end) return false;
        bool neg = false;
        if (*p == '-') {
            neg = true;
            ++p;
        }
        if (p >= end || *p < '0' || *p > '9') return false;
        int64_t v = 0;
        while (p < end && *p >= '0' && *p <= '9') {
            v = v * 10 + (*p - '0');
            ++p;
        }
        out = neg ? -v : v;
        return true;
    }

    bool parse_bool(bool& out) {
        skip_ws();
        if (end - p >= 4 && std::memcmp(p, "true", 4) == 0) {
            p += 4;
            out = true;
            return true;
        }
        if (end - p >= 5 && std::memcmp(p, "false", 5) == 0) {
            p += 5;
            out = false;
            return true;
        }
        return false;
    }

    bool consume_null() {
        skip_ws();
        if (end - p >= 4 && std::memcmp(p, "null", 4) == 0) {
            p += 4;
            return true;
        }
        return false;
    }

    bool skip_string() {
        skip_ws();
        if (p >= end || *p != '"') return false;
        ++p;
        while (p < end) {
            char c = *p++;
            if (c == '"') return true;
            if (c == '\\') {
                if (p >= end) return false;
                ++p;
            }
        }
        return false;
    }

    bool skip_value() {
        skip_ws();
        if (p >= end) return false;
        char c = *p;
        if (c == '"') return skip_string();
        if (c == '{' || c == '[') {
            char open = c;
            char close = (c == '{') ? '}' : ']';
            int depth = 1;
            ++p;
            while (p < end && depth > 0) {
                char ch = *p++;
                if (ch == '"') {
                    while (p < end) {
                        char sc = *p++;
                        if (sc == '"') break;
                        if (sc == '\\' && p < end) ++p;
                    }
                } else if (ch == open) {
                    ++depth;
                } else if (ch == close) {
                    --depth;
                }
            }
            return depth == 0;
        }
        while (p < end && *p != ',' && *p != '}' && *p != ']' &&
               *p != ' ' && *p != '\t' && *p != '\n' && *p != '\r') {
            ++p;
        }
        return true;
    }
};

static bool parse_pre_tokenizer(JsonCursor& cur, std::string& out_regex) {
    if (!cur.consume('{')) return false;
    std::string type;
    bool ok_pieces = false;
    std::string key;
    if (!cur.consume('}')) {
        while (true) {
            if (!cur.parse_string(key) || !cur.consume(':')) return false;
            if (key == "type") {
                if (!cur.parse_string(type)) return false;
            } else if (key == "pretokenizers") {
                if (!cur.consume('[')) return false;
                int count = 0;
                bool split_ok = false, bl_ok = false;
                if (!cur.consume(']')) {
                    while (true) {
                        if (!cur.consume('{')) return false;
                        std::string ptype, behavior, regex;
                        bool invert = false, add_prefix = false, use_regex = false;
                        std::string pk;
                        if (!cur.consume('}')) {
                            while (true) {
                                if (!cur.parse_string(pk) || !cur.consume(':')) return false;
                                if (pk == "type") {
                                    if (!cur.parse_string(ptype)) return false;
                                } else if (pk == "behavior") {
                                    if (!cur.parse_string(behavior)) return false;
                                } else if (pk == "invert") {
                                    if (!cur.parse_bool(invert)) return false;
                                } else if (pk == "add_prefix_space") {
                                    if (!cur.parse_bool(add_prefix)) return false;
                                } else if (pk == "use_regex") {
                                    if (!cur.parse_bool(use_regex)) return false;
                                } else if (pk == "pattern") {
                                    if (!cur.consume('{')) return false;
                                    std::string rk;
                                    if (!cur.consume('}')) {
                                        while (true) {
                                            if (!cur.parse_string(rk) || !cur.consume(':')) return false;
                                            if (rk == "Regex") {
                                                if (!cur.parse_string(regex)) return false;
                                            } else {
                                                if (!cur.skip_value()) return false;
                                            }
                                            if (cur.consume('}')) break;
                                            if (!cur.consume(',')) return false;
                                        }
                                    }
                                } else {
                                    if (!cur.skip_value()) return false;
                                }
                                if (cur.consume('}')) break;
                                if (!cur.consume(',')) return false;
                            }
                        }
                        if (count == 0 && ptype == "Split" && behavior == "Isolated" && !invert && !regex.empty()) {
                            split_ok = true;
                            out_regex = regex;
                        } else if (count == 1 && ptype == "ByteLevel" && !add_prefix && !use_regex) {
                            bl_ok = true;
                        }
                        ++count;
                        if (cur.consume(']')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
                ok_pieces = (count == 2 && split_ok && bl_ok);
            } else {
                if (!cur.skip_value()) return false;
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) return false;
        }
    }
    return type == "Sequence" && ok_pieces;
}

static bool parse_added_tokens(JsonCursor& cur, std::vector<SpecialToken>& specials) {
    if (!cur.consume('[')) return false;
    if (cur.consume(']')) return true;
    std::string key;
    while (true) {
        if (!cur.consume('{')) return false;
        SpecialToken tok;
        tok.id = -1;
        bool bad = false;
        if (!cur.consume('}')) {
            while (true) {
                if (!cur.parse_string(key) || !cur.consume(':')) return false;
                if (key == "id") {
                    int64_t v = 0;
                    if (!cur.parse_int(v)) return false;
                    tok.id = static_cast<int32_t>(v);
                } else if (key == "content") {
                    if (!cur.parse_string(tok.content)) return false;
                } else if (key == "normalized" || key == "lstrip" || key == "rstrip" || key == "single_word") {
                    bool b = false;
                    if (!cur.parse_bool(b)) return false;
                    if (b) bad = true;
                } else {
                    if (!cur.skip_value()) return false;
                }
                if (cur.consume('}')) break;
                if (!cur.consume(',')) return false;
            }
        }
        if (bad || tok.id < 0 || tok.content.empty()) return false;
        specials.push_back(std::move(tok));
        if (cur.consume(']')) break;
        if (!cur.consume(',')) return false;
    }
    return true;
}

static bool parse_model(JsonCursor& cur, FastBpeEngine& eng, std::vector<uint8_t>& vocab_id_seen) {
    if (!cur.consume('{')) return false;
    std::string key, type, str_val;
    bool ignore_merges = false;
    bool has_vocab = false;
    if (!cur.consume('}')) {
        while (true) {
            if (!cur.parse_string(key) || !cur.consume(':')) return false;
            if (key == "type") {
                if (!cur.parse_string(type)) return false;
                if (type != "BPE") return false;
            } else if (key == "dropout" || key == "unk_token") {
                if (!cur.consume_null()) return false;
            } else if (key == "continuing_subword_prefix" || key == "end_of_word_suffix") {
                if (!cur.consume_null()) {
                    if (!cur.parse_string(str_val) || !str_val.empty()) return false;
                }
            } else if (key == "fuse_unk" || key == "byte_fallback") {
                bool b = false;
                if (!cur.parse_bool(b) || b) return false;
            } else if (key == "ignore_merges") {
                if (!cur.parse_bool(ignore_merges)) return false;
            } else if (key == "vocab") {
                if (!cur.consume('{')) return false;
                eng.init_table(210000);
                eng.arena.reserve(2 * 1024 * 1024);
                vocab_id_seen.assign(262144, 0);
                std::vector<uint8_t> tok_bytes;
                tok_bytes.reserve(64);
                size_t count = 0;
                if (!cur.consume('}')) {
                    while (true) {
                        if (!cur.parse_byte_level_string(tok_bytes) || !cur.consume(':')) return false;
                        int64_t rank = -1;
                        if (!cur.parse_int(rank) || rank < 0) return false;
                        if (count * 2 >= eng.table.size()) return false;
                        eng.insert_token(tok_bytes.data(), static_cast<uint32_t>(tok_bytes.size()),
                                         static_cast<uint32_t>(rank));
                        if (static_cast<size_t>(rank) >= vocab_id_seen.size()) {
                            vocab_id_seen.resize(static_cast<size_t>(rank) + 1, 0);
                        }
                        vocab_id_seen[static_cast<size_t>(rank)] = 1;
                        ++count;
                        if (cur.consume('}')) break;
                        if (!cur.consume(',')) return false;
                    }
                }
                has_vocab = true;
            } else {
                if (!cur.skip_value()) return false;
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) return false;
        }
    }
    return type == "BPE" && ignore_merges && has_vocab;
}

static FastBpeEngine* load_from_json_bytes(const char* data, size_t len) {
    JsonCursor cur{data, data + len};
    if (!cur.consume('{')) return nullptr;
    auto* eng = new FastBpeEngine();
    std::string key, regex;
    bool normalizer_ok = true;
    bool pre_ok = false;
    bool model_ok = false;
    std::vector<uint8_t> vocab_id_seen;

    if (!cur.consume('}')) {
        while (true) {
            if (!cur.parse_string(key) || !cur.consume(':')) {
                delete eng;
                return nullptr;
            }
            if (key == "normalizer") {
                if (!cur.consume_null()) {
                    normalizer_ok = false;
                    if (!cur.skip_value()) {
                        delete eng;
                        return nullptr;
                    }
                }
            } else if (key == "pre_tokenizer") {
                pre_ok = parse_pre_tokenizer(cur, regex);
                if (!pre_ok || regex != O200K_REGEX) {
                    delete eng;
                    return nullptr;
                }
            } else if (key == "added_tokens") {
                if (!parse_added_tokens(cur, eng->specials)) {
                    delete eng;
                    return nullptr;
                }
            } else if (key == "model") {
                model_ok = parse_model(cur, *eng, vocab_id_seen);
                if (!model_ok) {
                    delete eng;
                    return nullptr;
                }
            } else {
                if (!cur.skip_value()) {
                    delete eng;
                    return nullptr;
                }
            }
            if (cur.consume('}')) break;
            if (!cur.consume(',')) {
                delete eng;
                return nullptr;
            }
        }
    }
    if (!normalizer_ok || !pre_ok || !model_ok) {
        delete eng;
        return nullptr;
    }
    for (const auto& sp : eng->specials) {
        if (sp.id >= 0 && static_cast<size_t>(sp.id) < vocab_id_seen.size() && vocab_id_seen[static_cast<size_t>(sp.id)]) {
            delete eng;
            return nullptr;
        }
    }
    eng->finalize_specials();
    return eng;
}

// ---------------- UTF-8 decoder & exact O200K pre-tokenizer ----------------

static inline uint32_t decode_utf8(const uint8_t* p, const uint8_t* end, size_t& clen) {
    uint8_t b0 = p[0];
    if (b0 < 0x80) {
        clen = 1;
        return b0;
    }
    if ((b0 & 0xE0) == 0xC0 && p + 1 < end) {
        clen = 2;
        return ((static_cast<uint32_t>(b0 & 0x1F) << 6) | (p[1] & 0x3F));
    }
    if ((b0 & 0xF0) == 0xE0 && p + 2 < end) {
        clen = 3;
        return ((static_cast<uint32_t>(b0 & 0x0F) << 12) |
                (static_cast<uint32_t>(p[1] & 0x3F) << 6) |
                (p[2] & 0x3F));
    }
    if ((b0 & 0xF8) == 0xF0 && p + 3 < end) {
        clen = 4;
        return ((static_cast<uint32_t>(b0 & 0x07) << 18) |
                (static_cast<uint32_t>(p[1] & 0x3F) << 12) |
                (static_cast<uint32_t>(p[2] & 0x3F) << 6) |
                (p[3] & 0x3F));
    }
    clen = 1;
    return 0xFFFD;
}

static inline size_t match_contraction(const uint8_t* p, const uint8_t* end) {
    if (p >= end || p[0] != '\'') return 0;
    size_t rem = static_cast<size_t>(end - p);
    if (rem < 2) return 0;
    uint8_t c1 = p[1];
    uint8_t l1 = c1 | 0x20;
    if (l1 == 's' || l1 == 't' || l1 == 'm' || l1 == 'd') return 2;
    if (rem >= 3) {
        uint8_t l2 = p[2] | 0x20;
        if ((l1 == 'r' && l2 == 'e') || (l1 == 'v' && l2 == 'e') || (l1 == 'l' && l2 == 'l')) return 3;
        if (c1 == 0xC5 && p[2] == 0xBF) return 3;
    }
    return 0;
}

static inline const uint8_t* match_u_star_l_plus(const uint8_t* q, const uint8_t* end) {
    const uint8_t* p = q;
    const uint8_t* last_u_that_is_l = nullptr;
    while (p < end) {
        size_t cl;
        uint32_t cp = decode_utf8(p, end, cl);
        uint8_t cls = uc_class(cp);
        if (cls & UC_U) {
            if (cls & UC_LOW) last_u_that_is_l = p + cl;
            p += cl;
        } else {
            break;
        }
    }
    const uint8_t* l_start = p;
    while (p < end) {
        size_t cl;
        uint32_t cp = decode_utf8(p, end, cl);
        uint8_t cls = uc_class(cp);
        if (cls & UC_LOW) {
            p += cl;
        } else {
            break;
        }
    }
    if (p > l_start) return p;
    if (last_u_that_is_l != nullptr) return last_u_that_is_l;
    return nullptr;
}

static inline const uint8_t* match_u_plus_l_star(const uint8_t* q, const uint8_t* end) {
    const uint8_t* p = q;
    while (p < end) {
        size_t cl;
        uint32_t cp = decode_utf8(p, end, cl);
        uint8_t cls = uc_class(cp);
        if (cls & UC_U) {
            p += cl;
        } else {
            break;
        }
    }
    if (p == q) return nullptr;
    while (p < end) {
        size_t cl;
        uint32_t cp = decode_utf8(p, end, cl);
        uint8_t cls = uc_class(cp);
        if (cls & UC_LOW) {
            p += cl;
        } else {
            break;
        }
    }
    return p;
}

static inline const uint8_t* next_o200k_piece(const uint8_t* pos, const uint8_t* end) {
    uint8_t b0 = pos[0];

    if (b0 < 0x80) {
        if (b0 >= 'a' && b0 <= 'z') {
            const uint8_t* p = pos + 1;
            while (p < end && *p >= 'a' && *p <= 'z') ++p;
            if (p < end && *p >= 0x80) goto general;
            p += match_contraction(p, end);
            return p;
        }
        if (b0 != '\r' && b0 != '\n' && !(b0 >= '0' && b0 <= '9') && !(b0 >= 'A' && b0 <= 'Z')) {
            if (pos + 1 < end) {
                uint8_t b1 = pos[1];
                if (b1 >= 'a' && b1 <= 'z') {
                    const uint8_t* p = pos + 2;
                    while (p < end && *p >= 'a' && *p <= 'z') ++p;
                    if (p < end && *p >= 0x80) goto general;
                    p += match_contraction(p, end);
                    return p;
                }
                if (b1 >= 'A' && b1 <= 'Z') {
                    const uint8_t* p = pos + 2;
                    while (p < end && *p >= 'A' && *p <= 'Z') ++p;
                    if (p < end && *p >= 0x80) goto general;
                    while (p < end && *p >= 'a' && *p <= 'z') ++p;
                    if (p < end && *p >= 0x80) goto general;
                    p += match_contraction(p, end);
                    return p;
                }
            }
        }
        if (b0 >= 'A' && b0 <= 'Z') {
            const uint8_t* p = pos + 1;
            while (p < end && *p >= 'A' && *p <= 'Z') ++p;
            if (p < end && *p >= 0x80) goto general;
            while (p < end && *p >= 'a' && *p <= 'z') ++p;
            if (p < end && *p >= 0x80) goto general;
            p += match_contraction(p, end);
            return p;
        }
        if (b0 >= '0' && b0 <= '9') {
            const uint8_t* p = pos + 1;
            if (p < end && *p >= '0' && *p <= '9') {
                ++p;
                if (p < end && *p >= '0' && *p <= '9') ++p;
            }
            if (p < end && *p >= 0x80 && (p - pos) < 3) goto general;
            return p;
        }
    }

general:
    size_t cl0 = 0;
    uint32_t cp0 = decode_utf8(pos, end, cl0);
    uint8_t cls0 = uc_class(cp0);
    bool is_not_rnln = (cp0 != '\r' && cp0 != '\n' && !(cls0 & (UC_L | UC_N)));

    if (is_not_rnln) {
        const uint8_t* m = match_u_star_l_plus(pos + cl0, end);
        if (m) return m + match_contraction(m, end);
    }
    if (cls0 & (UC_U | UC_LOW)) {
        const uint8_t* m = match_u_star_l_plus(pos, end);
        if (m) return m + match_contraction(m, end);
    }

    if (is_not_rnln) {
        const uint8_t* m = match_u_plus_l_star(pos + cl0, end);
        if (m) return m + match_contraction(m, end);
    }
    if (cls0 & UC_U) {
        const uint8_t* m = match_u_plus_l_star(pos, end);
        if (m) return m + match_contraction(m, end);
    }

    if (cls0 & UC_N) {
        const uint8_t* p = pos + cl0;
        for (int k = 1; k < 3 && p < end; ++k) {
            size_t cl;
            uint32_t cp = decode_utf8(p, end, cl);
            if (uc_class(cp) & UC_N) p += cl;
            else break;
        }
        return p;
    }

    {
        const uint8_t* p = pos;
        if (cp0 == ' ') {
            const uint8_t* q = pos + 1;
            if (q < end) {
                size_t cl1;
                uint32_t cp1 = decode_utf8(q, end, cl1);
                if (!(uc_class(cp1) & (UC_WS | UC_L | UC_N))) {
                    p = q + cl1;
                    while (p < end) {
                        size_t cl;
                        uint32_t cp = decode_utf8(p, end, cl);
                        if (!(uc_class(cp) & (UC_WS | UC_L | UC_N))) p += cl;
                        else break;
                    }
                    while (p < end && (*p == '\r' || *p == '\n' || *p == '/')) ++p;
                    return p;
                }
            }
        } else if (!(cls0 & (UC_WS | UC_L | UC_N))) {
            p = pos + cl0;
            while (p < end) {
                size_t cl;
                uint32_t cp = decode_utf8(p, end, cl);
                if (!(uc_class(cp) & (UC_WS | UC_L | UC_N))) p += cl;
                else break;
            }
            while (p < end && (*p == '\r' || *p == '\n' || *p == '/')) ++p;
            return p;
        }
    }

    if (cls0 & UC_WS) {
        const uint8_t* p = pos;
        const uint8_t* last_nl_end = nullptr;
        const uint8_t* last_ws_start = pos;
        while (p < end) {
            size_t cl;
            uint32_t cp = decode_utf8(p, end, cl);
            if (!(uc_class(cp) & UC_WS)) break;
            last_ws_start = p;
            p += cl;
            if (cp == '\r' || cp == '\n') last_nl_end = p;
        }
        if (last_nl_end != nullptr) return last_nl_end;
        if (p == end) return p;
        if (last_ws_start > pos) return last_ws_start;
        return p;
    }

    return pos + cl0;
}

// ---------------- BPE encoding ----------------

struct Part {
    uint32_t pos;
    uint32_t rank;
};

static inline void bpe_encode_piece(
    const FastBpeEngine& eng,
    const uint8_t* piece,
    uint32_t len,
    std::vector<int32_t>& out
) {
    if (len == 0) return;
    if (len == 1) {
        out.push_back(static_cast<int32_t>(eng.byte_rank[piece[0]]));
        return;
    }
    if (len == 2) {
        uint32_t r = eng.pair_rank[(static_cast<uint32_t>(piece[0]) << 8) | piece[1]];
        if (r != NO_RANK) {
            out.push_back(static_cast<int32_t>(r));
        } else {
            out.push_back(static_cast<int32_t>(eng.byte_rank[piece[0]]));
            out.push_back(static_cast<int32_t>(eng.byte_rank[piece[1]]));
        }
        return;
    }
    uint32_t direct = eng.lookup(piece, len);
    if (direct != NO_RANK) {
        out.push_back(static_cast<int32_t>(direct));
        return;
    }

    Part stack_parts[257];
    std::vector<Part> heap_parts;
    Part* parts = stack_parts;
    if (len > 255) {
        heap_parts.resize(len + 1);
        parts = heap_parts.data();
    }

    uint32_t n = len + 1;
    uint32_t min_rank = NO_RANK;
    uint32_t min_idx = 0;
    for (uint32_t i = 0; i < len - 1; ++i) {
        uint32_t r = eng.pair_rank[(static_cast<uint32_t>(piece[i]) << 8) | piece[i + 1]];
        parts[i] = Part{i, r};
        if (r < min_rank) {
            min_rank = r;
            min_idx = i;
        }
    }
    parts[len - 1] = Part{len - 1, NO_RANK};
    parts[len] = Part{len, NO_RANK};

    while (min_rank != NO_RANK) {
        uint32_t i = min_idx;
        std::memmove(&parts[i + 1], &parts[i + 2], (n - i - 2) * sizeof(Part));
        --n;
        if (i + 2 < n) {
            parts[i].rank = eng.lookup(piece + parts[i].pos, parts[i + 2].pos - parts[i].pos);
        } else {
            parts[i].rank = NO_RANK;
        }
        if (i > 0) {
            parts[i - 1].rank = eng.lookup(piece + parts[i - 1].pos, parts[i + 1].pos - parts[i - 1].pos);
        }
        min_rank = NO_RANK;
        min_idx = 0;
        uint32_t limit = n - 2;
        for (uint32_t j = 0; j < limit; ++j) {
            uint32_t r = parts[j].rank;
            if (r < min_rank) {
                min_rank = r;
                min_idx = j;
            }
        }
    }

    for (uint32_t i = 0; i < n - 1; ++i) {
        uint32_t r = eng.lookup(piece + parts[i].pos, parts[i + 1].pos - parts[i].pos);
        out.push_back(static_cast<int32_t>(r));
    }
}

static inline void encode_ordinary_span(
    const FastBpeEngine& eng,
    const uint8_t* ptr,
    const uint8_t* end,
    std::vector<int32_t>& out
) {
    while (ptr < end) {
        const uint8_t* next = next_o200k_piece(ptr, end);
        bpe_encode_piece(eng, ptr, static_cast<uint32_t>(next - ptr), out);
        ptr = next;
    }
}

static inline void encode_document(
    const FastBpeEngine& eng,
    const uint8_t* ptr,
    size_t len,
    std::vector<int32_t>& out
) {
    const uint8_t* end = ptr + len;
    if (eng.specials.empty()) {
        encode_ordinary_span(eng, ptr, end, out);
        return;
    }
    if (eng.has_common_prefix2) {
        const uint8_t b0 = eng.prefix2[0];
        const uint8_t b1 = eng.prefix2[1];
        const uint8_t* scan = ptr;
        const uint8_t* seg_start = ptr;
        while (scan < end) {
            const uint8_t* hit = static_cast<const uint8_t*>(std::memchr(scan, b0, static_cast<size_t>(end - scan)));
            if (!hit) break;
            if (hit + 1 < end && hit[1] == b1) {
                int32_t matched_id = -1;
                size_t matched_len = 0;
                size_t rem = static_cast<size_t>(end - hit);
                for (const auto& sp : eng.specials) {
                    if (sp.content.size() <= rem && std::memcmp(hit, sp.content.data(), sp.content.size()) == 0) {
                        matched_id = sp.id;
                        matched_len = sp.content.size();
                        break;
                    }
                }
                if (matched_id >= 0) {
                    if (hit > seg_start) encode_ordinary_span(eng, seg_start, hit, out);
                    out.push_back(matched_id);
                    seg_start = hit + matched_len;
                    scan = seg_start;
                    continue;
                }
            }
            scan = hit + 1;
        }
        if (seg_start < end) encode_ordinary_span(eng, seg_start, end, out);
        return;
    }

    const uint8_t* seg_start = ptr;
    const uint8_t* scan = ptr;
    while (scan < end) {
        if (eng.special_first_byte[*scan]) {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            size_t rem = static_cast<size_t>(end - scan);
            for (const auto& sp : eng.specials) {
                if (sp.content.size() <= rem && std::memcmp(scan, sp.content.data(), sp.content.size()) == 0) {
                    matched_id = sp.id;
                    matched_len = sp.content.size();
                    break;
                }
            }
            if (matched_id >= 0) {
                if (scan > seg_start) encode_ordinary_span(eng, seg_start, scan, out);
                out.push_back(matched_id);
                seg_start = scan + matched_len;
                scan = seg_start;
                continue;
            }
        }
        ++scan;
    }
    if (seg_start < end) encode_ordinary_span(eng, seg_start, end, out);
}

struct ArrowStringChunk {
    const uint8_t* data;
    const void* offsets;
    const uint8_t* validity;
    int64_t length;
    int64_t array_offset;
    int32_t is_large;
};

struct OutputChunkView {
    const int32_t* offsets;
    const int32_t* ids;
    int64_t num_rows;
    int64_t num_tokens;
};

struct BlockOutput {
    std::vector<int32_t> offsets;
    std::vector<int32_t> ids;
};

struct EncodeResult {
    std::vector<BlockOutput> blocks;
    std::vector<OutputChunkView> views;
    int64_t total_rows = 0;
    int64_t total_tokens = 0;
    int64_t max_chunk_tokens = 0;
};

static inline bool is_valid_row(const uint8_t* validity, int64_t idx) {
    if (!validity) return true;
    return (validity[idx >> 3] >> (idx & 7)) & 1;
}

}  // namespace

extern "C" {

void* bpe_load_json(const char* data, size_t len, int is_path) {
    if (is_path) {
        std::ifstream f(std::string(data, len), std::ios::binary | std::ios::ate);
        if (!f) return nullptr;
        std::streamsize sz = f.tellg();
        if (sz <= 0) return nullptr;
        f.seekg(0, std::ios::beg);
        std::string buf(static_cast<size_t>(sz), '\0');
        if (!f.read(buf.data(), sz)) return nullptr;
        return load_from_json_bytes(buf.data(), buf.size());
    }
    return load_from_json_bytes(data, len);
}

void bpe_free(void* handle) {
    delete static_cast<FastBpeEngine*>(handle);
}

void* bpe_encode_arrow_chunks(
    void* handle,
    int num_chunks,
    const ArrowStringChunk* chunks,
    int32_t eos_id,
    int32_t append_eos,
    int32_t truncate,
    int32_t max_length,
    int32_t num_threads,
    int64_t* out_kept_rows,
    int64_t* out_total_tokens,
    int64_t* out_num_out_chunks,
    int64_t* out_max_chunk_tokens
) {
    const auto* eng = static_cast<const FastBpeEngine*>(handle);
    auto* res = new EncodeResult();
    if (!eng || num_chunks <= 0) {
        *out_kept_rows = 0;
        *out_total_tokens = 0;
        *out_num_out_chunks = 0;
        *out_max_chunk_tokens = 0;
        return res;
    }

    struct BlockSpec {
        int chunk_idx;
        int64_t start_row;
        int64_t end_row;
    };
    static constexpr int64_t BLOCK_ROWS = 512;
    std::vector<BlockSpec> specs;
    for (int c = 0; c < num_chunks; ++c) {
        int64_t n = chunks[c].length;
        for (int64_t s = 0; s < n; s += BLOCK_ROWS) {
            specs.push_back(BlockSpec{c, s, (s + BLOCK_ROWS < n) ? (s + BLOCK_ROWS) : n});
        }
    }

    res->blocks.resize(specs.size());

    const bool do_eos = (append_eos != 0 && eos_id >= 0);
    const int32_t cap = do_eos ? (max_length - 1) : max_length;
    const int32_t threads = (num_threads < 1) ? 1
        : (num_threads > static_cast<int32_t>(specs.size()) ? static_cast<int32_t>(specs.size()) : num_threads);

    std::atomic<size_t> next_block{0};
    auto worker = [&]() {
        std::vector<int32_t> row_buf;
        row_buf.reserve(4096);
        while (true) {
            size_t b = next_block.fetch_add(1, std::memory_order_relaxed);
            if (b >= specs.size()) break;
            const auto& sp = specs[b];
            const auto& ch = chunks[sp.chunk_idx];
            auto& out = res->blocks[b];
            size_t nr = static_cast<size_t>(sp.end_row - sp.start_row);
            out.offsets.reserve(nr + 1);
            out.offsets.push_back(0);
            out.ids.reserve(nr * 1024);

            for (int64_t r = sp.start_row; r < sp.end_row; ++r) {
                int64_t abs_r = ch.array_offset + r;
                if (!is_valid_row(ch.validity, abs_r)) continue;
                int64_t s0, s1;
                if (ch.is_large) {
                    const auto* off = static_cast<const int64_t*>(ch.offsets);
                    s0 = off[abs_r];
                    s1 = off[abs_r + 1];
                } else {
                    const auto* off = static_cast<const int32_t*>(ch.offsets);
                    s0 = off[abs_r];
                    s1 = off[abs_r + 1];
                }
                if (s1 <= s0) continue;

                if (!truncate) {
                    encode_document(*eng, ch.data + s0, static_cast<size_t>(s1 - s0), out.ids);
                    if (do_eos) out.ids.push_back(eos_id);
                    out.offsets.push_back(static_cast<int32_t>(out.ids.size()));
                } else {
                    row_buf.clear();
                    encode_document(*eng, ch.data + s0, static_cast<size_t>(s1 - s0), row_buf);
                    int32_t kept = static_cast<int32_t>(row_buf.size());
                    if (kept > cap) kept = cap;
                    out.ids.insert(out.ids.end(), row_buf.data(), row_buf.data() + kept);
                    if (do_eos) out.ids.push_back(eos_id);
                    out.offsets.push_back(static_cast<int32_t>(out.ids.size()));
                }
            }
        }
    };

    if (threads <= 1) {
        worker();
    } else {
        std::vector<std::thread> pool;
        pool.reserve(static_cast<size_t>(threads - 1));
        for (int t = 1; t < threads; ++t) pool.emplace_back(worker);
        worker();
        for (auto& th : pool) th.join();
    }

    res->views.reserve(res->blocks.size());
    int64_t row_acc = 0;
    int64_t tok_acc = 0;
    int64_t max_tok = 0;
    for (const auto& blk : res->blocks) {
        int64_t nr = static_cast<int64_t>(blk.offsets.size()) - 1;
        if (nr <= 0) continue;
        int64_t nt = static_cast<int64_t>(blk.ids.size());
        res->views.push_back(OutputChunkView{blk.offsets.data(), blk.ids.data(), nr, nt});
        row_acc += nr;
        tok_acc += nt;
        if (nt > max_tok) max_tok = nt;
    }
    res->total_rows = row_acc;
    res->total_tokens = tok_acc;
    res->max_chunk_tokens = max_tok;

    *out_kept_rows = row_acc;
    *out_total_tokens = tok_acc;
    *out_num_out_chunks = static_cast<int64_t>(res->views.size());
    *out_max_chunk_tokens = max_tok;
    return res;
}

const OutputChunkView* bpe_result_views(void* res_handle) {
    auto* res = static_cast<EncodeResult*>(res_handle);
    return (res && !res->views.empty()) ? res->views.data() : nullptr;
}

void bpe_free_result(void* res_handle) {
    delete static_cast<EncodeResult*>(res_handle);
}

}  // extern "C"
