#include "fast_bpe_unicode.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NO_RANK 0xFFFFFFFFu

static const char O200K_REGEX[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
    "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|"
    "\\p{N}{1,3}|"
    " ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|"
    "\\s*[\\r\\n]+|"
    "\\s+(?!\\S)|"
    "\\s+";

static inline uint64_t hash_bytes(const uint8_t* p, size_t len) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (len * 0xbf58476d1ce4e5b9ULL);
    while (len >= 8) {
        uint64_t v;
        memcpy(&v, p, 8);
        h ^= v;
        h *= 0xbf58476d1ce4e5b9ULL;
        h ^= h >> 31;
        p += 8;
        len -= 8;
    }
    uint64_t tail = 0;
    if (len >= 4) {
        uint32_t v;
        memcpy(&v, p, 4);
        tail = v;
        p += 4;
        len -= 4;
        for (size_t i = 0; i < len; ++i) tail |= (uint64_t)p[i] << (32 + i * 8);
    } else {
        for (size_t i = 0; i < len; ++i) tail |= (uint64_t)p[i] << (i * 8);
    }
    h ^= tail;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

typedef struct {
    uint32_t hash32;
    uint32_t offset;
    uint32_t len;
    uint32_t rank;
} VocabSlot;

typedef struct {
    char* content;
    size_t len;
    int32_t id;
} SpecialToken;

typedef struct {
    uint32_t byte_rank[256];
    uint32_t pair_rank[65536];
    uint8_t* arena;
    size_t arena_len;
    size_t arena_cap;
    VocabSlot* table;
    size_t table_cap;
    uint32_t mask;

    SpecialToken* specials;
    size_t num_specials;
    size_t cap_specials;
    uint8_t special_first_byte[256];
    bool has_common_prefix2;
    uint8_t prefix2[2];
    int64_t vocab_size;
} FastBpeEngine;

static int16_t BYTE_DECODER[512];
static bool BYTE_DECODER_INIT = false;

static void init_byte_decoder(void) {
    if (BYTE_DECODER_INIT) return;
    for (int i = 0; i < 512; ++i) BYTE_DECODER[i] = -1;
    bool in_direct[256];
    memset(in_direct, 0, sizeof(in_direct));
    for (int b = '!'; b <= '~'; ++b) { BYTE_DECODER[b] = (int16_t)b; in_direct[b] = true; }
    for (int b = 0xA1; b <= 0xAC; ++b) { BYTE_DECODER[b] = (int16_t)b; in_direct[b] = true; }
    for (int b = 0xAE; b <= 0xFF; ++b) { BYTE_DECODER[b] = (int16_t)b; in_direct[b] = true; }
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (!in_direct[b]) {
            BYTE_DECODER[256 + extra] = (int16_t)b;
            ++extra;
        }
    }
    BYTE_DECODER_INIT = true;
}

static FastBpeEngine* engine_create(void) {
    FastBpeEngine* eng = (FastBpeEngine*)calloc(1, sizeof(FastBpeEngine));
    if (!eng) return NULL;
    for (int i = 0; i < 256; ++i) eng->byte_rank[i] = NO_RANK;
    for (int i = 0; i < 65536; ++i) eng->pair_rank[i] = NO_RANK;
    return eng;
}

static void engine_destroy(FastBpeEngine* eng) {
    if (!eng) return;
    free(eng->arena);
    free(eng->table);
    for (size_t i = 0; i < eng->num_specials; ++i) free(eng->specials[i].content);
    free(eng->specials);
    free(eng);
}

static bool engine_init_table(FastBpeEngine* eng, size_t expected_entries) {
    size_t cap = 1024;
    while (cap < expected_entries * 2 + expected_entries / 2) cap <<= 1;
    eng->table = (VocabSlot*)malloc(cap * sizeof(VocabSlot));
    if (!eng->table) return false;
    for (size_t i = 0; i < cap; ++i) {
        eng->table[i].rank = NO_RANK;
    }
    eng->table_cap = cap;
    eng->mask = (uint32_t)(cap - 1);
    eng->arena_cap = 2 * 1024 * 1024;
    eng->arena = (uint8_t*)malloc(eng->arena_cap);
    return eng->arena != NULL;
}

static inline bool engine_insert_token(FastBpeEngine* eng, const uint8_t* data, uint32_t len, uint32_t rank) {
    if (len == 1) { eng->byte_rank[data[0]] = rank; return true; }
    if (len == 2) { eng->pair_rank[((uint32_t)data[0] << 8) | data[1]] = rank; return true; }
    if (eng->arena_len + len > eng->arena_cap) {
        size_t ncap = eng->arena_cap * 2;
        while (ncap < eng->arena_len + len) ncap *= 2;
        uint8_t* nb = (uint8_t*)realloc(eng->arena, ncap);
        if (!nb) return false;
        eng->arena = nb;
        eng->arena_cap = ncap;
    }
    uint32_t offset = (uint32_t)eng->arena_len;
    memcpy(eng->arena + offset, data, len);
    eng->arena_len += len;
    uint64_t h = hash_bytes(data, len);
    uint32_t h32 = (uint32_t)(h >> 32);
    uint32_t idx = (uint32_t)h & eng->mask;
    while (eng->table[idx].rank != NO_RANK) idx = (idx + 1) & eng->mask;
    eng->table[idx].hash32 = h32;
    eng->table[idx].offset = offset;
    eng->table[idx].len = len;
    eng->table[idx].rank = rank;
    return true;
}

static inline uint32_t engine_lookup(const FastBpeEngine* eng, const uint8_t* data, uint32_t len) {
    if (len == 1) return eng->byte_rank[data[0]];
    if (len == 2) return eng->pair_rank[((uint32_t)data[0] << 8) | data[1]];
    uint64_t h = hash_bytes(data, len);
    uint32_t h32 = (uint32_t)(h >> 32);
    uint32_t idx = (uint32_t)h & eng->mask;
    const VocabSlot* slots = eng->table;
    const uint8_t* base = eng->arena;
    while (true) {
        const VocabSlot* s = &slots[idx];
        if (s->rank == NO_RANK) return NO_RANK;
        if (s->hash32 == h32 && s->len == len && memcmp(base + s->offset, data, len) == 0) {
            return s->rank;
        }
        idx = (idx + 1) & eng->mask;
    }
}

/* ---------------- Dynamic buffers ---------------- */

typedef struct {
    char* data;
    size_t len;
    size_t cap;
} StrBuf;

static inline bool sb_reserve(StrBuf* b, size_t extra) {
    if (b->len + extra + 1 <= b->cap) return true;
    size_t ncap = b->cap ? b->cap * 2 : 64;
    while (ncap < b->len + extra + 1) ncap *= 2;
    char* nd = (char*)realloc(b->data, ncap);
    if (!nd) return false;
    b->data = nd;
    b->cap = ncap;
    return true;
}

static inline bool sb_push(StrBuf* b, char c) {
    if (!sb_reserve(b, 1)) return false;
    b->data[b->len++] = c;
    b->data[b->len] = '\0';
    return true;
}

static inline bool sb_append(StrBuf* b, const char* s, size_t n) {
    if (!sb_reserve(b, n)) return false;
    memcpy(b->data + b->len, s, n);
    b->len += n;
    b->data[b->len] = '\0';
    return true;
}

typedef struct {
    int32_t* data;
    size_t len;
    size_t cap;
} I32Vec;

static inline void i32_init(I32Vec* v, size_t cap) {
    v->len = 0;
    v->cap = cap;
    v->data = cap ? (int32_t*)malloc(cap * sizeof(int32_t)) : NULL;
}

static inline void i32_push(I32Vec* v, int32_t val) {
    if (v->len == v->cap) {
        size_t ncap = v->cap ? v->cap * 2 : 256;
        v->data = (int32_t*)realloc(v->data, ncap * sizeof(int32_t));
        v->cap = ncap;
    }
    v->data[v->len++] = val;
}

static inline void i32_append(I32Vec* v, const int32_t* src, size_t n) {
    if (v->len + n > v->cap) {
        size_t ncap = v->cap ? v->cap * 2 : 256;
        while (ncap < v->len + n) ncap *= 2;
        v->data = (int32_t*)realloc(v->data, ncap * sizeof(int32_t));
        v->cap = ncap;
    }
    memcpy(v->data + v->len, src, n * sizeof(int32_t));
    v->len += n;
}

/* ---------------- Minimal fast JSON reader ---------------- */

typedef struct {
    const char* p;
    const char* end;
} JsonCursor;

static inline void j_skip_ws(JsonCursor* c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r')) ++c->p;
}

static inline bool j_consume(JsonCursor* c, char ch) {
    j_skip_ws(c);
    if (c->p < c->end && *c->p == ch) { ++c->p; return true; }
    return false;
}

static bool j_parse_hex4(JsonCursor* c, uint32_t* out) {
    if (c->end - c->p < 4) return false;
    uint32_t v = 0;
    for (int i = 0; i < 4; ++i) {
        char ch = c->p[i];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= (uint32_t)(ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= (uint32_t)(ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') v |= (uint32_t)(ch - 'A' + 10);
        else return false;
    }
    c->p += 4;
    *out = v;
    return true;
}

static bool sb_append_utf8(StrBuf* out, uint32_t cp) {
    if (cp < 0x80) return sb_push(out, (char)cp);
    if (cp < 0x800) {
        char buf[2] = {(char)(0xC0 | (cp >> 6)), (char)(0x80 | (cp & 0x3F))};
        return sb_append(out, buf, 2);
    }
    if (cp < 0x10000) {
        char buf[3] = {(char)(0xE0 | (cp >> 12)), (char)(0x80 | ((cp >> 6) & 0x3F)), (char)(0x80 | (cp & 0x3F))};
        return sb_append(out, buf, 3);
    }
    char buf[4] = {
        (char)(0xF0 | (cp >> 18)), (char)(0x80 | ((cp >> 12) & 0x3F)),
        (char)(0x80 | ((cp >> 6) & 0x3F)), (char)(0x80 | (cp & 0x3F))
    };
    return sb_append(out, buf, 4);
}

static bool j_parse_string(JsonCursor* c, StrBuf* out) {
    j_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    ++c->p;
    out->len = 0;
    if (out->data) out->data[0] = '\0';
    const char* seg = c->p;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') return sb_append(out, seg, (size_t)(c->p - 1 - seg));
        if (ch == '\\') {
            if (!sb_append(out, seg, (size_t)(c->p - 1 - seg))) return false;
            if (c->p >= c->end) return false;
            char e = *c->p++;
            switch (e) {
                case '"': if (!sb_push(out, '"')) return false; break;
                case '\\': if (!sb_push(out, '\\')) return false; break;
                case '/': if (!sb_push(out, '/')) return false; break;
                case 'b': if (!sb_push(out, '\b')) return false; break;
                case 'f': if (!sb_push(out, '\f')) return false; break;
                case 'n': if (!sb_push(out, '\n')) return false; break;
                case 'r': if (!sb_push(out, '\r')) return false; break;
                case 't': if (!sb_push(out, '\t')) return false; break;
                case 'u': {
                    uint32_t u1 = 0;
                    if (!j_parse_hex4(c, &u1)) return false;
                    if (u1 >= 0xD800 && u1 <= 0xDBFF && c->end - c->p >= 2 && c->p[0] == '\\' && c->p[1] == 'u') {
                        c->p += 2;
                        uint32_t u2 = 0;
                        if (!j_parse_hex4(c, &u2)) return false;
                        if (u2 >= 0xDC00 && u2 <= 0xDFFF) {
                            u1 = 0x10000 + (((u1 - 0xD800) << 10) | (u2 - 0xDC00));
                        }
                    }
                    if (!sb_append_utf8(out, u1)) return false;
                    break;
                }
                default: return false;
            }
            seg = c->p;
        }
    }
    return false;
}

static inline bool j_parse_byte_level_string(JsonCursor* c, uint8_t** buf, size_t* len, size_t* cap) {
    j_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    ++c->p;
    *len = 0;
    while (c->p < c->end) {
        uint8_t ch = (uint8_t)*c->p++;
        if (ch == '"') return true;
        uint32_t cp = 0;
        if (ch == '\\') {
            if (c->p >= c->end) return false;
            char e = *c->p++;
            switch (e) {
                case '"': cp = '"'; break;
                case '\\': cp = '\\'; break;
                case '/': cp = '/'; break;
                case 'b': cp = '\b'; break;
                case 'f': cp = '\f'; break;
                case 'n': cp = '\n'; break;
                case 'r': cp = '\r'; break;
                case 't': cp = '\t'; break;
                case 'u': if (!j_parse_hex4(c, &cp)) return false; break;
                default: return false;
            }
        } else if (ch < 0x80) {
            cp = ch;
        } else if ((ch & 0xE0) == 0xC0) {
            if (c->p >= c->end) return false;
            uint8_t c1 = (uint8_t)*c->p++;
            cp = ((uint32_t)(ch & 0x1F) << 6) | (c1 & 0x3F);
        } else {
            return false;
        }
        if (cp >= 512) return false;
        int16_t dec = BYTE_DECODER[cp];
        if (dec < 0) return false;
        if (*len == *cap) {
            size_t ncap = (*cap) ? (*cap) * 2 : 128;
            uint8_t* nb = (uint8_t*)realloc(*buf, ncap);
            if (!nb) return false;
            *buf = nb;
            *cap = ncap;
        }
        (*buf)[(*len)++] = (uint8_t)dec;
    }
    return false;
}

static inline bool j_parse_int(JsonCursor* c, int64_t* out) {
    j_skip_ws(c);
    if (c->p >= c->end) return false;
    bool neg = false;
    if (*c->p == '-') { neg = true; ++c->p; }
    if (c->p >= c->end || *c->p < '0' || *c->p > '9') return false;
    int64_t v = 0;
    while (c->p < c->end && *c->p >= '0' && *c->p <= '9') {
        v = v * 10 + (*c->p - '0');
        ++c->p;
    }
    *out = neg ? -v : v;
    return true;
}

static bool j_parse_bool(JsonCursor* c, bool* out) {
    j_skip_ws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "true", 4) == 0) { c->p += 4; *out = true; return true; }
    if (c->end - c->p >= 5 && memcmp(c->p, "false", 5) == 0) { c->p += 5; *out = false; return true; }
    return false;
}

static bool j_consume_null(JsonCursor* c) {
    j_skip_ws(c);
    if (c->end - c->p >= 4 && memcmp(c->p, "null", 4) == 0) { c->p += 4; return true; }
    return false;
}

static bool j_skip_string(JsonCursor* c) {
    j_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    ++c->p;
    while (c->p < c->end) {
        char ch = *c->p++;
        if (ch == '"') return true;
        if (ch == '\\') { if (c->p >= c->end) return false; ++c->p; }
    }
    return false;
}

static bool j_skip_value(JsonCursor* c) {
    j_skip_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') return j_skip_string(c);
    if (ch == '{' || ch == '[') {
        char open = ch, close = (ch == '{') ? '}' : ']';
        int depth = 1;
        ++c->p;
        while (c->p < c->end && depth > 0) {
            char x = *c->p++;
            if (x == '"') {
                while (c->p < c->end) {
                    char sc = *c->p++;
                    if (sc == '"') break;
                    if (sc == '\\' && c->p < c->end) ++c->p;
                }
            } else if (x == open) ++depth;
            else if (x == close) --depth;
        }
        return depth == 0;
    }
    while (c->p < c->end && *c->p != ',' && *c->p != '}' && *c->p != ']' &&
           *c->p != ' ' && *c->p != '\t' && *c->p != '\n' && *c->p != '\r') ++c->p;
    return true;
}

static bool sb_eq(const StrBuf* b, const char* s) {
    size_t n = strlen(s);
    return b->len == n && (n == 0 || memcmp(b->data, s, n) == 0);
}

static bool parse_pre_tokenizer(JsonCursor* cur, StrBuf* out_regex) {
    if (!j_consume(cur, '{')) return false;
    StrBuf key = {0}, type = {0}, pk = {0}, ptype = {0}, behavior = {0}, regex = {0}, rk = {0};
    bool ok_pieces = false, ok = true;
    if (!j_consume(cur, '}')) {
        while (true) {
            if (!j_parse_string(cur, &key) || !j_consume(cur, ':')) { ok = false; break; }
            if (sb_eq(&key, "type")) {
                if (!j_parse_string(cur, &type)) { ok = false; break; }
            } else if (sb_eq(&key, "pretokenizers")) {
                if (!j_consume(cur, '[')) { ok = false; break; }
                int count = 0;
                bool split_ok = false, bl_ok = false;
                if (!j_consume(cur, ']')) {
                    while (true) {
                        if (!j_consume(cur, '{')) { ok = false; break; }
                        ptype.len = behavior.len = regex.len = 0;
                        bool invert = false, add_prefix = false, use_regex = false;
                        if (!j_consume(cur, '}')) {
                            while (true) {
                                if (!j_parse_string(cur, &pk) || !j_consume(cur, ':')) { ok = false; break; }
                                if (sb_eq(&pk, "type")) { if (!j_parse_string(cur, &ptype)) { ok = false; break; } }
                                else if (sb_eq(&pk, "behavior")) { if (!j_parse_string(cur, &behavior)) { ok = false; break; } }
                                else if (sb_eq(&pk, "invert")) { if (!j_parse_bool(cur, &invert)) { ok = false; break; } }
                                else if (sb_eq(&pk, "add_prefix_space")) { if (!j_parse_bool(cur, &add_prefix)) { ok = false; break; } }
                                else if (sb_eq(&pk, "use_regex")) { if (!j_parse_bool(cur, &use_regex)) { ok = false; break; } }
                                else if (sb_eq(&pk, "pattern")) {
                                    if (!j_consume(cur, '{')) { ok = false; break; }
                                    if (!j_consume(cur, '}')) {
                                        while (true) {
                                            if (!j_parse_string(cur, &rk) || !j_consume(cur, ':')) { ok = false; break; }
                                            if (sb_eq(&rk, "Regex")) { if (!j_parse_string(cur, &regex)) { ok = false; break; } }
                                            else { if (!j_skip_value(cur)) { ok = false; break; } }
                                            if (j_consume(cur, '}')) break;
                                            if (!j_consume(cur, ',')) { ok = false; break; }
                                        }
                                    }
                                    if (!ok) break;
                                } else {
                                    if (!j_skip_value(cur)) { ok = false; break; }
                                }
                                if (j_consume(cur, '}')) break;
                                if (!j_consume(cur, ',')) { ok = false; break; }
                            }
                        }
                        if (!ok) break;
                        if (count == 0 && sb_eq(&ptype, "Split") && sb_eq(&behavior, "Isolated") && !invert && regex.len > 0) {
                            split_ok = true;
                            out_regex->len = 0;
                            sb_append(out_regex, regex.data, regex.len);
                        } else if (count == 1 && sb_eq(&ptype, "ByteLevel") && !add_prefix && !use_regex) {
                            bl_ok = true;
                        }
                        ++count;
                        if (j_consume(cur, ']')) break;
                        if (!j_consume(cur, ',')) { ok = false; break; }
                    }
                }
                if (!ok) break;
                ok_pieces = (count == 2 && split_ok && bl_ok);
            } else {
                if (!j_skip_value(cur)) { ok = false; break; }
            }
            if (j_consume(cur, '}')) break;
            if (!j_consume(cur, ',')) { ok = false; break; }
        }
    }
    bool res = ok && sb_eq(&type, "Sequence") && ok_pieces;
    free(key.data); free(type.data); free(pk.data); free(ptype.data);
    free(behavior.data); free(regex.data); free(rk.data);
    return res;
}

static bool parse_added_tokens(JsonCursor* cur, FastBpeEngine* eng) {
    if (!j_consume(cur, '[')) return false;
    if (j_consume(cur, ']')) return true;
    StrBuf key = {0}, content = {0};
    bool ok = true;
    while (true) {
        if (!j_consume(cur, '{')) { ok = false; break; }
        int32_t id = -1;
        content.len = 0;
        bool bad = false;
        if (!j_consume(cur, '}')) {
            while (true) {
                if (!j_parse_string(cur, &key) || !j_consume(cur, ':')) { ok = false; break; }
                if (sb_eq(&key, "id")) {
                    int64_t v = 0;
                    if (!j_parse_int(cur, &v)) { ok = false; break; }
                    id = (int32_t)v;
                } else if (sb_eq(&key, "content")) {
                    if (!j_parse_string(cur, &content)) { ok = false; break; }
                } else if (sb_eq(&key, "normalized") || sb_eq(&key, "lstrip") ||
                           sb_eq(&key, "rstrip") || sb_eq(&key, "single_word")) {
                    bool b = false;
                    if (!j_parse_bool(cur, &b)) { ok = false; break; }
                    if (b) bad = true;
                } else {
                    if (!j_skip_value(cur)) { ok = false; break; }
                }
                if (j_consume(cur, '}')) break;
                if (!j_consume(cur, ',')) { ok = false; break; }
            }
        }
        if (!ok || bad || id < 0 || content.len == 0) { ok = false; break; }
        if (eng->num_specials == eng->cap_specials) {
            size_t ncap = eng->cap_specials ? eng->cap_specials * 2 : 32;
            SpecialToken* ns = (SpecialToken*)realloc(eng->specials, ncap * sizeof(SpecialToken));
            if (!ns) { ok = false; break; }
            eng->specials = ns;
            eng->cap_specials = ncap;
        }
        char* copy = (char*)malloc(content.len + 1);
        if (!copy) { ok = false; break; }
        memcpy(copy, content.data, content.len + 1);
        eng->specials[eng->num_specials].content = copy;
        eng->specials[eng->num_specials].len = content.len;
        eng->specials[eng->num_specials].id = id;
        eng->num_specials++;
        if (j_consume(cur, ']')) break;
        if (!j_consume(cur, ',')) { ok = false; break; }
    }
    free(key.data);
    free(content.data);
    return ok;
}

static bool parse_model(JsonCursor* cur, FastBpeEngine* eng, uint8_t** seen_out, size_t* seen_len_out) {
    if (!j_consume(cur, '{')) return false;
    StrBuf key = {0}, type = {0}, sval = {0};
    bool ignore_merges = false, has_vocab = false, ok = true;
    uint8_t* seen = NULL;
    size_t seen_len = 0;
    uint8_t* tok_buf = NULL;
    size_t tok_len = 0, tok_cap = 0;

    if (!j_consume(cur, '}')) {
        while (true) {
            if (!j_parse_string(cur, &key) || !j_consume(cur, ':')) { ok = false; break; }
            if (sb_eq(&key, "type")) {
                if (!j_parse_string(cur, &type) || !sb_eq(&type, "BPE")) { ok = false; break; }
            } else if (sb_eq(&key, "dropout") || sb_eq(&key, "unk_token")) {
                if (!j_consume_null(cur)) { ok = false; break; }
            } else if (sb_eq(&key, "continuing_subword_prefix") || sb_eq(&key, "end_of_word_suffix")) {
                if (!j_consume_null(cur)) {
                    if (!j_parse_string(cur, &sval) || sval.len != 0) { ok = false; break; }
                }
            } else if (sb_eq(&key, "fuse_unk") || sb_eq(&key, "byte_fallback")) {
                bool b = false;
                if (!j_parse_bool(cur, &b) || b) { ok = false; break; }
            } else if (sb_eq(&key, "ignore_merges")) {
                if (!j_parse_bool(cur, &ignore_merges)) { ok = false; break; }
            } else if (sb_eq(&key, "vocab")) {
                if (!j_consume(cur, '{') || !engine_init_table(eng, 210000)) { ok = false; break; }
                seen_len = 262144;
                seen = (uint8_t*)calloc(seen_len, 1);
                if (!seen) { ok = false; break; }
                size_t count = 0;
                if (!j_consume(cur, '}')) {
                    while (true) {
                        if (!j_parse_byte_level_string(cur, &tok_buf, &tok_len, &tok_cap) || !j_consume(cur, ':')) {
                            ok = false; break;
                        }
                        int64_t rank = -1;
                        if (!j_parse_int(cur, &rank) || rank < 0 || count * 2 >= eng->table_cap) {
                            ok = false; break;
                        }
                        if (!engine_insert_token(eng, tok_buf, (uint32_t)tok_len, (uint32_t)rank)) {
                            ok = false; break;
                        }
                        if ((size_t)rank >= seen_len) {
                            size_t nlen = (size_t)rank + 1024;
                            uint8_t* ns = (uint8_t*)realloc(seen, nlen);
                            if (!ns) { ok = false; break; }
                            memset(ns + seen_len, 0, nlen - seen_len);
                            seen = ns;
                            seen_len = nlen;
                        }
                        seen[rank] = 1;
                        ++count;
                        if (j_consume(cur, '}')) break;
                        if (!j_consume(cur, ',')) { ok = false; break; }
                    }
                }
                if (!ok) break;
                eng->vocab_size = (int64_t)count;
                has_vocab = true;
            } else {
                if (!j_skip_value(cur)) { ok = false; break; }
            }
            if (j_consume(cur, '}')) break;
            if (!j_consume(cur, ',')) { ok = false; break; }
        }
    }
    bool matched = ok && sb_eq(&type, "BPE") && ignore_merges && has_vocab;
    free(key.data); free(type.data); free(sval.data); free(tok_buf);
    if (matched) {
        *seen_out = seen;
        *seen_len_out = seen_len;
        return true;
    }
    free(seen);
    return false;
}

static FastBpeEngine* load_from_json_bytes(const char* data, size_t len) {
    init_byte_decoder();
    JsonCursor cur = {data, data + len};
    if (!j_consume(&cur, '{')) return NULL;
    FastBpeEngine* eng = engine_create();
    if (!eng) return NULL;
    StrBuf key = {0}, regex = {0};
    bool normalizer_ok = true, pre_ok = false, model_ok = false, ok = true;
    uint8_t* seen = NULL;
    size_t seen_len = 0;

    if (!j_consume(&cur, '}')) {
        while (true) {
            if (!j_parse_string(&cur, &key) || !j_consume(&cur, ':')) { ok = false; break; }
            if (sb_eq(&key, "normalizer")) {
                if (!j_consume_null(&cur)) {
                    normalizer_ok = false;
                    if (!j_skip_value(&cur)) { ok = false; break; }
                }
            } else if (sb_eq(&key, "pre_tokenizer")) {
                pre_ok = parse_pre_tokenizer(&cur, &regex);
                if (!pre_ok || !sb_eq(&regex, O200K_REGEX)) { ok = false; break; }
            } else if (sb_eq(&key, "added_tokens")) {
                if (!parse_added_tokens(&cur, eng)) { ok = false; break; }
            } else if (sb_eq(&key, "model")) {
                model_ok = parse_model(&cur, eng, &seen, &seen_len);
                if (!model_ok) { ok = false; break; }
            } else {
                if (!j_skip_value(&cur)) { ok = false; break; }
            }
            if (j_consume(&cur, '}')) break;
            if (!j_consume(&cur, ',')) { ok = false; break; }
        }
    }
    free(key.data);
    free(regex.data);
    if (!ok || !normalizer_ok || !pre_ok || !model_ok) {
        free(seen);
        engine_destroy(eng);
        return NULL;
    }
    for (size_t i = 0; i < eng->num_specials; ++i) {
        int32_t id = eng->specials[i].id;
        if (id >= 0 && (size_t)id < seen_len && seen[id]) {
            free(seen);
            engine_destroy(eng);
            return NULL;
        }
    }
    free(seen);

    if (eng->num_specials > 0) {
        for (size_t i = 0; i < eng->num_specials; ++i) {
            eng->special_first_byte[(uint8_t)eng->specials[i].content[0]] = 1;
        }
        if (eng->specials[0].len >= 2) {
            uint8_t b0 = (uint8_t)eng->specials[0].content[0];
            uint8_t b1 = (uint8_t)eng->specials[0].content[1];
            bool same = true;
            for (size_t i = 1; i < eng->num_specials; ++i) {
                if (eng->specials[i].len < 2 ||
                    (uint8_t)eng->specials[i].content[0] != b0 ||
                    (uint8_t)eng->specials[i].content[1] != b1) {
                    same = false;
                    break;
                }
            }
            if (same) {
                eng->has_common_prefix2 = true;
                eng->prefix2[0] = b0;
                eng->prefix2[1] = b1;
            }
        }
    }
    return eng;
}

/* ---------------- UTF-8 decoder & exact O200K pre-tokenizer ---------------- */

static inline uint32_t decode_utf8(const uint8_t* p, const uint8_t* end, size_t* clen) {
    uint8_t b0 = p[0];
    if (b0 < 0x80) { *clen = 1; return b0; }
    if ((b0 & 0xE0) == 0xC0 && p + 1 < end) {
        *clen = 2;
        return ((uint32_t)(b0 & 0x1F) << 6) | (p[1] & 0x3F);
    }
    if ((b0 & 0xF0) == 0xE0 && p + 2 < end) {
        *clen = 3;
        return ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (p[2] & 0x3F);
    }
    if ((b0 & 0xF8) == 0xF0 && p + 3 < end) {
        *clen = 4;
        return ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
               ((uint32_t)(p[2] & 0x3F) << 6) | (p[3] & 0x3F);
    }
    *clen = 1;
    return 0xFFFD;
}

static inline size_t match_contraction(const uint8_t* p, const uint8_t* end) {
    if (p >= end || p[0] != '\'') return 0;
    size_t rem = (size_t)(end - p);
    if (rem < 2) return 0;
    uint8_t c1 = p[1], l1 = c1 | 0x20;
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
    const uint8_t* last_u_that_is_l = NULL;
    while (p < end) {
        size_t cl;
        uint32_t cp = decode_utf8(p, end, &cl);
        uint8_t cls = uc_class(cp);
        if (cls & UC_U) {
            if (cls & UC_LOW) last_u_that_is_l = p + cl;
            p += cl;
        } else break;
    }
    const uint8_t* l_start = p;
    while (p < end) {
        size_t cl;
        uint32_t cp = decode_utf8(p, end, &cl);
        if (uc_class(cp) & UC_LOW) p += cl;
        else break;
    }
    if (p > l_start) return p;
    return last_u_that_is_l;
}

static inline const uint8_t* match_u_plus_l_star(const uint8_t* q, const uint8_t* end) {
    const uint8_t* p = q;
    while (p < end) {
        size_t cl;
        uint32_t cp = decode_utf8(p, end, &cl);
        if (uc_class(cp) & UC_U) p += cl;
        else break;
    }
    if (p == q) return NULL;
    while (p < end) {
        size_t cl;
        uint32_t cp = decode_utf8(p, end, &cl);
        if (uc_class(cp) & UC_LOW) p += cl;
        else break;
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
            return p + match_contraction(p, end);
        }
        if (b0 != '\r' && b0 != '\n' && !(b0 >= '0' && b0 <= '9') && !(b0 >= 'A' && b0 <= 'Z')) {
            if (pos + 1 < end) {
                uint8_t b1 = pos[1];
                if (b1 >= 'a' && b1 <= 'z') {
                    const uint8_t* p = pos + 2;
                    while (p < end && *p >= 'a' && *p <= 'z') ++p;
                    if (p < end && *p >= 0x80) goto general;
                    return p + match_contraction(p, end);
                }
                if (b1 >= 'A' && b1 <= 'Z') {
                    const uint8_t* p = pos + 2;
                    while (p < end && *p >= 'A' && *p <= 'Z') ++p;
                    if (p < end && *p >= 0x80) goto general;
                    while (p < end && *p >= 'a' && *p <= 'z') ++p;
                    if (p < end && *p >= 0x80) goto general;
                    return p + match_contraction(p, end);
                }
            }
        }
        if (b0 >= 'A' && b0 <= 'Z') {
            const uint8_t* p = pos + 1;
            while (p < end && *p >= 'A' && *p <= 'Z') ++p;
            if (p < end && *p >= 0x80) goto general;
            while (p < end && *p >= 'a' && *p <= 'z') ++p;
            if (p < end && *p >= 0x80) goto general;
            return p + match_contraction(p, end);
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

general:;
    size_t cl0 = 0;
    uint32_t cp0 = decode_utf8(pos, end, &cl0);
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
            uint32_t cp = decode_utf8(p, end, &cl);
            if (uc_class(cp) & UC_N) p += cl;
            else break;
        }
        return p;
    }
    if (cp0 == ' ') {
        const uint8_t* q = pos + 1;
        if (q < end) {
            size_t cl1;
            uint32_t cp1 = decode_utf8(q, end, &cl1);
            if (!(uc_class(cp1) & (UC_WS | UC_L | UC_N))) {
                const uint8_t* p = q + cl1;
                while (p < end) {
                    size_t cl;
                    uint32_t cp = decode_utf8(p, end, &cl);
                    if (!(uc_class(cp) & (UC_WS | UC_L | UC_N))) p += cl;
                    else break;
                }
                while (p < end && (*p == '\r' || *p == '\n' || *p == '/')) ++p;
                return p;
            }
        }
    } else if (!(cls0 & (UC_WS | UC_L | UC_N))) {
        const uint8_t* p = pos + cl0;
        while (p < end) {
            size_t cl;
            uint32_t cp = decode_utf8(p, end, &cl);
            if (!(uc_class(cp) & (UC_WS | UC_L | UC_N))) p += cl;
            else break;
        }
        while (p < end && (*p == '\r' || *p == '\n' || *p == '/')) ++p;
        return p;
    }
    if (cls0 & UC_WS) {
        const uint8_t* p = pos;
        const uint8_t* last_nl_end = NULL;
        const uint8_t* last_ws_start = pos;
        while (p < end) {
            size_t cl;
            uint32_t cp = decode_utf8(p, end, &cl);
            if (!(uc_class(cp) & UC_WS)) break;
            last_ws_start = p;
            p += cl;
            if (cp == '\r' || cp == '\n') last_nl_end = p;
        }
        if (last_nl_end != NULL) return last_nl_end;
        if (p == end) return p;
        if (last_ws_start > pos) return last_ws_start;
        return p;
    }
    return pos + cl0;
}

/* ---------------- BPE encoding ---------------- */

typedef struct {
    uint32_t pos;
    uint32_t rank;
} Part;

static inline void bpe_encode_piece(const FastBpeEngine* eng, const uint8_t* piece, uint32_t len, I32Vec* out) {
    if (len == 0) return;
    if (len == 1) { i32_push(out, (int32_t)eng->byte_rank[piece[0]]); return; }
    if (len == 2) {
        uint32_t r = eng->pair_rank[((uint32_t)piece[0] << 8) | piece[1]];
        if (r != NO_RANK) i32_push(out, (int32_t)r);
        else {
            i32_push(out, (int32_t)eng->byte_rank[piece[0]]);
            i32_push(out, (int32_t)eng->byte_rank[piece[1]]);
        }
        return;
    }
    uint32_t direct = engine_lookup(eng, piece, len);
    if (direct != NO_RANK) { i32_push(out, (int32_t)direct); return; }

    Part stack_parts[257];
    Part* heap_parts = NULL;
    Part* parts = stack_parts;
    if (len > 255) {
        heap_parts = (Part*)malloc((size_t)(len + 1) * sizeof(Part));
        parts = heap_parts;
    }

    uint32_t n = len + 1;
    uint32_t min_rank = NO_RANK, min_idx = 0;
    for (uint32_t i = 0; i < len - 1; ++i) {
        uint32_t r = eng->pair_rank[((uint32_t)piece[i] << 8) | piece[i + 1]];
        parts[i].pos = i;
        parts[i].rank = r;
        if (r < min_rank) { min_rank = r; min_idx = i; }
    }
    parts[len - 1].pos = len - 1; parts[len - 1].rank = NO_RANK;
    parts[len].pos = len;         parts[len].rank = NO_RANK;

    while (min_rank != NO_RANK) {
        uint32_t i = min_idx;
        memmove(&parts[i + 1], &parts[i + 2], (size_t)(n - i - 2) * sizeof(Part));
        --n;
        if (i + 2 < n) parts[i].rank = engine_lookup(eng, piece + parts[i].pos, parts[i + 2].pos - parts[i].pos);
        else parts[i].rank = NO_RANK;
        if (i > 0) parts[i - 1].rank = engine_lookup(eng, piece + parts[i - 1].pos, parts[i + 1].pos - parts[i - 1].pos);
        min_rank = NO_RANK;
        min_idx = 0;
        uint32_t limit = n - 2;
        for (uint32_t j = 0; j < limit; ++j) {
            if (parts[j].rank < min_rank) { min_rank = parts[j].rank; min_idx = j; }
        }
    }

    for (uint32_t i = 0; i < n - 1; ++i) {
        i32_push(out, (int32_t)engine_lookup(eng, piece + parts[i].pos, parts[i + 1].pos - parts[i].pos));
    }
    free(heap_parts);
}

static inline void encode_ordinary_span(const FastBpeEngine* eng, const uint8_t* ptr, const uint8_t* end, I32Vec* out) {
    while (ptr < end) {
        const uint8_t* next = next_o200k_piece(ptr, end);
        bpe_encode_piece(eng, ptr, (uint32_t)(next - ptr), out);
        ptr = next;
    }
}

static inline void encode_document(const FastBpeEngine* eng, const uint8_t* ptr, size_t len, I32Vec* out) {
    const uint8_t* end = ptr + len;
    if (eng->num_specials == 0) { encode_ordinary_span(eng, ptr, end, out); return; }
    if (eng->has_common_prefix2) {
        uint8_t b0 = eng->prefix2[0], b1 = eng->prefix2[1];
        const uint8_t* scan = ptr;
        const uint8_t* seg_start = ptr;
        while (scan < end) {
            const uint8_t* hit = (const uint8_t*)memchr(scan, b0, (size_t)(end - scan));
            if (!hit) break;
            if (hit + 1 < end && hit[1] == b1) {
                int32_t matched_id = -1;
                size_t matched_len = 0;
                size_t rem = (size_t)(end - hit);
                for (size_t i = 0; i < eng->num_specials; ++i) {
                    if (eng->specials[i].len <= rem && memcmp(hit, eng->specials[i].content, eng->specials[i].len) == 0) {
                        matched_id = eng->specials[i].id;
                        matched_len = eng->specials[i].len;
                        break;
                    }
                }
                if (matched_id >= 0) {
                    if (hit > seg_start) encode_ordinary_span(eng, seg_start, hit, out);
                    i32_push(out, matched_id);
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
        if (eng->special_first_byte[*scan]) {
            int32_t matched_id = -1;
            size_t matched_len = 0;
            size_t rem = (size_t)(end - scan);
            for (size_t i = 0; i < eng->num_specials; ++i) {
                if (eng->specials[i].len <= rem && memcmp(scan, eng->specials[i].content, eng->specials[i].len) == 0) {
                    matched_id = eng->specials[i].id;
                    matched_len = eng->specials[i].len;
                    break;
                }
            }
            if (matched_id >= 0) {
                if (scan > seg_start) encode_ordinary_span(eng, seg_start, scan, out);
                i32_push(out, matched_id);
                seg_start = scan + matched_len;
                scan = seg_start;
                continue;
            }
        }
        ++scan;
    }
    if (seg_start < end) encode_ordinary_span(eng, seg_start, end, out);
}

/* ---------------- Multi-threaded Arrow chunk encoding ---------------- */

typedef struct {
    const uint8_t* data;
    const void* offsets;
    const uint8_t* validity;
    int64_t length;
    int64_t array_offset;
    int32_t is_large;
} ArrowStringChunk;

typedef struct {
    const int32_t* offsets;
    const int32_t* ids;
    int64_t num_rows;
    int64_t num_tokens;
} OutputChunkView;

typedef struct {
    int chunk_idx;
    int64_t start_row;
    int64_t end_row;
} BlockSpec;

typedef struct {
    I32Vec offsets;
    I32Vec ids;
} BlockOutput;

typedef struct {
    BlockOutput* blocks;
    size_t num_blocks;
    OutputChunkView* views;
    size_t num_views;
} EncodeResult;

typedef struct {
    const FastBpeEngine* eng;
    const ArrowStringChunk* chunks;
    const BlockSpec* specs;
    size_t num_specs;
    BlockOutput* blocks;
    atomic_size_t next_block;
    int32_t eos_id;
    int32_t cap;
    bool do_eos;
    bool truncate;
} WorkerCtx;

static inline bool is_valid_row(const uint8_t* validity, int64_t idx) {
    if (!validity) return true;
    return ((validity[idx >> 3] >> (idx & 7)) & 1) != 0;
}

static void* worker_fn(void* arg) {
    WorkerCtx* ctx = (WorkerCtx*)arg;
    I32Vec row_buf;
    i32_init(&row_buf, ctx->truncate ? 4096 : 0);
    while (true) {
        size_t b = atomic_fetch_add_explicit(&ctx->next_block, 1, memory_order_relaxed);
        if (b >= ctx->num_specs) break;
        const BlockSpec* sp = &ctx->specs[b];
        const ArrowStringChunk* ch = &ctx->chunks[sp->chunk_idx];
        BlockOutput* out = &ctx->blocks[b];
        size_t nr = (size_t)(sp->end_row - sp->start_row);
        i32_init(&out->offsets, nr + 1);
        i32_push(&out->offsets, 0);
        i32_init(&out->ids, nr * 1024);

        for (int64_t r = sp->start_row; r < sp->end_row; ++r) {
            int64_t abs_r = ch->array_offset + r;
            if (!is_valid_row(ch->validity, abs_r)) continue;
            int64_t s0, s1;
            if (ch->is_large) {
                const int64_t* off = (const int64_t*)ch->offsets;
                s0 = off[abs_r]; s1 = off[abs_r + 1];
            } else {
                const int32_t* off = (const int32_t*)ch->offsets;
                s0 = off[abs_r]; s1 = off[abs_r + 1];
            }
            if (s1 <= s0) continue;
            if (!ctx->truncate) {
                encode_document(ctx->eng, ch->data + s0, (size_t)(s1 - s0), &out->ids);
                if (ctx->do_eos) i32_push(&out->ids, ctx->eos_id);
                i32_push(&out->offsets, (int32_t)out->ids.len);
            } else {
                row_buf.len = 0;
                encode_document(ctx->eng, ch->data + s0, (size_t)(s1 - s0), &row_buf);
                int32_t kept = (int32_t)row_buf.len;
                if (kept > ctx->cap) kept = ctx->cap;
                i32_append(&out->ids, row_buf.data, (size_t)kept);
                if (ctx->do_eos) i32_push(&out->ids, ctx->eos_id);
                i32_push(&out->offsets, (int32_t)out->ids.len);
            }
        }
    }
    free(row_buf.data);
    return NULL;
}

void* bpe_load_json(const char* data, size_t len, int is_path) {
    if (is_path) {
        char* path = (char*)malloc(len + 1);
        if (!path) return NULL;
        memcpy(path, data, len);
        path[len] = '\0';
        FILE* f = fopen(path, "rb");
        free(path);
        if (!f) return NULL;
        if (fseek(f, 0, SEEK_END) != 0) { fclose(f); return NULL; }
        long sz = ftell(f);
        if (sz <= 0) { fclose(f); return NULL; }
        rewind(f);
        char* buf = (char*)malloc((size_t)sz);
        if (!buf) { fclose(f); return NULL; }
        size_t rd = fread(buf, 1, (size_t)sz, f);
        fclose(f);
        if (rd != (size_t)sz) { free(buf); return NULL; }
        FastBpeEngine* eng = load_from_json_bytes(buf, (size_t)sz);
        free(buf);
        return eng;
    }
    return load_from_json_bytes(data, len);
}

void bpe_free(void* handle) {
    engine_destroy((FastBpeEngine*)handle);
}

int64_t bpe_vocab_size(void* handle) {
    const FastBpeEngine* eng = (const FastBpeEngine*)handle;
    return eng ? (eng->vocab_size + (int64_t)eng->num_specials) : 0;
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
    const FastBpeEngine* eng = (const FastBpeEngine*)handle;
    EncodeResult* res = (EncodeResult*)calloc(1, sizeof(EncodeResult));
    if (!eng || num_chunks <= 0) {
        *out_kept_rows = 0; *out_total_tokens = 0;
        *out_num_out_chunks = 0; *out_max_chunk_tokens = 0;
        return res;
    }

    const int64_t BLOCK_ROWS = 4096;
    size_t num_specs = 0;
    for (int c = 0; c < num_chunks; ++c) {
        num_specs += (size_t)((chunks[c].length + BLOCK_ROWS - 1) / BLOCK_ROWS);
    }
    BlockSpec* specs = (BlockSpec*)malloc(num_specs * sizeof(BlockSpec));
    size_t si = 0;
    for (int c = 0; c < num_chunks; ++c) {
        int64_t n = chunks[c].length;
        for (int64_t s = 0; s < n; s += BLOCK_ROWS) {
            specs[si].chunk_idx = c;
            specs[si].start_row = s;
            specs[si].end_row = (s + BLOCK_ROWS < n) ? (s + BLOCK_ROWS) : n;
            ++si;
        }
    }

    res->blocks = (BlockOutput*)calloc(num_specs, sizeof(BlockOutput));
    res->num_blocks = num_specs;

    bool do_eos = (append_eos != 0 && eos_id >= 0);
    int32_t threads = num_threads < 1 ? 1 : num_threads;
    if ((size_t)threads > num_specs) threads = (int32_t)num_specs;

    WorkerCtx ctx;
    ctx.eng = eng;
    ctx.chunks = chunks;
    ctx.specs = specs;
    ctx.num_specs = num_specs;
    ctx.blocks = res->blocks;
    atomic_init(&ctx.next_block, 0);
    ctx.eos_id = eos_id;
    ctx.cap = do_eos ? (max_length - 1) : max_length;
    ctx.do_eos = do_eos;
    ctx.truncate = (truncate != 0);

    if (threads <= 1) {
        worker_fn(&ctx);
    } else {
        pthread_t* pool = (pthread_t*)malloc((size_t)(threads - 1) * sizeof(pthread_t));
        for (int t = 1; t < threads; ++t) pthread_create(&pool[t - 1], NULL, worker_fn, &ctx);
        worker_fn(&ctx);
        for (int t = 1; t < threads; ++t) pthread_join(pool[t - 1], NULL);
        free(pool);
    }
    free(specs);

    res->views = (OutputChunkView*)malloc(num_specs * sizeof(OutputChunkView));
    size_t vi = 0;
    int64_t row_acc = 0, tok_acc = 0, max_tok = 0;
    for (size_t b = 0; b < num_specs; ++b) {
        int64_t nr = (int64_t)res->blocks[b].offsets.len - 1;
        if (nr <= 0) continue;
        int64_t nt = (int64_t)res->blocks[b].ids.len;
        res->views[vi].offsets = res->blocks[b].offsets.data;
        res->views[vi].ids = res->blocks[b].ids.data;
        res->views[vi].num_rows = nr;
        res->views[vi].num_tokens = nt;
        ++vi;
        row_acc += nr;
        tok_acc += nt;
        if (nt > max_tok) max_tok = nt;
    }
    res->num_views = vi;
    *out_kept_rows = row_acc;
    *out_total_tokens = tok_acc;
    *out_num_out_chunks = (int64_t)vi;
    *out_max_chunk_tokens = max_tok;
    return res;
}

const OutputChunkView* bpe_result_views(void* res_handle) {
    EncodeResult* res = (EncodeResult*)res_handle;
    return (res && res->num_views > 0) ? res->views : NULL;
}

void bpe_free_result(void* res_handle) {
    EncodeResult* res = (EncodeResult*)res_handle;
    if (!res) return;
    for (size_t i = 0; i < res->num_blocks; ++i) {
        free(res->blocks[i].offsets.data);
        free(res->blocks[i].ids.data);
    }
    free(res->blocks);
    free(res->views);
    free(res);
}
