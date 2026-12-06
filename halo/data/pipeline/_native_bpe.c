#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "_unicode_table.h"

/* -------------------------------------------------------------------------
 * Fast 64-bit hash
 * ------------------------------------------------------------------------- */
static inline uint64_t hash_bytes(const uint8_t *data, size_t len) {
    uint64_t h = 0xcbf29ce484222325ULL ^ (uint64_t)len;
    size_t i = 0;
    while (i + 8 <= len) {
        uint64_t v;
        memcpy(&v, data + i, 8);
        h ^= v;
        h *= 0x100000001b3ULL;
        i += 8;
    }
    while (i < len) {
        h ^= data[i++];
        h *= 0x100000001b3ULL;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h;
}

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdULL;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ULL;
    x ^= x >> 33;
    return x;
}

/* -------------------------------------------------------------------------
 * Dynamic buffers (byte string & int32 array)
 * ------------------------------------------------------------------------- */
typedef struct {
    char *data;
    size_t len;
    size_t cap;
} StrBuf;

static inline void sb_init(StrBuf *sb) {
    sb->data = NULL;
    sb->len = 0;
    sb->cap = 0;
}

static inline void sb_free(StrBuf *sb) {
    free(sb->data);
    sb->data = NULL;
    sb->len = sb->cap = 0;
}

static inline bool sb_reserve(StrBuf *sb, size_t need) {
    if (need <= sb->cap) return true;
    size_t ncap = sb->cap ? sb->cap * 2 : 64;
    while (ncap < need) ncap *= 2;
    char *nd = (char *)realloc(sb->data, ncap);
    if (!nd) return false;
    sb->data = nd;
    sb->cap = ncap;
    return true;
}

static inline bool sb_push(StrBuf *sb, char c) {
    if (sb->len + 1 > sb->cap && !sb_reserve(sb, sb->len + 1)) return false;
    sb->data[sb->len++] = c;
    return true;
}

static inline bool sb_append(StrBuf *sb, const char *s, size_t n) {
    if (n == 0) return true;
    if (sb->len + n > sb->cap && !sb_reserve(sb, sb->len + n)) return false;
    memcpy(sb->data + sb->len, s, n);
    sb->len += n;
    return true;
}

typedef struct {
    int32_t *data;
    size_t len;
    size_t cap;
} I32Vec;

static inline void iv_init(I32Vec *v) {
    v->data = NULL;
    v->len = 0;
    v->cap = 0;
}

static inline void iv_free(I32Vec *v) {
    free(v->data);
    v->data = NULL;
    v->len = v->cap = 0;
}

static inline bool iv_reserve(I32Vec *v, size_t need) {
    if (need <= v->cap) return true;
    size_t ncap = v->cap ? v->cap * 2 : 256;
    while (ncap < need) ncap *= 2;
    int32_t *nd = (int32_t *)realloc(v->data, ncap * sizeof(int32_t));
    if (!nd) return false;
    v->data = nd;
    v->cap = ncap;
    return true;
}

static inline void iv_push(I32Vec *v, int32_t x) {
    if (v->len + 1 > v->cap) iv_reserve(v, v->len + 1);
    v->data[v->len++] = x;
}

static inline void iv_append(I32Vec *v, const int32_t *src, size_t n) {
    if (v->len + n > v->cap) iv_reserve(v, v->len + n);
    memcpy(v->data + v->len, src, n * sizeof(int32_t));
    v->len += n;
}

/* -------------------------------------------------------------------------
 * GPT-2 ByteLevel Unicode -> raw byte decoder
 * ------------------------------------------------------------------------- */
static int16_t g_cp_to_byte[512];
static bool g_byte_decoder_ready = false;

static void init_byte_decoder(void) {
    if (g_byte_decoder_ready) return;
    for (int i = 0; i < 512; ++i) g_cp_to_byte[i] = -1;
    bool direct[256] = {0};
    for (int b = '!'; b <= '~'; ++b) direct[b] = true;
    for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
    for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (direct[b]) {
            g_cp_to_byte[b] = (int16_t)b;
        } else {
            g_cp_to_byte[256 + extra] = (int16_t)b;
            ++extra;
        }
    }
    g_byte_decoder_ready = true;
}

static bool decode_bytelevel_utf8(const char *s, size_t len, StrBuf *out) {
    out->len = 0;
    if (!sb_reserve(out, len)) return false;
    const uint8_t *p = (const uint8_t *)s;
    const uint8_t *end = p + len;
    while (p < end) {
        uint32_t cp = 0;
        uint8_t b0 = *p++;
        if (b0 < 0x80) {
            cp = b0;
        } else if ((b0 & 0xE0) == 0xC0 && p < end) {
            cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(*p++ & 0x3F);
        } else if ((b0 & 0xF0) == 0xE0 && p + 1 < end) {
            cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(p[0] & 0x3F) << 6) | (uint32_t)(p[1] & 0x3F);
            p += 2;
        } else if ((b0 & 0xF8) == 0xF0 && p + 2 < end) {
            cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(p[0] & 0x3F) << 12) |
                 ((uint32_t)(p[1] & 0x3F) << 6) | (uint32_t)(p[2] & 0x3F);
            p += 3;
        } else {
            return false;
        }
        if (cp >= 512 || g_cp_to_byte[cp] < 0) return false;
        out->data[out->len++] = (char)(uint8_t)g_cp_to_byte[cp];
    }
    return true;
}

/* -------------------------------------------------------------------------
 * Minimal fast JSON scanner for tokenizer.json
 * ------------------------------------------------------------------------- */
typedef struct {
    const char *p;
    const char *end;
} JsonCursor;

static inline void jc_skip_ws(JsonCursor *c) {
    while (c->p < c->end && (*c->p == ' ' || *c->p == '\t' || *c->p == '\n' || *c->p == '\r')) ++c->p;
}

static int hex4(const char *h) {
    int v = 0;
    for (int i = 0; i < 4; ++i) {
        char ch = h[i];
        v <<= 4;
        if (ch >= '0' && ch <= '9') v |= (ch - '0');
        else if (ch >= 'a' && ch <= 'f') v |= (ch - 'a' + 10);
        else if (ch >= 'A' && ch <= 'F') v |= (ch - 'A' + 10);
        else return -1;
    }
    return v;
}

static bool jc_parse_string(JsonCursor *c, StrBuf *out) {
    jc_skip_ws(c);
    if (c->p >= c->end || *c->p != '"') return false;
    ++c->p;
    out->len = 0;
    const char *start = c->p;
    while (c->p < c->end) {
        char ch = *c->p;
        if (ch == '"') {
            sb_append(out, start, (size_t)(c->p - start));
            ++c->p;
            return true;
        }
        if (ch == '\\') {
            sb_append(out, start, (size_t)(c->p - start));
            ++c->p;
            if (c->p >= c->end) return false;
            char esc = *c->p++;
            switch (esc) {
                case '"': sb_push(out, '"'); break;
                case '\\': sb_push(out, '\\'); break;
                case '/': sb_push(out, '/'); break;
                case 'b': sb_push(out, '\b'); break;
                case 'f': sb_push(out, '\f'); break;
                case 'n': sb_push(out, '\n'); break;
                case 'r': sb_push(out, '\r'); break;
                case 't': sb_push(out, '\t'); break;
                case 'u': {
                    if (c->p + 4 > c->end) return false;
                    int u1 = hex4(c->p);
                    if (u1 < 0) return false;
                    c->p += 4;
                    uint32_t cp = (uint32_t)u1;
                    if (cp >= 0xD800 && cp <= 0xDBFF && c->p + 6 <= c->end && c->p[0] == '\\' && c->p[1] == 'u') {
                        int u2 = hex4(c->p + 2);
                        if (u2 >= 0xDC00 && u2 <= 0xDFFF) {
                            c->p += 6;
                            cp = 0x10000 + (((cp - 0xD800) << 10) | ((uint32_t)u2 - 0xDC00));
                        }
                    }
                    if (cp < 0x80) {
                        sb_push(out, (char)cp);
                    } else if (cp < 0x800) {
                        sb_push(out, (char)(0xC0 | (cp >> 6)));
                        sb_push(out, (char)(0x80 | (cp & 0x3F)));
                    } else if (cp < 0x10000) {
                        sb_push(out, (char)(0xE0 | (cp >> 12)));
                        sb_push(out, (char)(0x80 | ((cp >> 6) & 0x3F)));
                        sb_push(out, (char)(0x80 | (cp & 0x3F)));
                    } else {
                        sb_push(out, (char)(0xF0 | (cp >> 18)));
                        sb_push(out, (char)(0x80 | ((cp >> 12) & 0x3F)));
                        sb_push(out, (char)(0x80 | ((cp >> 6) & 0x3F)));
                        sb_push(out, (char)(0x80 | (cp & 0x3F)));
                    }
                    break;
                }
                default:
                    return false;
            }
            start = c->p;
        } else {
            ++c->p;
        }
    }
    return false;
}

static bool jc_parse_int(JsonCursor *c, int64_t *out) {
    jc_skip_ws(c);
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

static bool jc_parse_bool(JsonCursor *c, bool *out) {
    jc_skip_ws(c);
    if (c->p + 4 <= c->end && memcmp(c->p, "true", 4) == 0) { c->p += 4; *out = true; return true; }
    if (c->p + 5 <= c->end && memcmp(c->p, "false", 5) == 0) { c->p += 5; *out = false; return true; }
    return false;
}

static bool jc_skip_value(JsonCursor *c) {
    jc_skip_ws(c);
    if (c->p >= c->end) return false;
    char ch = *c->p;
    if (ch == '"') {
        ++c->p;
        while (c->p < c->end) {
            if (*c->p == '\\') { c->p += 2; continue; }
            if (*c->p == '"') { ++c->p; return true; }
            ++c->p;
        }
        return false;
    }
    if (ch == '{') {
        ++c->p;
        jc_skip_ws(c);
        if (c->p < c->end && *c->p == '}') { ++c->p; return true; }
        while (c->p < c->end) {
            if (!jc_skip_value(c)) return false;
            jc_skip_ws(c);
            if (c->p >= c->end || *c->p != ':') return false;
            ++c->p;
            if (!jc_skip_value(c)) return false;
            jc_skip_ws(c);
            if (c->p >= c->end) return false;
            if (*c->p == ',') { ++c->p; continue; }
            if (*c->p == '}') { ++c->p; return true; }
            return false;
        }
        return false;
    }
    if (ch == '[') {
        ++c->p;
        jc_skip_ws(c);
        if (c->p < c->end && *c->p == ']') { ++c->p; return true; }
        while (c->p < c->end) {
            if (!jc_skip_value(c)) return false;
            jc_skip_ws(c);
            if (c->p >= c->end) return false;
            if (*c->p == ',') { ++c->p; continue; }
            if (*c->p == ']') { ++c->p; return true; }
            return false;
        }
        return false;
    }
    while (c->p < c->end && *c->p != ',' && *c->p != '}' && *c->p != ']' &&
           *c->p != ' ' && *c->p != '\t' && *c->p != '\n' && *c->p != '\r') {
        ++c->p;
    }
    return true;
}

static inline bool sb_eq(const StrBuf *sb, const char *lit) {
    size_t n = strlen(lit);
    return sb->len == n && memcmp(sb->data, lit, n) == 0;
}

/* -------------------------------------------------------------------------
 * Open-addressed VocabTable: raw bytes -> int32 token id
 * ------------------------------------------------------------------------- */
typedef struct {
    uint64_t hash;
    uint32_t offset;
    uint32_t len;
    int32_t id;
} VocabSlot;

typedef struct {
    uint8_t *arena;
    size_t arena_len;
    size_t arena_cap;
    VocabSlot *slots;
    uint32_t mask;
} VocabTable;

static bool vt_init(VocabTable *vt, size_t expected) {
    size_t cap = 1024;
    while (cap < expected * 2) cap <<= 1;
    vt->slots = (VocabSlot *)malloc(cap * sizeof(VocabSlot));
    if (!vt->slots) return false;
    for (size_t i = 0; i < cap; ++i) vt->slots[i].id = -1;
    vt->mask = (uint32_t)(cap - 1);
    vt->arena_cap = expected * 8;
    vt->arena = (uint8_t *)malloc(vt->arena_cap);
    vt->arena_len = 0;
    return vt->arena != NULL;
}

static void vt_free(VocabTable *vt) {
    free(vt->slots);
    free(vt->arena);
    vt->slots = NULL;
    vt->arena = NULL;
}

static void vt_insert(VocabTable *vt, const uint8_t *data, size_t len, int32_t id) {
    uint64_t h = hash_bytes(data, len);
    uint32_t idx = (uint32_t)h & vt->mask;
    while (vt->slots[idx].id >= 0) {
        if (vt->slots[idx].hash == h && vt->slots[idx].len == len &&
            memcmp(vt->arena + vt->slots[idx].offset, data, len) == 0) {
            return;
        }
        idx = (idx + 1) & vt->mask;
    }
    if (vt->arena_len + len > vt->arena_cap) {
        size_t ncap = vt->arena_cap * 2 + len;
        vt->arena = (uint8_t *)realloc(vt->arena, ncap);
        vt->arena_cap = ncap;
    }
    uint32_t off = (uint32_t)vt->arena_len;
    memcpy(vt->arena + off, data, len);
    vt->arena_len += len;
    vt->slots[idx].hash = h;
    vt->slots[idx].offset = off;
    vt->slots[idx].len = (uint32_t)len;
    vt->slots[idx].id = id;
}

static inline int32_t vt_find_with_hash(const VocabTable *vt, const uint8_t *data, size_t len, uint64_t h) {
    uint32_t idx = (uint32_t)h & vt->mask;
    for (;;) {
        const VocabSlot *s = &vt->slots[idx];
        if (s->id < 0) return -1;
        if (s->hash == h && s->len == len && memcmp(vt->arena + s->offset, data, len) == 0) {
            return s->id;
        }
        idx = (idx + 1) & vt->mask;
    }
}

static inline int32_t vt_find(const VocabTable *vt, const uint8_t *data, size_t len) {
    return vt_find_with_hash(vt, data, len, hash_bytes(data, len));
}

/* -------------------------------------------------------------------------
 * Open-addressed MergeTable: (a << 32 | b) -> (rank << 32 | new_id)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint64_t key;
    uint64_t val;
} MergeSlot;

typedef struct {
    MergeSlot *slots;
    uint32_t mask;
} MergeTable;

static bool mt_init(MergeTable *mt, size_t expected) {
    size_t cap = 1024;
    while (cap < expected * 2) cap <<= 1;
    mt->slots = (MergeSlot *)malloc(cap * sizeof(MergeSlot));
    if (!mt->slots) return false;
    memset(mt->slots, 0xFF, cap * sizeof(MergeSlot)); /* key = UINT64_MAX */
    mt->mask = (uint32_t)(cap - 1);
    return true;
}

static void mt_free(MergeTable *mt) {
    free(mt->slots);
    mt->slots = NULL;
}

static void mt_insert(MergeTable *mt, uint32_t a, uint32_t b, uint32_t rank, uint32_t new_id) {
    uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
    uint32_t idx = (uint32_t)hash_u64(key) & mt->mask;
    while (mt->slots[idx].key != UINT64_MAX) {
        if (mt->slots[idx].key == key) return;
        idx = (idx + 1) & mt->mask;
    }
    mt->slots[idx].key = key;
    mt->slots[idx].val = ((uint64_t)rank << 32) | (uint64_t)new_id;
}

static inline bool mt_find(const MergeTable *mt, uint32_t a, uint32_t b, uint32_t *out_rank, uint32_t *out_new_id) {
    uint64_t key = ((uint64_t)a << 32) | (uint64_t)b;
    uint32_t idx = (uint32_t)hash_u64(key) & mt->mask;
    for (;;) {
        uint64_t k = mt->slots[idx].key;
        if (k == UINT64_MAX) return false;
        if (k == key) {
            uint64_t v = mt->slots[idx].val;
            *out_rank = (uint32_t)(v >> 32);
            *out_new_id = (uint32_t)(v & 0xFFFFFFFFu);
            return true;
        }
        idx = (idx + 1) & mt->mask;
    }
}

/* -------------------------------------------------------------------------
 * Compact Trie for added/special tokens (leftmost-first declaration order)
 * ------------------------------------------------------------------------- */
typedef struct {
    uint8_t ch;
    uint32_t next;
} TrieEdge;

typedef struct {
    int32_t token_id;
    int32_t decl_order;
    TrieEdge *edges;
    uint16_t n_edges;
    uint16_t cap_edges;
} TrieNode;

typedef struct {
    uint8_t first_byte[256];
    uint8_t unique_first[2];
    uint8_t n_unique_first;
    bool has_any;
    TrieNode *nodes;
    uint32_t n_nodes;
    uint32_t cap_nodes;
} SpecialMatcher;

static void sm_init(SpecialMatcher *sm) {
    memset(sm->first_byte, 0, sizeof(sm->first_byte));
    sm->unique_first[0] = sm->unique_first[1] = 0;
    sm->n_unique_first = 0;
    sm->has_any = false;
    sm->cap_nodes = 256;
    sm->nodes = (TrieNode *)calloc(sm->cap_nodes, sizeof(TrieNode));
    sm->n_nodes = 1;
    sm->nodes[0].token_id = -1;
    sm->nodes[0].decl_order = INT32_MAX;
}

static void sm_free(SpecialMatcher *sm) {
    for (uint32_t i = 0; i < sm->n_nodes; ++i) free(sm->nodes[i].edges);
    free(sm->nodes);
    sm->nodes = NULL;
}

static inline int32_t tn_find_edge(const TrieNode *tn, uint8_t b) {
    for (uint16_t i = 0; i < tn->n_edges; ++i) {
        if (tn->edges[i].ch == b) return (int32_t)tn->edges[i].next;
    }
    return -1;
}

static void sm_add(SpecialMatcher *sm, const char *s, size_t len, int32_t id, int32_t order) {
    if (len == 0) return;
    sm->has_any = true;
    uint8_t fb = (uint8_t)s[0];
    if (!sm->first_byte[fb]) {
        sm->first_byte[fb] = 1;
        if (sm->n_unique_first < 2) sm->unique_first[sm->n_unique_first] = fb;
        if (sm->n_unique_first < 3) sm->n_unique_first++;
    }
    uint32_t cur = 0;
    for (size_t i = 0; i < len; ++i) {
        uint8_t ch = (uint8_t)s[i];
        int32_t nxt = tn_find_edge(&sm->nodes[cur], ch);
        if (nxt < 0) {
            if (sm->n_nodes == sm->cap_nodes) {
                sm->cap_nodes *= 2;
                sm->nodes = (TrieNode *)realloc(sm->nodes, sm->cap_nodes * sizeof(TrieNode));
            }
            nxt = (int32_t)sm->n_nodes++;
            TrieNode *nn = &sm->nodes[nxt];
            nn->token_id = -1;
            nn->decl_order = INT32_MAX;
            nn->edges = NULL;
            nn->n_edges = 0;
            nn->cap_edges = 0;

            TrieNode *cn = &sm->nodes[cur];
            if (cn->n_edges == cn->cap_edges) {
                cn->cap_edges = cn->cap_edges ? (uint16_t)(cn->cap_edges * 2) : 4;
                cn->edges = (TrieEdge *)realloc(cn->edges, cn->cap_edges * sizeof(TrieEdge));
            }
            cn->edges[cn->n_edges].ch = ch;
            cn->edges[cn->n_edges].next = (uint32_t)nxt;
            cn->n_edges++;
        }
        cur = (uint32_t)nxt;
    }
    if (order < sm->nodes[cur].decl_order) {
        sm->nodes[cur].decl_order = order;
        sm->nodes[cur].token_id = id;
    }
}

static inline size_t sm_match_at(const SpecialMatcher *sm, const uint8_t *p, const uint8_t *end, int32_t *out_id) {
    uint32_t cur = 0;
    int32_t best_id = -1;
    size_t best_len = 0;
    const uint8_t *q = p;
    while (q < end) {
        int32_t nxt = tn_find_edge(&sm->nodes[cur], *q);
        if (nxt < 0) break;
        cur = (uint32_t)nxt;
        ++q;
        if (sm->nodes[cur].token_id >= 0) {
            best_id = sm->nodes[cur].token_id;
            best_len = (size_t)(q - p);
        }
    }
    *out_id = best_id;
    return best_len;
}

/* -------------------------------------------------------------------------
 * Thread-local direct-mapped cache for multi-token BPE chunks
 * ------------------------------------------------------------------------- */
#define CHUNK_CACHE_SIZE 4096
#define CHUNK_CACHE_MASK (CHUNK_CACHE_SIZE - 1)

typedef struct {
    uint64_t hash;
    uint8_t key_len;
    uint8_t n_toks;
    uint8_t key[22];
    int32_t toks[8];
} ChunkCacheEntry;

static inline bool cc_lookup(const ChunkCacheEntry *cc, const uint8_t *data, size_t len, uint64_t h, I32Vec *out) {
    if (len > 22) return false;
    const ChunkCacheEntry *e = &cc[h & CHUNK_CACHE_MASK];
    if (e->hash == h && e->key_len == len && e->n_toks > 0 && memcmp(e->key, data, len) == 0) {
        iv_append(out, e->toks, e->n_toks);
        return true;
    }
    return false;
}

static inline void cc_store(ChunkCacheEntry *cc, const uint8_t *data, size_t len, uint64_t h,
                            const int32_t *toks, size_t n_toks) {
    if (len > 22 || n_toks == 0 || n_toks > 8) return;
    ChunkCacheEntry *e = &cc[h & CHUNK_CACHE_MASK];
    e->hash = h;
    e->key_len = (uint8_t)len;
    e->n_toks = (uint8_t)n_toks;
    memcpy(e->key, data, len);
    memcpy(e->toks, toks, n_toks * sizeof(int32_t));
}

/* -------------------------------------------------------------------------
 * UTF-8 decoding + exact Tekken / Nemotron pre-tokenizer with ASCII fast path
 * ------------------------------------------------------------------------- */
static inline uint8_t decode_utf8_cat(const uint8_t *p, const uint8_t *end, uint32_t *cp, size_t *clen) {
    uint8_t b0 = *p;
    if (b0 < 0x80) {
        *cp = b0;
        *clen = 1;
        return UC_STAGE2[(size_t)UC_STAGE1[0] * 256u + b0];
    }
    if ((b0 & 0xE0) == 0xC0 && p + 1 < end) {
        *cp = ((uint32_t)(b0 & 0x1F) << 6) | (uint32_t)(p[1] & 0x3F);
        *clen = 2;
        return uc_cat(*cp);
    }
    if ((b0 & 0xF0) == 0xE0 && p + 2 < end) {
        *cp = ((uint32_t)(b0 & 0x0F) << 12) | ((uint32_t)(p[1] & 0x3F) << 6) | (uint32_t)(p[2] & 0x3F);
        *clen = 3;
        return uc_cat(*cp);
    }
    if ((b0 & 0xF8) == 0xF0 && p + 3 < end) {
        *cp = ((uint32_t)(b0 & 0x07) << 18) | ((uint32_t)(p[1] & 0x3F) << 12) |
              ((uint32_t)(p[2] & 0x3F) << 6) | (uint32_t)(p[3] & 0x3F);
        *clen = 4;
        return uc_cat(*cp);
    }
    *cp = b0;
    *clen = 1;
    return UC_OTHER;
}

static inline bool is_L(uint8_t c) { return c == UC_UPPER || c == UC_LOWER || c == UC_LMLO; }
static inline bool is_N(uint8_t c) { return c == UC_NUM; }
static inline bool is_S(uint8_t c) { return c == UC_SPACE || c == UC_CRLF; }
static inline bool is_CRLF(uint8_t c) { return c == UC_CRLF; }
static inline bool is_U(uint8_t c) { return c == UC_UPPER || c == UC_LMLO || c == UC_MARK; }
static inline bool is_D(uint8_t c) { return c == UC_LOWER || c == UC_LMLO || c == UC_MARK; }
static inline bool is_prefix(uint8_t c) { return !is_CRLF(c) && !is_L(c) && !is_N(c); }

static inline const uint8_t *match_U_star_D_plus(const uint8_t *q, const uint8_t *end) {
    const uint8_t *cur = q;
    const uint8_t *last_d_end = NULL;
    while (cur < end) {
        uint32_t cp; size_t clen;
        uint8_t c = decode_utf8_cat(cur, end, &cp, &clen);
        if (is_U(c)) {
            cur += clen;
            if (is_D(c)) last_d_end = cur;
        } else {
            break;
        }
    }
    while (cur < end) {
        uint32_t cp; size_t clen;
        uint8_t c = decode_utf8_cat(cur, end, &cp, &clen);
        if (is_D(c)) {
            cur += clen;
            last_d_end = cur;
        } else {
            break;
        }
    }
    return last_d_end;
}

static inline const uint8_t *match_U_plus_D_star(const uint8_t *q, const uint8_t *end) {
    if (q >= end) return NULL;
    uint32_t cp; size_t clen;
    uint8_t c = decode_utf8_cat(q, end, &cp, &clen);
    if (!is_U(c)) return NULL;
    const uint8_t *cur = q + clen;
    while (cur < end) {
        c = decode_utf8_cat(cur, end, &cp, &clen);
        if (is_U(c)) cur += clen;
        else break;
    }
    while (cur < end) {
        c = decode_utf8_cat(cur, end, &cp, &clen);
        if (is_D(c)) cur += clen;
        else break;
    }
    return cur;
}

static inline bool is_ascii_lower(uint8_t b) { return b >= 'a' && b <= 'z'; }
static inline bool is_ascii_upper(uint8_t b) { return b >= 'A' && b <= 'Z'; }

static inline const uint8_t *tekken_next_chunk(const uint8_t *p, const uint8_t *end) {
    /* Fast path for the most common English/code pattern: optional ' ' + ASCII letters,
     * only when the terminating byte is also ASCII (so no trailing UTF-8 combining mark/letter). */
    uint8_t b0 = *p;
    if (b0 == ' ' && p + 1 < end && is_ascii_lower(p[1])) {
        const uint8_t *q = p + 2;
        while (q < end && is_ascii_lower(*q)) ++q;
        if (q == end || *q < 0x80) return q;
    } else if (is_ascii_lower(b0)) {
        const uint8_t *q = p + 1;
        while (q < end && is_ascii_lower(*q)) ++q;
        if (q == end || *q < 0x80) return q;
    } else if (b0 == ' ' && p + 1 < end && is_ascii_upper(p[1])) {
        const uint8_t *q = p + 2;
        while (q < end && is_ascii_upper(*q)) ++q;
        while (q < end && is_ascii_lower(*q)) ++q;
        if (q == end || *q < 0x80) return q;
    } else if (b0 >= '0' && b0 <= '9') {
        return p + 1;
    }

    uint32_t cp0; size_t len0;
    uint8_t c0 = decode_utf8_cat(p, end, &cp0, &len0);
    bool pref = is_prefix(c0);

    /* Branch 1: [^\r\n\p{L}\p{N}]? U* D+ */
    if (pref && p + len0 < end) {
        const uint8_t *m = match_U_star_D_plus(p + len0, end);
        if (m) return m;
    }
    {
        const uint8_t *m = match_U_star_D_plus(p, end);
        if (m) return m;
    }

    /* Branch 2: [^\r\n\p{L}\p{N}]? U+ D* */
    if (pref && p + len0 < end) {
        const uint8_t *m = match_U_plus_D_star(p + len0, end);
        if (m) return m;
    }
    {
        const uint8_t *m = match_U_plus_D_star(p, end);
        if (m) return m;
    }

    /* Branch 3: \p{N} */
    if (is_N(c0)) return p + len0;

    /* Branch 4:  ?[^\s\p{L}\p{N}]+[\r\n/]* */
    const uint8_t *b4_start = NULL;
    if (cp0 == ' ' && p + 1 < end) {
        uint32_t cp1; size_t len1;
        uint8_t c1 = decode_utf8_cat(p + 1, end, &cp1, &len1);
        if (!is_S(c1) && !is_L(c1) && !is_N(c1)) {
            b4_start = p + 1 + len1;
        }
    } else if (!is_S(c0) && !is_L(c0) && !is_N(c0)) {
        b4_start = p + len0;
    }
    if (b4_start != NULL) {
        const uint8_t *q = b4_start;
        while (q < end) {
            uint32_t cp; size_t clen;
            uint8_t c = decode_utf8_cat(q, end, &cp, &clen);
            if (!is_S(c) && !is_L(c) && !is_N(c)) q += clen;
            else break;
        }
        while (q < end && (*q == '\r' || *q == '\n' || *q == '/')) ++q;
        return q;
    }

    /* Branches 5, 6, 7: whitespace */
    if (is_S(c0)) {
        const uint8_t *q = p;
        const uint8_t *last_crlf_end = NULL;
        const uint8_t *prev_ws_start = p;
        while (q < end) {
            uint32_t cp; size_t clen;
            uint8_t c = decode_utf8_cat(q, end, &cp, &clen);
            if (!is_S(c)) break;
            prev_ws_start = q;
            q += clen;
            if (is_CRLF(c)) last_crlf_end = q;
        }
        if (last_crlf_end != NULL) return last_crlf_end;
        if (q == end) return q;
        if (prev_ws_start > p) return prev_ws_start;
        return q;
    }

    return p + len0;
}

/* -------------------------------------------------------------------------
 * Core NativeBPE Engine
 * ------------------------------------------------------------------------- */
typedef struct {
    VocabTable vocab;
    MergeTable merges;
    SpecialMatcher specials;
    int32_t byte_to_id[256];
    bool ignore_merges;
} NativeBPEEngine;

static void engine_free(NativeBPEEngine *e) {
    if (!e) return;
    vt_free(&e->vocab);
    mt_free(&e->merges);
    sm_free(&e->specials);
    free(e);
}

static const char kTekkenRegex[] =
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
    "|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*"
    "|\\p{N}"
    "| ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*"
    "|\\s*[\\r\\n]+"
    "|\\s+(?!\\S)"
    "|\\s+";

static bool jc_parse_null(JsonCursor *c) {
    jc_skip_ws(c);
    if (c->p + 4 <= c->end && memcmp(c->p, "null", 4) == 0) { c->p += 4; return true; }
    return false;
}

static bool parse_pre_tokenizer(JsonCursor *cur, const char **err) {
    jc_skip_ws(cur);
    if (cur->p >= cur->end || *cur->p != '{') { *err = "unsupported pre_tokenizer"; return false; }
    ++cur->p;
    StrBuf k, pk, rk, v;
    sb_init(&k); sb_init(&pk); sb_init(&rk); sb_init(&v);
    bool is_seq = false;
    bool ok_pieces = false;
    bool ok = true;
    while (cur->p < cur->end && ok) {
        jc_skip_ws(cur);
        if (cur->p < cur->end && *cur->p == '}') { ++cur->p; break; }
        if (!jc_parse_string(cur, &k)) { ok = false; break; }
        jc_skip_ws(cur);
        if (cur->p >= cur->end || *cur->p != ':') { ok = false; break; }
        ++cur->p;
        if (sb_eq(&k, "type")) {
            if (!jc_parse_string(cur, &v)) { ok = false; break; }
            is_seq = sb_eq(&v, "Sequence");
        } else if (sb_eq(&k, "pretokenizers")) {
            jc_skip_ws(cur);
            if (cur->p >= cur->end || *cur->p != '[') { ok = false; break; }
            ++cur->p;
            int idx = 0;
            bool split_ok = false, bl_ok = false;
            while (cur->p < cur->end && ok) {
                jc_skip_ws(cur);
                if (cur->p < cur->end && *cur->p == ']') { ++cur->p; break; }
                if (*cur->p != '{') { ok = false; break; }
                ++cur->p;
                bool p_is_split = false, p_isolated = false, p_invert = false, p_regex_ok = false;
                bool p_is_bl = false, p_add_prefix = false, p_use_regex = false;
                while (cur->p < cur->end && ok) {
                    jc_skip_ws(cur);
                    if (cur->p < cur->end && *cur->p == '}') { ++cur->p; break; }
                    if (!jc_parse_string(cur, &pk)) { ok = false; break; }
                    jc_skip_ws(cur);
                    if (cur->p >= cur->end || *cur->p != ':') { ok = false; break; }
                    ++cur->p;
                    if (sb_eq(&pk, "type")) {
                        if (!jc_parse_string(cur, &v)) { ok = false; break; }
                        p_is_split = sb_eq(&v, "Split");
                        p_is_bl = sb_eq(&v, "ByteLevel");
                    } else if (sb_eq(&pk, "behavior")) {
                        if (!jc_parse_string(cur, &v)) { ok = false; break; }
                        p_isolated = sb_eq(&v, "Isolated");
                    } else if (sb_eq(&pk, "invert")) {
                        if (!jc_parse_bool(cur, &p_invert)) { ok = false; break; }
                    } else if (sb_eq(&pk, "add_prefix_space")) {
                        if (!jc_parse_bool(cur, &p_add_prefix)) { ok = false; break; }
                    } else if (sb_eq(&pk, "use_regex")) {
                        if (!jc_parse_bool(cur, &p_use_regex)) { ok = false; break; }
                    } else if (sb_eq(&pk, "pattern")) {
                        jc_skip_ws(cur);
                        if (cur->p < cur->end && *cur->p == '{') {
                            ++cur->p;
                            while (cur->p < cur->end && ok) {
                                jc_skip_ws(cur);
                                if (cur->p < cur->end && *cur->p == '}') { ++cur->p; break; }
                                if (!jc_parse_string(cur, &rk)) { ok = false; break; }
                                jc_skip_ws(cur);
                                if (cur->p >= cur->end || *cur->p != ':') { ok = false; break; }
                                ++cur->p;
                                if (sb_eq(&rk, "Regex")) {
                                    if (!jc_parse_string(cur, &v)) { ok = false; break; }
                                    p_regex_ok = sb_eq(&v, kTekkenRegex);
                                } else {
                                    if (!jc_skip_value(cur)) { ok = false; break; }
                                }
                                jc_skip_ws(cur);
                                if (cur->p < cur->end && *cur->p == ',') ++cur->p;
                            }
                        } else {
                            if (!jc_skip_value(cur)) { ok = false; break; }
                        }
                    } else {
                        if (!jc_skip_value(cur)) { ok = false; break; }
                    }
                    jc_skip_ws(cur);
                    if (cur->p < cur->end && *cur->p == ',') ++cur->p;
                }
                if (idx == 0) split_ok = p_is_split && p_isolated && !p_invert && p_regex_ok;
                else if (idx == 1) bl_ok = p_is_bl && !p_add_prefix && !p_use_regex;
                ++idx;
                jc_skip_ws(cur);
                if (cur->p < cur->end && *cur->p == ',') ++cur->p;
            }
            ok_pieces = (idx == 2) && split_ok && bl_ok;
        } else {
            if (!jc_skip_value(cur)) { ok = false; break; }
        }
        jc_skip_ws(cur);
        if (cur->p < cur->end && *cur->p == ',') ++cur->p;
    }
    sb_free(&k); sb_free(&pk); sb_free(&rk); sb_free(&v);
    if (!ok || !is_seq || !ok_pieces) {
        *err = "unsupported pre_tokenizer";
        return false;
    }
    return true;
}

static bool engine_load_json(NativeBPEEngine *e, const char *data, size_t size, const char **err) {
    init_byte_decoder();
    for (int i = 0; i < 256; ++i) e->byte_to_id[i] = -1;
    e->ignore_merges = false;
    sm_init(&e->specials);

    JsonCursor cur = {data, data + size};
    jc_skip_ws(&cur);
    if (cur.p >= cur.end || *cur.p != '{') { *err = "expected JSON object"; return false; }
    ++cur.p;

    StrBuf key, fkey, mkey, s1, s2, raw1, raw2, raw12, content;
    sb_init(&key); sb_init(&fkey); sb_init(&mkey);
    sb_init(&s1); sb_init(&s2); sb_init(&raw1); sb_init(&raw2); sb_init(&raw12); sb_init(&content);
    bool ok = true;
    bool normalizer_ok = true;
    bool pre_tok_ok = false;
    bool model_ok = false;

    while (cur.p < cur.end && ok) {
        jc_skip_ws(&cur);
        if (cur.p < cur.end && *cur.p == '}') { ++cur.p; break; }
        if (!jc_parse_string(&cur, &key)) { *err = "top-level key"; ok = false; break; }
        jc_skip_ws(&cur);
        if (cur.p >= cur.end || *cur.p != ':') { *err = "top-level ':'"; ok = false; break; }
        ++cur.p;

        if (sb_eq(&key, "normalizer")) {
            if (!jc_parse_null(&cur)) {
                normalizer_ok = false;
                if (!jc_skip_value(&cur)) { *err = "normalizer skip"; ok = false; break; }
            }
        } else if (sb_eq(&key, "pre_tokenizer")) {
            pre_tok_ok = parse_pre_tokenizer(&cur, err);
            if (!pre_tok_ok) { ok = false; break; }
        } else if (sb_eq(&key, "added_tokens")) {
            jc_skip_ws(&cur);
            if (cur.p >= cur.end || *cur.p != '[') { *err = "added_tokens '['"; ok = false; break; }
            ++cur.p;
            int32_t decl_order = 0;
            while (cur.p < cur.end && ok) {
                jc_skip_ws(&cur);
                if (cur.p < cur.end && *cur.p == ']') { ++cur.p; break; }
                if (*cur.p != '{') { *err = "added_tokens '{'"; ok = false; break; }
                ++cur.p;
                content.len = 0;
                int64_t tid = -1;
                bool bad_flag = false;
                while (cur.p < cur.end && ok) {
                    jc_skip_ws(&cur);
                    if (cur.p < cur.end && *cur.p == '}') { ++cur.p; break; }
                    if (!jc_parse_string(&cur, &fkey)) { *err = "added_token key"; ok = false; break; }
                    jc_skip_ws(&cur);
                    if (cur.p >= cur.end || *cur.p != ':') { *err = "added_token ':'"; ok = false; break; }
                    ++cur.p;
                    if (sb_eq(&fkey, "content")) {
                        if (!jc_parse_string(&cur, &content)) { *err = "added_token content"; ok = false; break; }
                    } else if (sb_eq(&fkey, "id")) {
                        if (!jc_parse_int(&cur, &tid)) { *err = "added_token id"; ok = false; break; }
                    } else if (sb_eq(&fkey, "lstrip") || sb_eq(&fkey, "rstrip") ||
                               sb_eq(&fkey, "single_word") || sb_eq(&fkey, "normalized")) {
                        bool bv = false;
                        if (!jc_parse_bool(&cur, &bv)) { *err = "added_token flag"; ok = false; break; }
                        if (bv) bad_flag = true;
                    } else {
                        if (!jc_skip_value(&cur)) { *err = "added_token skip"; ok = false; break; }
                    }
                    jc_skip_ws(&cur);
                    if (cur.p < cur.end && *cur.p == ',') ++cur.p;
                }
                if (bad_flag) { *err = "unsupported added_token flag"; ok = false; break; }
                if (ok && tid >= 0 && content.len > 0) {
                    sm_add(&e->specials, content.data, content.len, (int32_t)tid, decl_order++);
                }
                jc_skip_ws(&cur);
                if (cur.p < cur.end && *cur.p == ',') ++cur.p;
            }
        } else if (sb_eq(&key, "model")) {
            jc_skip_ws(&cur);
            if (cur.p >= cur.end || *cur.p != '{') { *err = "model '{'"; ok = false; break; }
            ++cur.p;
            if (!vt_init(&e->vocab, 131072) || !mt_init(&e->merges, 262144)) {
                *err = "out of memory"; ok = false; break;
            }
            bool is_bpe = false;
            while (cur.p < cur.end && ok) {
                jc_skip_ws(&cur);
                if (cur.p < cur.end && *cur.p == '}') { ++cur.p; break; }
                if (!jc_parse_string(&cur, &mkey)) { *err = "model key"; ok = false; break; }
                jc_skip_ws(&cur);
                if (cur.p >= cur.end || *cur.p != ':') { *err = "model ':'"; ok = false; break; }
                ++cur.p;
                if (sb_eq(&mkey, "type")) {
                    if (!jc_parse_string(&cur, &s1)) { *err = "model type"; ok = false; break; }
                    is_bpe = sb_eq(&s1, "BPE");
                    if (!is_bpe) { *err = "unsupported model type"; ok = false; break; }
                } else if (sb_eq(&mkey, "dropout") || sb_eq(&mkey, "unk_token")) {
                    if (!jc_parse_null(&cur)) { *err = "unsupported model option"; ok = false; break; }
                } else if (sb_eq(&mkey, "continuing_subword_prefix") || sb_eq(&mkey, "end_of_word_suffix")) {
                    if (!jc_parse_null(&cur)) {
                        if (!jc_parse_string(&cur, &s1) || s1.len != 0) { *err = "unsupported affix"; ok = false; break; }
                    }
                } else if (sb_eq(&mkey, "fuse_unk") || sb_eq(&mkey, "byte_fallback")) {
                    bool bv = false;
                    if (!jc_parse_bool(&cur, &bv) || bv) { *err = "unsupported model flag"; ok = false; break; }
                } else if (sb_eq(&mkey, "ignore_merges")) {
                    if (!jc_parse_bool(&cur, &e->ignore_merges)) { *err = "ignore_merges"; ok = false; break; }
                } else if (sb_eq(&mkey, "vocab")) {
                    jc_skip_ws(&cur);
                    if (cur.p >= cur.end || *cur.p != '{') { *err = "vocab '{'"; ok = false; break; }
                    ++cur.p;
                    while (cur.p < cur.end && ok) {
                        jc_skip_ws(&cur);
                        if (cur.p < cur.end && *cur.p == '}') { ++cur.p; break; }
                        if (!jc_parse_string(&cur, &s1)) { *err = "vocab key"; ok = false; break; }
                        jc_skip_ws(&cur);
                        if (cur.p >= cur.end || *cur.p != ':') { *err = "vocab ':'"; ok = false; break; }
                        ++cur.p;
                        int64_t tid = 0;
                        if (!jc_parse_int(&cur, &tid)) { *err = "vocab id"; ok = false; break; }
                        if (decode_bytelevel_utf8(s1.data, s1.len, &raw1)) {
                            vt_insert(&e->vocab, (const uint8_t *)raw1.data, raw1.len, (int32_t)tid);
                            if (raw1.len == 1) e->byte_to_id[(uint8_t)raw1.data[0]] = (int32_t)tid;
                        }
                        jc_skip_ws(&cur);
                        if (cur.p < cur.end && *cur.p == ',') ++cur.p;
                    }
                } else if (sb_eq(&mkey, "merges")) {
                    jc_skip_ws(&cur);
                    if (cur.p >= cur.end || *cur.p != '[') { *err = "merges '['"; ok = false; break; }
                    ++cur.p;
                    uint32_t rank = 0;
                    while (cur.p < cur.end && ok) {
                        jc_skip_ws(&cur);
                        if (cur.p < cur.end && *cur.p == ']') { ++cur.p; break; }
                        bool have_pair = true;
                        if (*cur.p == '[') {
                            ++cur.p;
                            if (!jc_parse_string(&cur, &s1)) { *err = "merge[0]"; ok = false; break; }
                            jc_skip_ws(&cur);
                            if (cur.p >= cur.end || *cur.p != ',') { *err = "merge ','"; ok = false; break; }
                            ++cur.p;
                            if (!jc_parse_string(&cur, &s2)) { *err = "merge[1]"; ok = false; break; }
                            jc_skip_ws(&cur);
                            if (cur.p >= cur.end || *cur.p != ']') { *err = "merge ']'"; ok = false; break; }
                            ++cur.p;
                        } else if (*cur.p == '"') {
                            if (!jc_parse_string(&cur, &s1)) { *err = "merge str"; ok = false; break; }
                            const char *sp = (const char *)memchr(s1.data, ' ', s1.len);
                            if (!sp) {
                                have_pair = false;
                            } else {
                                size_t pos = (size_t)(sp - s1.data);
                                s2.len = 0;
                                sb_append(&s2, sp + 1, s1.len - pos - 1);
                                s1.len = pos;
                            }
                        } else {
                            *err = "unexpected merge entry"; ok = false; break;
                        }
                        if (have_pair && decode_bytelevel_utf8(s1.data, s1.len, &raw1) &&
                            decode_bytelevel_utf8(s2.data, s2.len, &raw2)) {
                            int32_t id_a = vt_find(&e->vocab, (const uint8_t *)raw1.data, raw1.len);
                            int32_t id_b = vt_find(&e->vocab, (const uint8_t *)raw2.data, raw2.len);
                            if (id_a >= 0 && id_b >= 0) {
                                raw12.len = 0;
                                sb_append(&raw12, raw1.data, raw1.len);
                                sb_append(&raw12, raw2.data, raw2.len);
                                int32_t new_id = vt_find(&e->vocab, (const uint8_t *)raw12.data, raw12.len);
                                if (new_id >= 0) {
                                    mt_insert(&e->merges, (uint32_t)id_a, (uint32_t)id_b, rank, (uint32_t)new_id);
                                }
                            }
                        }
                        ++rank;
                        jc_skip_ws(&cur);
                        if (cur.p < cur.end && *cur.p == ',') ++cur.p;
                    }
                } else {
                    if (!jc_skip_value(&cur)) { *err = "model skip"; ok = false; break; }
                }
                jc_skip_ws(&cur);
                if (cur.p < cur.end && *cur.p == ',') ++cur.p;
            }
            model_ok = is_bpe;
        } else {
            if (!jc_skip_value(&cur)) { *err = "top-level skip"; ok = false; break; }
        }
        jc_skip_ws(&cur);
        if (cur.p < cur.end && *cur.p == ',') ++cur.p;
    }

    sb_free(&key); sb_free(&fkey); sb_free(&mkey);
    sb_free(&s1); sb_free(&s2); sb_free(&raw1); sb_free(&raw2); sb_free(&raw12); sb_free(&content);

    if (!ok || !normalizer_ok || !pre_tok_ok || !model_ok) {
        if (ok) *err = "unsupported tokenizer";
        return false;
    }
    for (int b = 0; b < 256; ++b) {
        if (e->byte_to_id[b] < 0) { *err = "missing single-byte token in vocab"; return false; }
    }
    return true;
}

static inline void encode_chunk_bpe(const NativeBPEEngine *e, const uint8_t *data, size_t len,
                                    ChunkCacheEntry *cache, I32Vec *out) {
    if (len == 0) return;
    if (len == 1) {
        iv_push(out, e->byte_to_id[data[0]]);
        return;
    }
    uint64_t h = hash_bytes(data, len);
    if (e->ignore_merges) {
        int32_t direct_id = vt_find_with_hash(&e->vocab, data, len, h);
        if (direct_id >= 0) {
            iv_push(out, direct_id);
            return;
        }
    }
    if (cc_lookup(cache, data, len, h, out)) return;

    int32_t stack_buf[64];
    int32_t *heap_buf = NULL;
    int32_t *ids = stack_buf;
    if (len > 64) {
        heap_buf = (int32_t *)malloc(len * sizeof(int32_t));
        ids = heap_buf;
    }
    for (size_t i = 0; i < len; ++i) ids[i] = e->byte_to_id[data[i]];

    size_t n = len;
    while (n >= 2) {
        uint32_t best_rank = UINT32_MAX;
        uint32_t best_new_id = 0;
        size_t best_pos = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            uint32_t r, nid;
            if (mt_find(&e->merges, (uint32_t)ids[i], (uint32_t)ids[i + 1], &r, &nid)) {
                if (r < best_rank) {
                    best_rank = r;
                    best_new_id = nid;
                    best_pos = i;
                }
            }
        }
        if (best_rank == UINT32_MAX) break;
        int32_t target_a = ids[best_pos];
        int32_t target_b = ids[best_pos + 1];
        size_t w = best_pos;
        size_t i = best_pos;
        while (i < n) {
            if (i + 1 < n && ids[i] == target_a && ids[i + 1] == target_b) {
                ids[w++] = (int32_t)best_new_id;
                i += 2;
            } else {
                ids[w++] = ids[i++];
            }
        }
        n = w;
    }

    iv_append(out, ids, n);
    cc_store(cache, data, len, h, ids, n);
    free(heap_buf);
}

static inline void encode_span(const NativeBPEEngine *e, const uint8_t *p, const uint8_t *end,
                               ChunkCacheEntry *cache, I32Vec *out) {
    while (p < end) {
        const uint8_t *nxt = tekken_next_chunk(p, end);
        encode_chunk_bpe(e, p, (size_t)(nxt - p), cache, out);
        p = nxt;
    }
}

static inline bool swar_has_zero(uint64_t x) {
    return ((x - 0x0101010101010101ULL) & ~x & 0x8080808080808080ULL) != 0;
}

static void encode_doc(const NativeBPEEngine *e, const uint8_t *data, size_t len,
                       int32_t eos_id, int32_t cap, ChunkCacheEntry *cache, I32Vec *out) {
    size_t start_size = out->len;
    const uint8_t *p = data;
    const uint8_t *end = data + len;

    if (!e->specials.has_any) {
        encode_span(e, p, end, cache, out);
    } else if (e->specials.n_unique_first <= 2) {
        uint64_t m0 = (uint64_t)e->specials.unique_first[0] * 0x0101010101010101ULL;
        uint64_t m1 = (uint64_t)(e->specials.n_unique_first == 2 ? e->specials.unique_first[1] : e->specials.unique_first[0]) * 0x0101010101010101ULL;
        const uint8_t *span_start = p;
        while (p < end) {
            while (p + 8 <= end) {
                uint64_t w;
                memcpy(&w, p, 8);
                if (swar_has_zero(w ^ m0) || swar_has_zero(w ^ m1)) break;
                p += 8;
            }
            if (p >= end) break;
            if (e->specials.first_byte[*p]) {
                int32_t sid = -1;
                size_t slen = sm_match_at(&e->specials, p, end, &sid);
                if (slen > 0) {
                    if (p > span_start) encode_span(e, span_start, p, cache, out);
                    iv_push(out, sid);
                    p += slen;
                    span_start = p;
                    continue;
                }
            }
            ++p;
        }
        if (end > span_start) encode_span(e, span_start, end, cache, out);
    } else {
        const uint8_t *span_start = p;
        while (p < end) {
            if (e->specials.first_byte[*p]) {
                int32_t sid = -1;
                size_t slen = sm_match_at(&e->specials, p, end, &sid);
                if (slen > 0) {
                    if (p > span_start) encode_span(e, span_start, p, cache, out);
                    iv_push(out, sid);
                    p += slen;
                    span_start = p;
                    continue;
                }
            }
            ++p;
        }
        if (end > span_start) encode_span(e, span_start, end, cache, out);
    }

    if (cap >= 0 && (int64_t)(out->len - start_size) > (int64_t)cap) {
        out->len = start_size + (size_t)cap;
    }
    if (eos_id >= 0) {
        iv_push(out, eos_id);
    }
}

/* -------------------------------------------------------------------------
 * Multi-threaded Arrow encoding
 * ------------------------------------------------------------------------- */
typedef struct {
    I32Vec tokens;
    I32Vec row_lens;
} BlockResult;

typedef struct {
    const NativeBPEEngine *eng;
    const uint8_t *raw_data;
    const int32_t *off32;
    const int64_t *off64;
    const uint8_t *valid_bits;
    bool offset_is_64;
    int64_t arr_offset;
    int64_t arr_len;
    int32_t eos_id;
    int32_t cap;
    int64_t n_blocks;
    BlockResult *blocks;
    atomic_int_fast64_t next_block;
} EncodeCtx;

#define BLOCK_ROWS 128

static void *encode_worker(void *arg) {
    EncodeCtx *ctx = (EncodeCtx *)arg;
    ChunkCacheEntry *cache = (ChunkCacheEntry *)calloc(CHUNK_CACHE_SIZE, sizeof(ChunkCacheEntry));
    for (;;) {
        int64_t b = atomic_fetch_add_explicit(&ctx->next_block, 1, memory_order_relaxed);
        if (b >= ctx->n_blocks) break;
        int64_t r0 = b * BLOCK_ROWS;
        int64_t r1 = r0 + BLOCK_ROWS;
        if (r1 > ctx->arr_len) r1 = ctx->arr_len;
        BlockResult *br = &ctx->blocks[b];
        iv_reserve(&br->row_lens, (size_t)(r1 - r0));
        iv_reserve(&br->tokens, (size_t)(r1 - r0) * 256);
        for (int64_t r = r0; r < r1; ++r) {
            int64_t idx = ctx->arr_offset + r;
            if (ctx->valid_bits != NULL && (((ctx->valid_bits[idx >> 3] >> (idx & 7)) & 1) == 0)) continue;
            int64_t s = ctx->offset_is_64 ? ctx->off64[idx] : (int64_t)ctx->off32[idx];
            int64_t e = ctx->offset_is_64 ? ctx->off64[idx + 1] : (int64_t)ctx->off32[idx + 1];
            if (e <= s) continue;
            size_t before = br->tokens.len;
            encode_doc(ctx->eng, ctx->raw_data + s, (size_t)(e - s), ctx->eos_id, ctx->cap, cache, &br->tokens);
            iv_push(&br->row_lens, (int32_t)(br->tokens.len - before));
        }
    }
    free(cache);
    return NULL;
}

typedef struct {
    int64_t n_blocks;
    const BlockResult *blocks;
    const int64_t *block_row_off;
    const int64_t *block_tok_off;
    char *dst_off_ptr;
    int32_t *dst_ids_ptr;
    uint8_t *dst_mask_ptr;
    bool out_off64;
    atomic_int_fast64_t next_block;
} CopyCtx;

static void *copy_worker(void *arg) {
    CopyCtx *ctx = (CopyCtx *)arg;
    for (;;) {
        int64_t b = atomic_fetch_add_explicit(&ctx->next_block, 1, memory_order_relaxed);
        if (b >= ctx->n_blocks) break;
        const BlockResult *br = &ctx->blocks[b];
        int64_t r_off = ctx->block_row_off[b];
        int64_t t_off = ctx->block_tok_off[b];
        if (br->tokens.len > 0) {
            memcpy(ctx->dst_ids_ptr + t_off, br->tokens.data, br->tokens.len * sizeof(int32_t));
            memset(ctx->dst_mask_ptr + t_off, 1, br->tokens.len);
        }
        int64_t cur = t_off;
        if (ctx->out_off64) {
            int64_t *o = (int64_t *)ctx->dst_off_ptr + r_off;
            for (size_t i = 0; i < br->row_lens.len; ++i) {
                o[i] = cur;
                cur += br->row_lens.data[i];
            }
        } else {
            int32_t *o = (int32_t *)ctx->dst_off_ptr + r_off;
            for (size_t i = 0; i < br->row_lens.len; ++i) {
                o[i] = (int32_t)cur;
                cur += br->row_lens.data[i];
            }
        }
    }
    return NULL;
}

/* -------------------------------------------------------------------------
 * Python C-API wrapper
 * ------------------------------------------------------------------------- */
typedef struct {
    PyObject_HEAD
    NativeBPEEngine *engine;
} PyNativeBPE;

static void PyNativeBPE_dealloc(PyNativeBPE *self) {
    engine_free(self->engine);
    self->engine = NULL;
    Py_TYPE(self)->tp_free((PyObject *)self);
}

static int PyNativeBPE_init(PyNativeBPE *self, PyObject *args, PyObject *kwds) {
    Py_buffer buf;
    int is_path = 0;
    static char *kwlist[] = {"source", "is_path", NULL};
    if (!PyArg_ParseTupleAndKeywords(args, kwds, "y*|p", kwlist, &buf, &is_path)) return -1;

    char *file_buf = NULL;
    const char *json_ptr = (const char *)buf.buf;
    size_t json_len = (size_t)buf.len;

    if (is_path) {
        char *path = (char *)malloc(json_len + 1);
        if (!path) { PyBuffer_Release(&buf); PyErr_NoMemory(); return -1; }
        memcpy(path, json_ptr, json_len);
        path[json_len] = '\0';
        FILE *fp = fopen(path, "rb");
        free(path);
        if (!fp) {
            PyBuffer_Release(&buf);
            PyErr_SetString(PyExc_OSError, "failed to open tokenizer.json");
            return -1;
        }
        fseek(fp, 0, SEEK_END);
        long fsz = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        file_buf = (char *)malloc((size_t)fsz);
        if (!file_buf || fread(file_buf, 1, (size_t)fsz, fp) != (size_t)fsz) {
            fclose(fp);
            free(file_buf);
            PyBuffer_Release(&buf);
            PyErr_SetString(PyExc_OSError, "failed to read tokenizer.json");
            return -1;
        }
        fclose(fp);
        json_ptr = file_buf;
        json_len = (size_t)fsz;
    }

    NativeBPEEngine *eng = (NativeBPEEngine *)calloc(1, sizeof(NativeBPEEngine));
    const char *err = "unknown error";
    bool ok = false;
    Py_BEGIN_ALLOW_THREADS
    ok = eng != NULL && engine_load_json(eng, json_ptr, json_len, &err);
    Py_END_ALLOW_THREADS

    free(file_buf);
    PyBuffer_Release(&buf);

    if (!ok) {
        engine_free(eng);
        PyErr_SetString(PyExc_ValueError, err);
        return -1;
    }
    engine_free(self->engine);
    self->engine = eng;
    return 0;
}

static PyObject *PyNativeBPE_encode_arrow(PyNativeBPE *self, PyObject *args) {
    Py_buffer data_buf, offsets_buf;
    PyObject *validity_obj = Py_None;
    int offset_is_64 = 0;
    Py_ssize_t arr_offset = 0;
    Py_ssize_t arr_len = 0;
    int eos_id = -1;
    int cap = -1;
    int num_threads = 1;

    if (!PyArg_ParseTuple(
            args, "y*y*pOnniii",
            &data_buf, &offsets_buf, &offset_is_64, &validity_obj,
            &arr_offset, &arr_len, &eos_id, &cap, &num_threads)) {
        return NULL;
    }

    Py_buffer validity_buf;
    bool has_validity = false;
    if (validity_obj != Py_None) {
        if (PyObject_GetBuffer(validity_obj, &validity_buf, PyBUF_SIMPLE) != 0) {
            PyBuffer_Release(&data_buf);
            PyBuffer_Release(&offsets_buf);
            return NULL;
        }
        has_validity = true;
    }

    if (num_threads < 1) num_threads = 1;
    int64_t n_blocks = (arr_len + BLOCK_ROWS - 1) / BLOCK_ROWS;
    BlockResult *blocks = (BlockResult *)calloc((size_t)(n_blocks > 0 ? n_blocks : 1), sizeof(BlockResult));
    int64_t *block_row_off = (int64_t *)malloc((size_t)(n_blocks + 1) * sizeof(int64_t));
    int64_t *block_tok_off = (int64_t *)malloc((size_t)(n_blocks + 1) * sizeof(int64_t));

    EncodeCtx ectx;
    ectx.eng = self->engine;
    ectx.raw_data = (const uint8_t *)data_buf.buf;
    ectx.off32 = (const int32_t *)offsets_buf.buf;
    ectx.off64 = (const int64_t *)offsets_buf.buf;
    ectx.valid_bits = has_validity ? (const uint8_t *)validity_buf.buf : NULL;
    ectx.offset_is_64 = offset_is_64 != 0;
    ectx.arr_offset = arr_offset;
    ectx.arr_len = arr_len;
    ectx.eos_id = eos_id;
    ectx.cap = cap;
    ectx.n_blocks = n_blocks;
    ectx.blocks = blocks;
    atomic_init(&ectx.next_block, 0);

    int64_t kept_rows = 0;
    int64_t total_tokens = 0;
    int n_spawn = num_threads - 1;
    if (n_blocks - 1 < n_spawn) n_spawn = (int)(n_blocks > 0 ? n_blocks - 1 : 0);

    Py_BEGIN_ALLOW_THREADS
    pthread_t *threads = n_spawn > 0 ? (pthread_t *)malloc((size_t)n_spawn * sizeof(pthread_t)) : NULL;
    for (int t = 0; t < n_spawn; ++t) pthread_create(&threads[t], NULL, encode_worker, &ectx);
    encode_worker(&ectx);
    for (int t = 0; t < n_spawn; ++t) pthread_join(threads[t], NULL);
    free(threads);

    for (int64_t b = 0; b < n_blocks; ++b) {
        block_row_off[b] = kept_rows;
        block_tok_off[b] = total_tokens;
        kept_rows += (int64_t)blocks[b].row_lens.len;
        total_tokens += (int64_t)blocks[b].tokens.len;
    }
    block_row_off[n_blocks] = kept_rows;
    block_tok_off[n_blocks] = total_tokens;
    Py_END_ALLOW_THREADS

    PyBuffer_Release(&data_buf);
    PyBuffer_Release(&offsets_buf);
    if (has_validity) PyBuffer_Release(&validity_buf);

    bool out_off64 = total_tokens > (int64_t)INT32_MAX;
    size_t off_elem_sz = out_off64 ? sizeof(int64_t) : sizeof(int32_t);
    PyObject *py_offsets = PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)((kept_rows + 1) * off_elem_sz));
    PyObject *py_ids = py_offsets ? PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)(total_tokens * sizeof(int32_t))) : NULL;
    PyObject *py_mask = py_ids ? PyByteArray_FromStringAndSize(NULL, (Py_ssize_t)total_tokens) : NULL;
    if (!py_offsets || !py_ids || !py_mask) {
        Py_XDECREF(py_offsets);
        Py_XDECREF(py_ids);
        Py_XDECREF(py_mask);
        for (int64_t b = 0; b < n_blocks; ++b) { iv_free(&blocks[b].tokens); iv_free(&blocks[b].row_lens); }
        free(blocks); free(block_row_off); free(block_tok_off);
        return NULL;
    }

    CopyCtx cctx;
    cctx.n_blocks = n_blocks;
    cctx.blocks = blocks;
    cctx.block_row_off = block_row_off;
    cctx.block_tok_off = block_tok_off;
    cctx.dst_off_ptr = PyByteArray_AS_STRING(py_offsets);
    cctx.dst_ids_ptr = (int32_t *)PyByteArray_AS_STRING(py_ids);
    cctx.dst_mask_ptr = (uint8_t *)PyByteArray_AS_STRING(py_mask);
    cctx.out_off64 = out_off64;
    atomic_init(&cctx.next_block, 0);

    Py_BEGIN_ALLOW_THREADS
    if (out_off64) ((int64_t *)cctx.dst_off_ptr)[kept_rows] = total_tokens;
    else ((int32_t *)cctx.dst_off_ptr)[kept_rows] = (int32_t)total_tokens;

    pthread_t *threads = n_spawn > 0 ? (pthread_t *)malloc((size_t)n_spawn * sizeof(pthread_t)) : NULL;
    for (int t = 0; t < n_spawn; ++t) pthread_create(&threads[t], NULL, copy_worker, &cctx);
    copy_worker(&cctx);
    for (int t = 0; t < n_spawn; ++t) pthread_join(threads[t], NULL);
    free(threads);

    for (int64_t b = 0; b < n_blocks; ++b) { iv_free(&blocks[b].tokens); iv_free(&blocks[b].row_lens); }
    free(blocks); free(block_row_off); free(block_tok_off);
    Py_END_ALLOW_THREADS

    return Py_BuildValue("(NNNiLL)", py_offsets, py_ids, py_mask, out_off64 ? 1 : 0,
                         (long long)kept_rows, (long long)total_tokens);
}

static PyMethodDef PyNativeBPE_methods[] = {
    {"encode_arrow", (PyCFunction)PyNativeBPE_encode_arrow, METH_VARARGS,
     "Encode a PyArrow StringArray/LargeStringArray directly into (offsets, ids, mask, is_off64, kept_rows, total_tokens)."},
    {NULL, NULL, 0, NULL}
};

static PyTypeObject PyNativeBPEType = {
    PyVarObject_HEAD_INIT(NULL, 0)
    .tp_name = "_native_bpe.NativeBPE",
    .tp_basicsize = sizeof(PyNativeBPE),
    .tp_dealloc = (destructor)PyNativeBPE_dealloc,
    .tp_flags = Py_TPFLAGS_DEFAULT,
    .tp_doc = "Multi-threaded Arrow-direct byte-level BPE encoder.",
    .tp_methods = PyNativeBPE_methods,
    .tp_init = (initproc)PyNativeBPE_init,
    .tp_new = PyType_GenericNew,
};

static PyModuleDef native_bpe_module = {
    PyModuleDef_HEAD_INIT,
    "_native_bpe",
    "Native C multi-threaded Arrow-direct byte-level BPE encoder.",
    -1,
    NULL
};

PyMODINIT_FUNC PyInit__native_bpe(void) {
    if (PyType_Ready(&PyNativeBPEType) < 0) return NULL;
    PyObject *m = PyModule_Create(&native_bpe_module);
    if (!m) return NULL;
    Py_INCREF(&PyNativeBPEType);
    if (PyModule_AddObject(m, "NativeBPE", (PyObject *)&PyNativeBPEType) < 0) {
        Py_DECREF(&PyNativeBPEType);
        Py_DECREF(m);
        return NULL;
    }
    return m;
}
