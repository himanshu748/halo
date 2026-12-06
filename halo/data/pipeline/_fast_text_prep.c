// Fast multi-threaded ByteLevel BPE tokenizer + BFD packer for Halo raw-text preparation.
// Pure C11, zero external dependencies, fast in-clock gcc compilation.

#define _POSIX_C_SOURCE 200809L
#include "_ucd_tables.h"

#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define F_UEXT ((uint8_t)(1u << 0))
#define F_LEXT ((uint8_t)(1u << 1))
#define F_L    ((uint8_t)(1u << 2))
#define F_N    ((uint8_t)(1u << 3))
#define F_S    ((uint8_t)(1u << 4))

#define NOT_FOUND UINT32_MAX
#define PIECE_CACHE_SIZE 4096u
#define PIECE_CACHE_MASK (PIECE_CACHE_SIZE - 1u)

typedef void (*ParallelFn)(void* ctx);

typedef struct {
    ParallelFn fn;
    void* ctx;
} ParallelArg;

static void* parallel_trampoline(void* raw) {
    ParallelArg* arg = (ParallelArg*)raw;
    arg->fn(arg->ctx);
    return NULL;
}

static void run_parallel(int nthreads, ParallelFn fn, void* ctx) {
    if (nthreads <= 1) {
        fn(ctx);
        return;
    }
    ParallelArg arg = {fn, ctx};
    pthread_t stack_tids[64];
    pthread_t* tids = (nthreads - 1 <= 64)
        ? stack_tids
        : (pthread_t*)malloc((size_t)(nthreads - 1) * sizeof(pthread_t));
    for (int t = 0; t < nthreads - 1; ++t) {
        pthread_create(&tids[t], NULL, parallel_trampoline, &arg);
    }
    fn(ctx);
    for (int t = 0; t < nthreads - 1; ++t) {
        pthread_join(tids[t], NULL);
    }
    if (tids != stack_tids) {
        free(tids);
    }
}

static inline uint8_t ucd_flags(uint32_t cp) {
    if (cp < 0x110000u) {
        return UCD_STAGE2[((uint32_t)UCD_STAGE1[cp >> 8] << 8) | (cp & 0xFFu)];
    }
    return 0;
}

static inline uint32_t decode_utf8(const uint8_t* data, size_t len, size_t* pos) {
    size_t p = *pos;
    uint8_t b0 = data[p];
    if (b0 < 0x80u) {
        *pos = p + 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && p + 1 < len) {
        uint32_t cp = ((uint32_t)(b0 & 0x1Fu) << 6) | (uint32_t)(data[p + 1] & 0x3Fu);
        *pos = p + 2;
        return cp;
    }
    if ((b0 & 0xF0u) == 0xE0u && p + 2 < len) {
        uint32_t cp = ((uint32_t)(b0 & 0x0Fu) << 12) | ((uint32_t)(data[p + 1] & 0x3Fu) << 6) |
                      (uint32_t)(data[p + 2] & 0x3Fu);
        *pos = p + 3;
        return cp;
    }
    if ((b0 & 0xF8u) == 0xF0u && p + 3 < len) {
        uint32_t cp = ((uint32_t)(b0 & 0x07u) << 18) | ((uint32_t)(data[p + 1] & 0x3Fu) << 12) |
                      ((uint32_t)(data[p + 2] & 0x3Fu) << 6) | (uint32_t)(data[p + 3] & 0x3Fu);
        *pos = p + 4;
        return cp;
    }
    *pos = p + 1;
    return 0xFFFDu;
}

static inline uint64_t hash_u64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

static inline uint64_t pack_short_key(const uint8_t* p, size_t n) {
    uint64_t k = (uint64_t)n;
    for (size_t i = 0; i < n; ++i) {
        k |= (uint64_t)p[i] << ((i + 1) * 8);
    }
    return k;
}

static inline uint64_t hash_bytes(const uint8_t* p, size_t n) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ ((uint64_t)n * 0xbf58476d1ce4e5b9ULL);
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t v;
        memcpy(&v, p + i, 8);
        h ^= v;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        i += 8;
    }
    if (i + 4 <= n) {
        uint32_t v;
        memcpy(&v, p + i, 4);
        h ^= v;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        i += 4;
    }
    while (i < n) {
        h ^= (uint64_t)p[i] << ((i & 7) * 8);
        h *= 0x100000001b3ULL;
        ++i;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h ? h : 1ULL;
}

typedef struct {
    uint64_t hash;
    uint32_t offset;
    uint32_t token_id;
    uint16_t length;
} LongSlot;

typedef struct {
    uint8_t* content;
    size_t len;
    uint32_t token_id;
} SpecialToken;

typedef struct {
    uint64_t key;
    uint32_t id;
} ShortSlot;

typedef struct {
    uint32_t single_byte_rank[256];

    ShortSlot* short_table;
    size_t short_cap;
    uint32_t short_mask;

    uint8_t* arena;
    size_t arena_len;
    size_t arena_cap;

    LongSlot* long_table;
    size_t long_cap;
    uint32_t long_mask;

    SpecialToken* specials;
    size_t num_specials;
    uint8_t special_first_byte[256];
    bool has_specials;
    bool all_specials_lt_pipe;
} FastVocab;

static void vocab_init_tables(FastVocab* v, size_t num_entries) {
    size_t scap = 1024;
    while (scap < num_entries + (num_entries >> 1)) scap <<= 1;
    v->short_table = (ShortSlot*)calloc(scap, sizeof(ShortSlot));
    v->short_cap = scap;
    v->short_mask = (uint32_t)(scap - 1);

    size_t lcap = 1024;
    while (lcap < (num_entries / 2 + 1024) * 2) lcap <<= 1;
    v->long_table = (LongSlot*)calloc(lcap, sizeof(LongSlot));
    v->long_cap = lcap;
    v->long_mask = (uint32_t)(lcap - 1);

    v->arena_cap = num_entries * 4 + 4096;
    v->arena = (uint8_t*)malloc(v->arena_cap);
    v->arena_len = 0;

    for (int i = 0; i < 256; ++i) v->single_byte_rank[i] = NOT_FOUND;
    memset(v->special_first_byte, 0, sizeof(v->special_first_byte));
    v->specials = NULL;
    v->num_specials = 0;
    v->has_specials = false;
    v->all_specials_lt_pipe = false;
}

static void vocab_free(FastVocab* v) {
    if (!v) return;
    free(v->short_table);
    free(v->arena);
    free(v->long_table);
    for (size_t i = 0; i < v->num_specials; ++i) {
        free(v->specials[i].content);
    }
    free(v->specials);
    free(v);
}

static void vocab_insert(FastVocab* v, const uint8_t* bytes, size_t len, uint32_t token_id) {
    if (len == 1) {
        v->single_byte_rank[bytes[0]] = token_id;
        return;
    }
    if (len >= 2 && len <= 7) {
        uint64_t k = pack_short_key(bytes, len);
        uint32_t idx = (uint32_t)hash_u64(k) & v->short_mask;
        while (v->short_table[idx].key != 0ULL) {
            idx = (idx + 1u) & v->short_mask;
        }
        v->short_table[idx].key = k;
        v->short_table[idx].id = token_id;
        return;
    }
    if (v->arena_len + len > v->arena_cap) {
        size_t ncap = v->arena_cap * 2 + len;
        v->arena = (uint8_t*)realloc(v->arena, ncap);
        v->arena_cap = ncap;
    }
    uint32_t off = (uint32_t)v->arena_len;
    memcpy(v->arena + off, bytes, len);
    v->arena_len += len;
    uint64_t h = hash_bytes(bytes, len);
    uint32_t idx = (uint32_t)h & v->long_mask;
    while (v->long_table[idx].hash != 0) {
        idx = (idx + 1u) & v->long_mask;
    }
    v->long_table[idx].hash = h;
    v->long_table[idx].offset = off;
    v->long_table[idx].token_id = token_id;
    v->long_table[idx].length = (uint16_t)len;
}

static inline uint32_t vocab_lookup(const FastVocab* v, const uint8_t* bytes, size_t len) {
    if (len == 1) return v->single_byte_rank[bytes[0]];
    if (len <= 7) {
        uint64_t k = pack_short_key(bytes, len);
        uint32_t idx = (uint32_t)hash_u64(k) & v->short_mask;
        const ShortSlot* st = v->short_table;
        for (;;) {
            uint64_t sk = st[idx].key;
            if (sk == k) return st[idx].id;
            if (sk == 0ULL) return NOT_FOUND;
            idx = (idx + 1u) & v->short_mask;
        }
    }
    uint64_t h = hash_bytes(bytes, len);
    uint32_t idx = (uint32_t)h & v->long_mask;
    const uint8_t* base = v->arena;
    const LongSlot* tbl = v->long_table;
    for (;;) {
        const LongSlot* s = &tbl[idx];
        if (s->hash == 0) return NOT_FOUND;
        if (s->hash == h && s->length == len && memcmp(base + s->offset, bytes, len) == 0) {
            return s->token_id;
        }
        idx = (idx + 1u) & v->long_mask;
    }
}

static void vocab_set_specials(
    FastVocab* v,
    const uint8_t* special_bytes,
    const int64_t* special_offsets,
    const uint32_t* special_ids,
    int64_t num_special
) {
    v->num_specials = (size_t)num_special;
    v->has_specials = (num_special > 0);
    v->all_specials_lt_pipe = v->has_specials;
    if (num_special <= 0) return;
    v->specials = (SpecialToken*)malloc((size_t)num_special * sizeof(SpecialToken));
    for (int64_t i = 0; i < num_special; ++i) {
        int64_t s = special_offsets[i];
        int64_t e = special_offsets[i + 1];
        size_t slen = (size_t)(e - s);
        uint8_t* buf = (uint8_t*)malloc(slen ? slen : 1);
        if (slen) memcpy(buf, special_bytes + s, slen);
        v->specials[i].content = buf;
        v->specials[i].len = slen;
        v->specials[i].token_id = special_ids[i];
        if (slen > 0) v->special_first_byte[buf[0]] = 1;
        if (slen < 2 || buf[0] != '<' || buf[1] != '|') {
            v->all_specials_lt_pipe = false;
        }
    }
}

static void build_byte_decoder(int16_t dec[512]) {
    for (int i = 0; i < 512; ++i) dec[i] = -1;
    bool used[256] = {false};
    for (int c = '!'; c <= '~'; ++c) { dec[c] = (int16_t)c; used[c] = true; }
    for (int c = 0xA1; c <= 0xAC; ++c) { dec[c] = (int16_t)c; used[c] = true; }
    for (int c = 0xAE; c <= 0xFF; ++c) { dec[c] = (int16_t)c; used[c] = true; }
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (!used[b]) {
            dec[256 + extra] = (int16_t)b;
            ++extra;
        }
    }
}

static inline size_t match_contraction(const uint8_t* data, size_t len, size_t pos) {
    if (pos + 1 >= len || data[pos] != '\'') return 0;
    uint8_t c1 = data[pos + 1] | 0x20u;
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (pos + 2 < len) {
        uint8_t c2 = data[pos + 2] | 0x20u;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') || (c1 == 'l' && c2 == 'l')) {
            return 3;
        }
    }
    return 0;
}

static inline size_t match_o200k_b1_body(const uint8_t* data, size_t len, size_t q) {
    size_t r = q;
    size_t last_lext_end = 0;
    while (r < len) {
        size_t next = r;
        uint32_t cp = decode_utf8(data, len, &next);
        uint8_t fl = ucd_flags(cp);
        if (fl & F_UEXT) {
            if (fl & F_LEXT) last_lext_end = next;
            r = next;
        } else {
            break;
        }
    }
    size_t u_end = r;
    while (r < len) {
        size_t next = r;
        uint32_t cp = decode_utf8(data, len, &next);
        if (ucd_flags(cp) & F_LEXT) {
            r = next;
        } else {
            break;
        }
    }
    size_t m_end = (r > u_end) ? r : last_lext_end;
    if (m_end == 0) return 0;
    return m_end + match_contraction(data, len, m_end);
}

static inline size_t match_o200k_b2_body(const uint8_t* data, size_t len, size_t q) {
    size_t r = q;
    while (r < len) {
        size_t next = r;
        uint32_t cp = decode_utf8(data, len, &next);
        if (ucd_flags(cp) & F_UEXT) {
            r = next;
        } else {
            break;
        }
    }
    if (r == q) return 0;
    while (r < len) {
        size_t next = r;
        uint32_t cp = decode_utf8(data, len, &next);
        if (ucd_flags(cp) & F_LEXT) {
            r = next;
        } else {
            break;
        }
    }
    return r + match_contraction(data, len, r);
}

static inline size_t next_o200k_piece(const uint8_t* data, size_t len, size_t pos) {
    uint8_t b0 = data[pos];

    if (b0 < 0x80u) {
        if (b0 == ' ' && pos + 1 < len && data[pos + 1] < 0x80u) {
            uint8_t b1 = data[pos + 1];
            if (b1 >= 'a' && b1 <= 'z') {
                size_t r = pos + 2;
                while (r < len && data[r] >= 'a' && data[r] <= 'z') ++r;
                if (r == len || data[r] < 0x80u) return r + match_contraction(data, len, r);
            } else if (b1 >= 'A' && b1 <= 'Z') {
                size_t r = pos + 2;
                while (r < len && data[r] >= 'A' && data[r] <= 'Z') ++r;
                while (r < len && data[r] >= 'a' && data[r] <= 'z') ++r;
                if (r == len || data[r] < 0x80u) return r + match_contraction(data, len, r);
            }
        } else if (b0 >= 'a' && b0 <= 'z') {
            size_t r = pos + 1;
            while (r < len && data[r] >= 'a' && data[r] <= 'z') ++r;
            if (r == len || data[r] < 0x80u) return r + match_contraction(data, len, r);
        } else if (b0 >= 'A' && b0 <= 'Z') {
            size_t r = pos + 1;
            while (r < len && data[r] >= 'A' && data[r] <= 'Z') ++r;
            while (r < len && data[r] >= 'a' && data[r] <= 'z') ++r;
            if (r == len || data[r] < 0x80u) return r + match_contraction(data, len, r);
        } else if (b0 >= '0' && b0 <= '9') {
            size_t r = pos + 1;
            if (r < len && data[r] >= '0' && data[r] <= '9') {
                ++r;
                if (r < len && data[r] >= '0' && data[r] <= '9') ++r;
            }
            if (r == len || data[r] < 0x80u) return r;
        }
    }

    size_t p1 = pos;
    uint32_t cp0 = decode_utf8(data, len, &p1);
    uint8_t fl0 = ucd_flags(cp0);
    bool is_prefix0 = (cp0 != '\r' && cp0 != '\n' && !(fl0 & (F_L | F_N)));

    if (is_prefix0 && p1 < len) {
        size_t m = match_o200k_b1_body(data, len, p1);
        if (m) return m;
    }
    if (fl0 & (F_UEXT | F_LEXT)) {
        size_t m = match_o200k_b1_body(data, len, pos);
        if (m) return m;
    }
    if (is_prefix0 && p1 < len) {
        size_t m = match_o200k_b2_body(data, len, p1);
        if (m) return m;
    }
    if (fl0 & F_UEXT) {
        size_t m = match_o200k_b2_body(data, len, pos);
        if (m) return m;
    }
    if (fl0 & F_N) {
        size_t r = p1;
        for (int k = 1; k < 3 && r < len; ++k) {
            size_t next = r;
            uint32_t cp = decode_utf8(data, len, &next);
            if (ucd_flags(cp) & F_N) r = next;
            else break;
        }
        return r;
    }
    {
        size_t q = pos;
        bool ok = false;
        if (cp0 == ' ') {
            if (p1 < len) {
                size_t next = p1;
                uint32_t cp1 = decode_utf8(data, len, &next);
                if (!(ucd_flags(cp1) & (F_S | F_L | F_N))) {
                    q = next;
                    ok = true;
                }
            }
        } else if (!(fl0 & (F_S | F_L | F_N))) {
            q = p1;
            ok = true;
        }
        if (ok) {
            while (q < len) {
                size_t next = q;
                uint32_t cp = decode_utf8(data, len, &next);
                if (!(ucd_flags(cp) & (F_S | F_L | F_N))) q = next;
                else break;
            }
            while (q < len && (data[q] == '\r' || data[q] == '\n' || data[q] == '/')) ++q;
            return q;
        }
    }
    if (fl0 & F_S) {
        size_t r = p1;
        size_t last_crlf_end = (cp0 == '\r' || cp0 == '\n') ? p1 : 0;
        size_t prev_start = pos;
        while (r < len) {
            size_t next = r;
            uint32_t cp = decode_utf8(data, len, &next);
            if (ucd_flags(cp) & F_S) {
                if (cp == '\r' || cp == '\n') last_crlf_end = next;
                prev_start = r;
                r = next;
            } else {
                break;
            }
        }
        if (last_crlf_end > 0) return last_crlf_end;
        if (r == len) return r;
        if (prev_start > pos) return prev_start;
        return r;
    }
    return p1;
}

typedef struct {
    int32_t* data;
    size_t len;
    size_t cap;
} Int32Buf;

static inline void i32buf_ensure(Int32Buf* b, size_t extra) {
    if (b->len + extra > b->cap) {
        size_t ncap = b->cap ? b->cap * 2 : 1024;
        while (ncap < b->len + extra) ncap *= 2;
        b->data = (int32_t*)realloc(b->data, ncap * sizeof(int32_t));
        b->cap = ncap;
    }
}

static inline void i32buf_push(Int32Buf* b, int32_t val) {
    if (__builtin_expect(b->len == b->cap, 0)) {
        i32buf_ensure(b, 1);
    }
    b->data[b->len++] = val;
}

typedef struct {
    uint64_t hash;
    uint8_t piece_len;
    uint8_t num_tokens;
    uint8_t bytes[24];
    uint32_t tokens[6];
} PieceCacheEntry;

static void bpe_encode_piece(
    const FastVocab* vocab,
    const uint8_t* piece,
    size_t len,
    Int32Buf* out,
    PieceCacheEntry* cache
) {
    if (len == 0) return;

    uint32_t direct = vocab_lookup(vocab, piece, len);
    if (direct != NOT_FOUND) {
        i32buf_push(out, (int32_t)direct);
        return;
    }
    if (len == 2) {
        i32buf_ensure(out, 2);
        out->data[out->len++] = (int32_t)vocab->single_byte_rank[piece[0]];
        out->data[out->len++] = (int32_t)vocab->single_byte_rank[piece[1]];
        return;
    }

    uint64_t ph = 0;
    PieceCacheEntry* slot = NULL;
    if (len <= 24) {
        ph = hash_bytes(piece, len);
        slot = &cache[ph & PIECE_CACHE_MASK];
        if (slot->hash == ph && slot->piece_len == len && memcmp(slot->bytes, piece, len) == 0) {
            i32buf_ensure(out, slot->num_tokens);
            for (uint8_t i = 0; i < slot->num_tokens; ++i) {
                out->data[out->len++] = (int32_t)slot->tokens[i];
            }
            return;
        }
    }

    uint32_t stack_pos[130];
    uint32_t stack_rank[130];
    uint32_t* pos = stack_pos;
    uint32_t* rnk = stack_rank;
    if (len > 128) {
        pos = (uint32_t*)malloc((len + 1) * sizeof(uint32_t));
        rnk = (uint32_t*)malloc((len + 1) * sizeof(uint32_t));
    }

    size_t n = len;
    for (size_t i = 0; i <= n; ++i) pos[i] = (uint32_t)i;
    for (size_t i = 0; i + 1 < n; ++i) {
        rnk[i] = vocab_lookup(vocab, piece + pos[i], pos[i + 2] - pos[i]);
    }
    rnk[n - 1] = NOT_FOUND;

    while (n > 1) {
        uint32_t min_rank = NOT_FOUND;
        size_t min_idx = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            if (rnk[i] < min_rank) {
                min_rank = rnk[i];
                min_idx = i;
            }
        }
        if (min_rank == NOT_FOUND) break;

        memmove(pos + min_idx + 1, pos + min_idx + 2, (n - min_idx - 1) * sizeof(uint32_t));
        memmove(rnk + min_idx + 1, rnk + min_idx + 2, (n - min_idx - 2) * sizeof(uint32_t));
        --n;
        rnk[n - 1] = NOT_FOUND;

        if (min_idx > 0) {
            rnk[min_idx - 1] = vocab_lookup(vocab, piece + pos[min_idx - 1], pos[min_idx + 1] - pos[min_idx - 1]);
        }
        if (min_idx + 1 < n) {
            rnk[min_idx] = vocab_lookup(vocab, piece + pos[min_idx], pos[min_idx + 2] - pos[min_idx]);
        }
    }

    size_t out_start = out->len;
    i32buf_ensure(out, n);
    for (size_t i = 0; i < n; ++i) {
        uint32_t tid = vocab_lookup(vocab, piece + pos[i], pos[i + 1] - pos[i]);
        out->data[out->len++] = (int32_t)tid;
    }

    if (slot != NULL && n <= 6) {
        slot->hash = ph;
        slot->piece_len = (uint8_t)len;
        slot->num_tokens = (uint8_t)n;
        memcpy(slot->bytes, piece, len);
        for (size_t i = 0; i < n; ++i) {
            slot->tokens[i] = (uint32_t)out->data[out_start + i];
        }
    }

    if (pos != stack_pos) {
        free(pos);
        free(rnk);
    }
}

static void encode_ordinary_span(
    const FastVocab* vocab,
    const uint8_t* data,
    size_t len,
    Int32Buf* out,
    PieceCacheEntry* cache
) {
    size_t pos = 0;
    while (pos < len) {
        size_t end = next_o200k_piece(data, len, pos);
        bpe_encode_piece(vocab, data + pos, end - pos, out, cache);
        pos = end;
    }
}

static void encode_document(
    const FastVocab* vocab,
    const uint8_t* data,
    size_t len,
    Int32Buf* out,
    PieceCacheEntry* cache
) {
    if (len == 0) return;
    if (!vocab->has_specials) {
        encode_ordinary_span(vocab, data, len, out, cache);
        return;
    }
    if (vocab->all_specials_lt_pipe) {
        const uint8_t* p = data;
        const uint8_t* end = data + len;
        bool maybe_special = false;
        while (p + 1 < end) {
            const void* found = memchr(p, '<', (size_t)(end - p - 1));
            if (!found) break;
            p = (const uint8_t*)found;
            if (p[1] == '|') {
                maybe_special = true;
                break;
            }
            ++p;
        }
        if (!maybe_special) {
            encode_ordinary_span(vocab, data, len, out, cache);
            return;
        }
    }

    size_t cur = 0;
    size_t scan = 0;
    while (scan < len) {
        if (vocab->special_first_byte[data[scan]]) {
            bool matched = false;
            for (size_t si = 0; si < vocab->num_specials; ++si) {
                const SpecialToken* sp = &vocab->specials[si];
                if (scan + sp->len <= len && memcmp(data + scan, sp->content, sp->len) == 0) {
                    if (scan > cur) {
                        encode_ordinary_span(vocab, data + cur, scan - cur, out, cache);
                    }
                    i32buf_push(out, (int32_t)sp->token_id);
                    scan += sp->len;
                    cur = scan;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
        }
        ++scan;
    }
    if (cur < len) {
        encode_ordinary_span(vocab, data + cur, len - cur, out, cache);
    }
}

typedef struct {
    uint32_t* row_indices;
    int32_t* id_offsets;
    int32_t* seq_lengths;
    int32_t* seq_offsets;
    size_t num_packs;
    size_t total_tokens;
    size_t total_seqs;
} PackedBatchPlan;

typedef struct {
    uint32_t* counts;
    uint32_t* order;
    uint64_t* bits;
    int32_t* q_head;
    int32_t* q_tail;
    int32_t* bin_next_in_q;
    int32_t* bin_item_head;
    int32_t* bin_item_tail;
    int32_t* item_next;
    size_t max_rows;
    int32_t seq_length;
    size_t nwords;
} PackScratch;

static void pack_scratch_init(PackScratch* sc, size_t max_rows, int32_t seq_length) {
    sc->max_rows = max_rows;
    sc->seq_length = seq_length;
    sc->nwords = (size_t)(seq_length >> 6) + 2;
    sc->counts = (uint32_t*)malloc((size_t)(seq_length + 1) * sizeof(uint32_t));
    sc->order = (uint32_t*)malloc(max_rows * sizeof(uint32_t));
    sc->bits = (uint64_t*)malloc(sc->nwords * sizeof(uint64_t));
    sc->q_head = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    sc->q_tail = (int32_t*)malloc((size_t)(seq_length + 1) * sizeof(int32_t));
    sc->bin_next_in_q = (int32_t*)malloc(max_rows * sizeof(int32_t));
    sc->bin_item_head = (int32_t*)malloc(max_rows * sizeof(int32_t));
    sc->bin_item_tail = (int32_t*)malloc(max_rows * sizeof(int32_t));
    sc->item_next = (int32_t*)malloc(max_rows * sizeof(int32_t));
}

static void pack_scratch_free(PackScratch* sc) {
    free(sc->counts);
    free(sc->order);
    free(sc->bits);
    free(sc->q_head);
    free(sc->q_tail);
    free(sc->bin_next_in_q);
    free(sc->bin_item_head);
    free(sc->bin_item_tail);
    free(sc->item_next);
}

static void pack_bfd_batch_plan(
    const int32_t* row_lens,
    size_t num_rows,
    int32_t seq_length,
    PackScratch* sc,
    PackedBatchPlan* res
) {
    uint32_t* counts = sc->counts;
    memset(counts, 0, (size_t)(seq_length + 1) * sizeof(uint32_t));
    for (size_t i = 0; i < num_rows; ++i) {
        counts[row_lens[i]]++;
    }
    uint32_t total_ord = 0;
    for (int32_t len = seq_length; len >= 0; --len) {
        uint32_t c = counts[len];
        counts[len] = total_ord;
        total_ord += c;
    }
    uint32_t* order = sc->order;
    for (size_t i = 0; i < num_rows; ++i) {
        order[counts[row_lens[i]]++] = (uint32_t)i;
    }

    size_t nwords = sc->nwords;
    uint64_t* bits = sc->bits;
    memset(bits, 0, nwords * sizeof(uint64_t));
    bits[seq_length >> 6] |= (1ULL << (seq_length & 63));

    int32_t* q_head = sc->q_head;
    int32_t* q_tail = sc->q_tail;
    memset(q_head, 0xFF, (size_t)(seq_length + 1) * sizeof(int32_t));
    memset(q_tail, 0xFF, (size_t)(seq_length + 1) * sizeof(int32_t));

    int32_t* bin_next_in_q = sc->bin_next_in_q;
    int32_t* bin_item_head = sc->bin_item_head;
    int32_t* bin_item_tail = sc->bin_item_tail;
    int32_t* item_next = sc->item_next;
    int32_t num_bins = 0;

    for (size_t oi = 0; oi < num_rows; ++oi) {
        uint32_t idx = order[oi];
        int32_t length = row_lens[idx];

        size_t w = (size_t)(length >> 6);
        uint64_t word = bits[w] & (~0ULL << (length & 63));
        int32_t space = seq_length;
        if (word) {
            space = (int32_t)((w << 6) | (size_t)__builtin_ctzll(word));
        } else {
            for (++w; w < nwords; ++w) {
                if (bits[w]) {
                    space = (int32_t)((w << 6) | (size_t)__builtin_ctzll(bits[w]));
                    break;
                }
            }
        }

        int32_t bin_id;
        if (space < seq_length) {
            bin_id = q_head[space];
            int32_t nxt = bin_next_in_q[bin_id];
            q_head[space] = nxt;
            if (nxt < 0) {
                q_tail[space] = -1;
                bits[space >> 6] &= ~(1ULL << (space & 63));
            }
            item_next[bin_item_tail[bin_id]] = (int32_t)idx;
            bin_item_tail[bin_id] = (int32_t)idx;
            item_next[idx] = -1;
        } else {
            bin_id = num_bins++;
            bin_item_head[bin_id] = (int32_t)idx;
            bin_item_tail[bin_id] = (int32_t)idx;
            item_next[idx] = -1;
        }

        int32_t new_space = space - length;
        bin_next_in_q[bin_id] = -1;
        if (q_tail[new_space] < 0) {
            q_head[new_space] = bin_id;
            q_tail[new_space] = bin_id;
        } else {
            bin_next_in_q[q_tail[new_space]] = bin_id;
            q_tail[new_space] = bin_id;
        }
        if (new_space > 0) {
            bits[new_space >> 6] |= (1ULL << (new_space & 63));
        }
    }

    res->num_packs = (size_t)num_bins;
    res->total_seqs = num_rows;
    res->row_indices = (uint32_t*)malloc(num_rows * sizeof(uint32_t));
    res->seq_lengths = (int32_t*)malloc(num_rows * sizeof(int32_t));
    res->id_offsets = (int32_t*)malloc((size_t)(num_bins + 1) * sizeof(int32_t));
    res->seq_offsets = (int32_t*)malloc((size_t)(num_bins + 1) * sizeof(int32_t));
    res->id_offsets[0] = 0;
    res->seq_offsets[0] = 0;

    size_t seq_pos = 0;
    size_t tok_pos = 0;
    for (int32_t b = 0; b < num_bins; ++b) {
        for (int32_t cur = bin_item_head[b]; cur >= 0; cur = item_next[cur]) {
            res->row_indices[seq_pos] = (uint32_t)cur;
            int32_t l = row_lens[cur];
            res->seq_lengths[seq_pos] = l;
            ++seq_pos;
            tok_pos += (size_t)l;
        }
        res->id_offsets[b + 1] = (int32_t)tok_pos;
        res->seq_offsets[b + 1] = (int32_t)seq_pos;
    }
    res->total_tokens = tok_pos;
}

void* fast_vocab_create(
    const uint8_t* vocab_bytes,
    const int64_t* vocab_offsets,
    const uint32_t* vocab_ids,
    int64_t num_vocab,
    const uint8_t* special_bytes,
    const int64_t* special_offsets,
    const uint32_t* special_ids,
    int64_t num_special
) {
    FastVocab* v = (FastVocab*)calloc(1, sizeof(FastVocab));
    vocab_init_tables(v, (size_t)num_vocab);
    for (int64_t i = 0; i < num_vocab; ++i) {
        int64_t s = vocab_offsets[i];
        int64_t e = vocab_offsets[i + 1];
        vocab_insert(v, vocab_bytes + s, (size_t)(e - s), vocab_ids[i]);
    }
    vocab_set_specials(v, special_bytes, special_offsets, special_ids, num_special);
    return v;
}

static inline bool json_skip_string(const char* s, int64_t len, int64_t* ip) {
    int64_t i = *ip;
    if (i >= len || s[i] != '"') return false;
    ++i;
    while (i < len) {
        if (s[i] == '\\') { i += 2; continue; }
        if (s[i] == '"') { *ip = i + 1; return true; }
        ++i;
    }
    return false;
}

static inline bool json_skip_balanced(const char* s, int64_t len, int64_t* ip, char open_c, char close_c) {
    int64_t i = *ip;
    if (i >= len || s[i] != open_c) return false;
    int depth = 1;
    ++i;
    while (i < len && depth > 0) {
        char c = s[i];
        if (c == '"') {
            *ip = i;
            if (!json_skip_string(s, len, ip)) return false;
            i = *ip;
        } else if (c == open_c) {
            ++depth;
            ++i;
        } else if (c == close_c) {
            --depth;
            ++i;
        } else {
            ++i;
        }
    }
    *ip = i;
    return depth == 0;
}

int64_t fast_json_strip_vocab_and_merges(
    const uint8_t* json_data,
    int64_t json_len,
    uint8_t* out_buf,
    int64_t out_cap
) {
    const char* s = (const char*)json_data;
    int64_t i = 0;
    int64_t o = 0;
    while (i < json_len) {
        if (s[i] == '"') {
            int64_t start = i;
            if (!json_skip_string(s, json_len, &i)) return -1;
            int64_t slen = i - start;
            if (o + slen > out_cap) return -1;
            memcpy(out_buf + o, s + start, (size_t)slen);
            o += slen;

            bool is_vocab = (slen == 7 && memcmp(s + start, "\"vocab\"", 7) == 0);
            bool is_merges = (slen == 8 && memcmp(s + start, "\"merges\"", 8) == 0);
            if (is_vocab || is_merges) {
                int64_t save_i = i;
                while (i < json_len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
                if (i < json_len && s[i] == ':') {
                    ++i;
                    while (i < json_len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
                    if (is_vocab && i < json_len && s[i] == '{') {
                        if (!json_skip_balanced(s, json_len, &i, '{', '}')) return -1;
                        if (o + 3 > out_cap) return -1;
                        out_buf[o++] = ':'; out_buf[o++] = '{'; out_buf[o++] = '}';
                        continue;
                    }
                    if (is_merges && i < json_len && s[i] == '[') {
                        if (!json_skip_balanced(s, json_len, &i, '[', ']')) return -1;
                        if (o + 3 > out_cap) return -1;
                        out_buf[o++] = ':'; out_buf[o++] = '['; out_buf[o++] = ']';
                        continue;
                    }
                }
                i = save_i;
            }
        } else {
            if (o >= out_cap) return -1;
            out_buf[o++] = (uint8_t)s[i++];
        }
    }
    return o;
}

static inline int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    if (c >= 'A' && c <= 'F') return c - 'A' + 10;
    return -1;
}

void* fast_vocab_create_from_json(
    const uint8_t* json_data,
    int64_t json_len,
    int64_t expected_vocab_size,
    const uint8_t* special_bytes,
    const int64_t* special_offsets,
    const uint32_t* special_ids,
    int64_t num_special,
    int64_t* out_vocab_size
) {
    const char* needle = "\"vocab\"";
    const char* base = (const char*)json_data;
    const char* end = base + json_len;
    const char* p = base;
    const char* vocab_start = NULL;
    while (p < end) {
        const char* found = (const char*)memchr(p, '"', (size_t)(end - p));
        if (!found || found + 7 > end) break;
        if (memcmp(found, needle, 7) == 0) {
            const char* q = found + 7;
            while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) ++q;
            if (q < end && *q == ':') {
                ++q;
                while (q < end && (*q == ' ' || *q == '\t' || *q == '\r' || *q == '\n')) ++q;
                if (q < end && *q == '{') {
                    vocab_start = q + 1;
                    break;
                }
            }
        }
        p = found + 1;
    }
    if (!vocab_start) return NULL;

    int16_t bdec[512];
    build_byte_decoder(bdec);

    FastVocab* v = (FastVocab*)calloc(1, sizeof(FastVocab));
    vocab_init_tables(v, (size_t)(expected_vocab_size > 0 ? expected_vocab_size : 200000));

    uint8_t tok_buf[4096];
    const char* cur = vocab_start;
    int64_t parsed = 0;
    while (cur < end) {
        while (cur < end && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n' || *cur == ',')) ++cur;
        if (cur >= end || *cur == '}') break;
        if (*cur != '"') { vocab_free(v); return NULL; }
        ++cur;
        size_t tlen = 0;
        while (cur < end && *cur != '"') {
            uint32_t cp = 0;
            if (*cur == '\\') {
                ++cur;
                if (cur >= end) { vocab_free(v); return NULL; }
                char esc = *cur++;
                switch (esc) {
                    case '"': cp = '"'; break;
                    case '\\': cp = '\\'; break;
                    case '/': cp = '/'; break;
                    case 'b': cp = '\b'; break;
                    case 'f': cp = '\f'; break;
                    case 'n': cp = '\n'; break;
                    case 'r': cp = '\r'; break;
                    case 't': cp = '\t'; break;
                    case 'u': {
                        if (cur + 4 > end) { vocab_free(v); return NULL; }
                        int h0 = hex_val(cur[0]), h1 = hex_val(cur[1]), h2 = hex_val(cur[2]), h3 = hex_val(cur[3]);
                        if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) { vocab_free(v); return NULL; }
                        cp = (uint32_t)((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        cur += 4;
                        break;
                    }
                    default: vocab_free(v); return NULL;
                }
            } else {
                size_t rel = 0;
                cp = decode_utf8((const uint8_t*)cur, (size_t)(end - cur), &rel);
                cur += rel;
            }
            if (cp >= 512 || bdec[cp] < 0 || tlen >= sizeof(tok_buf)) {
                vocab_free(v);
                return NULL;
            }
            tok_buf[tlen++] = (uint8_t)bdec[cp];
        }
        if (cur >= end || *cur != '"') { vocab_free(v); return NULL; }
        ++cur;
        while (cur < end && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n')) ++cur;
        if (cur >= end || *cur != ':') { vocab_free(v); return NULL; }
        ++cur;
        while (cur < end && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n')) ++cur;
        if (cur >= end || *cur < '0' || *cur > '9') { vocab_free(v); return NULL; }
        uint32_t tid = 0;
        while (cur < end && *cur >= '0' && *cur <= '9') {
            tid = tid * 10u + (uint32_t)(*cur - '0');
            ++cur;
        }
        vocab_insert(v, tok_buf, tlen, tid);
        ++parsed;
    }

    if (expected_vocab_size > 0 && parsed != expected_vocab_size) {
        vocab_free(v);
        return NULL;
    }
    if (out_vocab_size != NULL) {
        *out_vocab_size = parsed;
    }

    for (int64_t i = 0; i < num_special; ++i) {
        uint32_t sid = special_ids[i];
        if (sid < (uint32_t)parsed) {
            bool collision = false;
            for (size_t j = 0; j < v->short_cap; ++j) {
                if (v->short_table[j].key != 0ULL && v->short_table[j].id == sid) { collision = true; break; }
            }
            if (!collision) {
                for (int b = 0; b < 256; ++b) {
                    if (v->single_byte_rank[b] == sid) { collision = true; break; }
                }
            }
            if (!collision) {
                for (size_t j = 0; j < v->long_cap; ++j) {
                    if (v->long_table[j].hash != 0 && v->long_table[j].token_id == sid) {
                        collision = true;
                        break;
                    }
                }
            }
            if (collision) {
                vocab_free(v);
                return NULL;
            }
        }
    }

    vocab_set_specials(v, special_bytes, special_offsets, special_ids, num_special);
    return v;
}

void fast_vocab_destroy(void* handle) {
    vocab_free((FastVocab*)handle);
}

typedef struct {
    int32_t owner_tid;
    int64_t slab_base;
    int32_t* row_offsets;
    uint8_t* kept;
    int64_t count;
} TokenChunk;

typedef struct {
    const FastVocab* vocab;
    const uint8_t* str_data;
    const int32_t* off32;
    const int64_t* off64;
    int is_large_string;
    const uint8_t* null_bitmap;
    int64_t bitmap_offset;
    int64_t num_rows;
    int32_t eos_token_id;
    int32_t seq_length;
    int64_t num_chunks;
    TokenChunk* chunks;
    Int32Buf* thread_slabs;
    int64_t next_chunk;
    int next_tid;
} TokCtx;

#define CHUNK_ROWS 128

static void tok_worker(void* raw) {
    TokCtx* c = (TokCtx*)raw;
    int tid = __atomic_fetch_add(&c->next_tid, 1, __ATOMIC_RELAXED);
    Int32Buf* slab = &c->thread_slabs[tid];
    slab->cap = 1u << 22; // 4M ints = 16 MB initial per-thread slab (1 mmap per thread!)
    slab->data = (int32_t*)malloc(slab->cap * sizeof(int32_t));
    slab->len = 0;

    PieceCacheEntry* cache = (PieceCacheEntry*)calloc(PIECE_CACHE_SIZE, sizeof(PieceCacheEntry));
    for (;;) {
        int64_t cid = __atomic_fetch_add(&c->next_chunk, 1, __ATOMIC_RELAXED);
        if (cid >= c->num_chunks) break;
        int64_t r_start = cid * CHUNK_ROWS;
        int64_t r_end = (r_start + CHUNK_ROWS < c->num_rows) ? (r_start + CHUNK_ROWS) : c->num_rows;
        int64_t count = r_end - r_start;
        TokenChunk* ch = &c->chunks[cid];
        ch->owner_tid = tid;
        ch->slab_base = (int64_t)slab->len;
        ch->count = count;
        ch->row_offsets = (int32_t*)malloc((size_t)(count + 1) * sizeof(int32_t));
        ch->kept = (uint8_t*)calloc((size_t)count, 1);
        ch->row_offsets[0] = 0;
        for (int64_t i = 0; i < count; ++i) {
            int64_t row = r_start + i;
            bool is_valid = true;
            if (c->null_bitmap != NULL) {
                int64_t bit = c->bitmap_offset + row;
                is_valid = ((c->null_bitmap[bit >> 3] >> (bit & 7)) & 1) != 0;
            }
            if (is_valid) {
                int64_t s = c->is_large_string ? c->off64[row] : (int64_t)c->off32[row];
                int64_t e = c->is_large_string ? c->off64[row + 1] : (int64_t)c->off32[row + 1];
                if (e > s) {
                    size_t before = slab->len;
                    encode_document(c->vocab, c->str_data + s, (size_t)(e - s), slab, cache);
                    if (c->eos_token_id >= 0) {
                        i32buf_push(slab, c->eos_token_id);
                    }
                    size_t tok_len = slab->len - before;
                    if (tok_len > 0) {
                        if ((int32_t)tok_len > c->seq_length) {
                            slab->len = before + (size_t)c->seq_length;
                        }
                        ch->kept[i] = 1;
                    }
                }
            }
            ch->row_offsets[i + 1] = (int32_t)((int64_t)slab->len - ch->slab_base);
        }
    }
    free(cache);
}

typedef struct {
    const int32_t* kept_lens;
    int64_t total_kept;
    int32_t seq_length;
    int32_t pack_batch_rows;
    int64_t num_batches;
    PackedBatchPlan* plans;
    int64_t next_batch;
} PackCtx;

static void pack_worker(void* raw) {
    PackCtx* c = (PackCtx*)raw;
    PackScratch sc;
    pack_scratch_init(&sc, (size_t)c->pack_batch_rows, c->seq_length);
    for (;;) {
        int64_t bid = __atomic_fetch_add(&c->next_batch, 1, __ATOMIC_RELAXED);
        if (bid >= c->num_batches) break;
        int64_t s = bid * c->pack_batch_rows;
        int64_t e = (s + c->pack_batch_rows < c->total_kept) ? (s + c->pack_batch_rows) : c->total_kept;
        pack_bfd_batch_plan(c->kept_lens + s, (size_t)(e - s), c->seq_length, &sc, &c->plans[bid]);
    }
    pack_scratch_free(&sc);
}

typedef struct {
    int32_t* input_ids;
    int8_t* attention_mask;
    int32_t* id_offsets;
    int32_t* seq_lengths;
    int32_t* seq_offsets;
    int64_t kept_rows;
    int64_t num_packs;
    int64_t total_tokens;
    int64_t total_seqs;
} PackedOutputHandle;

typedef struct {
    const int32_t* const* kept_ptrs;
    const int32_t* kept_lens;
    int32_t pack_batch_rows;
    int64_t num_batches;
    const PackedBatchPlan* plans;
    const int64_t* pack_base;
    const int64_t* tok_base;
    const int64_t* seq_base;
    PackedOutputHandle* out;
    int64_t next_copy;
} CopyCtx;

static void copy_worker(void* raw) {
    CopyCtx* c = (CopyCtx*)raw;
    for (;;) {
        int64_t b = __atomic_fetch_add(&c->next_copy, 1, __ATOMIC_RELAXED);
        if (b >= c->num_batches) break;
        const PackedBatchPlan* pb = &c->plans[b];
        int64_t p0 = c->pack_base[b];
        int64_t t0 = c->tok_base[b];
        int64_t s0 = c->seq_base[b];
        int64_t row_base = b * c->pack_batch_rows;

        int32_t* dst = c->out->input_ids + t0;
        for (size_t i = 0; i < pb->total_seqs; ++i) {
            uint32_t ridx = pb->row_indices[i];
            int32_t l = pb->seq_lengths[i];
            memcpy(dst, c->kept_ptrs[row_base + ridx], (size_t)l * sizeof(int32_t));
            dst += l;
        }
        if (pb->total_tokens > 0) {
            memset(c->out->attention_mask + t0, 1, pb->total_tokens);
        }
        if (pb->total_seqs > 0) {
            memcpy(c->out->seq_lengths + s0, pb->seq_lengths, pb->total_seqs * sizeof(int32_t));
        }
        for (size_t i = 1; i <= pb->num_packs; ++i) {
            c->out->id_offsets[p0 + (int64_t)i] = (int32_t)t0 + pb->id_offsets[i];
            c->out->seq_offsets[p0 + (int64_t)i] = (int32_t)s0 + pb->seq_offsets[i];
        }
    }
}

static void* aligned_alloc64(size_t nbytes) {
    void* p = NULL;
    size_t sz = nbytes ? nbytes : 64;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
}

void* fast_tokenize_and_pack_bfd(
    void* vocab_handle,
    const uint8_t* str_data,
    const void* str_offsets,
    int is_large_string,
    const uint8_t* null_bitmap,
    int64_t bitmap_offset,
    int64_t num_rows,
    int32_t eos_token_id,
    int32_t seq_length,
    int32_t pack_batch_rows,
    int32_t num_threads
) {
    const FastVocab* vocab = (const FastVocab*)vocab_handle;
    int nthreads = num_threads > 1 ? (int)num_threads : 1;
    int64_t num_chunks = (num_rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
    TokenChunk* chunks = (TokenChunk*)calloc((size_t)(num_chunks ? num_chunks : 1), sizeof(TokenChunk));
    Int32Buf* thread_slabs = (Int32Buf*)calloc((size_t)nthreads, sizeof(Int32Buf));

    TokCtx tctx = {
        vocab,
        str_data,
        (const int32_t*)str_offsets,
        (const int64_t*)str_offsets,
        is_large_string,
        null_bitmap,
        bitmap_offset,
        num_rows,
        eos_token_id,
        seq_length,
        num_chunks,
        chunks,
        thread_slabs,
        0,
        0,
    };
    run_parallel(nthreads, tok_worker, &tctx);

    const int32_t** kept_ptrs = (const int32_t**)malloc((size_t)(num_rows ? num_rows : 1) * sizeof(const int32_t*));
    int32_t* kept_lens = (int32_t*)malloc((size_t)(num_rows ? num_rows : 1) * sizeof(int32_t));
    int64_t total_kept = 0;
    for (int64_t cid = 0; cid < num_chunks; ++cid) {
        const TokenChunk* ch = &chunks[cid];
        const int32_t* base = thread_slabs[ch->owner_tid].data + ch->slab_base;
        for (int64_t i = 0; i < ch->count; ++i) {
            if (ch->kept[i]) {
                int32_t s = ch->row_offsets[i];
                int32_t e = ch->row_offsets[i + 1];
                kept_ptrs[total_kept] = base + s;
                kept_lens[total_kept] = e - s;
                ++total_kept;
            }
        }
    }

    int64_t num_batches = (total_kept + pack_batch_rows - 1) / pack_batch_rows;
    PackedBatchPlan* plans = (PackedBatchPlan*)calloc((size_t)(num_batches ? num_batches : 1), sizeof(PackedBatchPlan));
    PackCtx pctx = {kept_lens, total_kept, seq_length, pack_batch_rows, num_batches, plans, 0};
    run_parallel(nthreads, pack_worker, &pctx);

    int64_t* pack_base = (int64_t*)calloc((size_t)(num_batches + 1), sizeof(int64_t));
    int64_t* tok_base = (int64_t*)calloc((size_t)(num_batches + 1), sizeof(int64_t));
    int64_t* seq_base = (int64_t*)calloc((size_t)(num_batches + 1), sizeof(int64_t));
    for (int64_t b = 0; b < num_batches; ++b) {
        pack_base[b + 1] = pack_base[b] + (int64_t)plans[b].num_packs;
        tok_base[b + 1] = tok_base[b] + (int64_t)plans[b].total_tokens;
        seq_base[b + 1] = seq_base[b] + (int64_t)plans[b].total_seqs;
    }

    PackedOutputHandle* out = (PackedOutputHandle*)calloc(1, sizeof(PackedOutputHandle));
    out->kept_rows = total_kept;
    out->num_packs = pack_base[num_batches];
    out->total_tokens = tok_base[num_batches];
    out->total_seqs = seq_base[num_batches];
    out->input_ids = (int32_t*)aligned_alloc64((size_t)out->total_tokens * sizeof(int32_t));
    out->attention_mask = (int8_t*)aligned_alloc64((size_t)out->total_tokens);
    out->id_offsets = (int32_t*)aligned_alloc64((size_t)(out->num_packs + 1) * sizeof(int32_t));
    out->seq_lengths = (int32_t*)aligned_alloc64((size_t)out->total_seqs * sizeof(int32_t));
    out->seq_offsets = (int32_t*)aligned_alloc64((size_t)(out->num_packs + 1) * sizeof(int32_t));
    out->id_offsets[0] = 0;
    out->seq_offsets[0] = 0;

    CopyCtx cctx = {kept_ptrs, kept_lens, pack_batch_rows, num_batches, plans, pack_base, tok_base, seq_base, out, 0};
    run_parallel(nthreads, copy_worker, &cctx);

    for (int64_t b = 0; b < num_batches; ++b) {
        free(plans[b].row_indices);
        free(plans[b].id_offsets);
        free(plans[b].seq_lengths);
        free(plans[b].seq_offsets);
    }
    free(plans);
    free(pack_base);
    free(tok_base);
    free(seq_base);
    free(kept_ptrs);
    free(kept_lens);
    for (int64_t cid = 0; cid < num_chunks; ++cid) {
        free(chunks[cid].row_offsets);
        free(chunks[cid].kept);
    }
    free(chunks);
    for (int t = 0; t < nthreads; ++t) {
        free(thread_slabs[t].data);
    }
    free(thread_slabs);

    return out;
}

void fast_packed_output_info(
    void* handle,
    int64_t* out_kept_rows,
    int64_t* out_num_packs,
    int64_t* out_total_tokens,
    int64_t* out_total_seqs,
    const int32_t** out_input_ids,
    const int8_t** out_attention_mask,
    const int32_t** out_id_offsets,
    const int32_t** out_seq_lengths,
    const int32_t** out_seq_offsets
) {
    PackedOutputHandle* o = (PackedOutputHandle*)handle;
    *out_kept_rows = o->kept_rows;
    *out_num_packs = o->num_packs;
    *out_total_tokens = o->total_tokens;
    *out_total_seqs = o->total_seqs;
    *out_input_ids = o->input_ids;
    *out_attention_mask = o->attention_mask;
    *out_id_offsets = o->id_offsets;
    *out_seq_lengths = o->seq_lengths;
    *out_seq_offsets = o->seq_offsets;
}

void fast_packed_output_destroy(void* handle) {
    PackedOutputHandle* o = (PackedOutputHandle*)handle;
    if (!o) return;
    free(o->input_ids);
    free(o->attention_mask);
    free(o->id_offsets);
    free(o->seq_lengths);
    free(o->seq_offsets);
    free(o);
}
