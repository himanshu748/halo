// Fast multi-threaded ByteLevel BPE tokenizer + BFD packer for Halo raw-text preparation.
// Pure C++17, zero external dependencies.

#include "_ucd_tables.h"

#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <pthread.h>
#include <vector>

namespace {

template <typename F>
void run_parallel(int nthreads, F& fn) {
    if (nthreads <= 1) {
        fn();
        return;
    }
    struct Trampoline {
        static void* run(void* arg) {
            (*static_cast<F*>(arg))();
            return nullptr;
        }
    };
    std::vector<pthread_t> tids(static_cast<size_t>(nthreads - 1));
    for (int t = 0; t < nthreads - 1; ++t) {
        pthread_create(&tids[static_cast<size_t>(t)], nullptr, &Trampoline::run, &fn);
    }
    fn();
    for (int t = 0; t < nthreads - 1; ++t) {
        pthread_join(tids[static_cast<size_t>(t)], nullptr);
    }
}

// Character class bitflags matching _ucd_tables.h
constexpr uint8_t F_UEXT = 1 << 0; // [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]
constexpr uint8_t F_LEXT = 1 << 1; // [\p{Ll}\p{Lm}\p{Lo}\p{M}]
constexpr uint8_t F_L    = 1 << 2; // \p{L}
constexpr uint8_t F_N    = 1 << 3; // \p{N}
constexpr uint8_t F_S    = 1 << 4; // \s

inline uint8_t ucd_flags(uint32_t cp) noexcept {
    if (cp < 0x110000u) {
        return UCD_STAGE2[(static_cast<uint32_t>(UCD_STAGE1[cp >> 8]) << 8) | (cp & 0xFFu)];
    }
    return 0;
}

inline uint32_t decode_utf8(const uint8_t* data, size_t len, size_t& pos) noexcept {
    uint8_t b0 = data[pos];
    if (b0 < 0x80u) {
        pos += 1;
        return b0;
    }
    if ((b0 & 0xE0u) == 0xC0u && pos + 1 < len) {
        uint32_t cp = ((b0 & 0x1Fu) << 6) | (data[pos + 1] & 0x3Fu);
        pos += 2;
        return cp;
    }
    if ((b0 & 0xF0u) == 0xE0u && pos + 2 < len) {
        uint32_t cp = ((b0 & 0x0Fu) << 12) | ((data[pos + 1] & 0x3Fu) << 6) | (data[pos + 2] & 0x3Fu);
        pos += 3;
        return cp;
    }
    if ((b0 & 0xF8u) == 0xF0u && pos + 3 < len) {
        uint32_t cp = ((b0 & 0x07u) << 18) | ((data[pos + 1] & 0x3Fu) << 12) |
                      ((data[pos + 2] & 0x3Fu) << 6) | (data[pos + 3] & 0x3Fu);
        pos += 4;
        return cp;
    }
    pos += 1;
    return 0xFFFDu;
}

inline uint64_t hash_u64(uint64_t x) noexcept {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    x ^= x >> 31;
    return x;
}

inline uint64_t pack_short_key(const uint8_t* p, size_t n) noexcept {
    // n is in 2..7; low byte = n, upper 7 bytes = token bytes (zero-padded).
    uint64_t k = static_cast<uint64_t>(n);
    for (size_t i = 0; i < n; ++i) {
        k |= static_cast<uint64_t>(p[i]) << ((i + 1) * 8);
    }
    return k;
}

inline uint64_t hash_bytes(const uint8_t* p, size_t n) noexcept {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ (n * 0xbf58476d1ce4e5b9ULL);
    size_t i = 0;
    while (i + 8 <= n) {
        uint64_t v;
        std::memcpy(&v, p + i, 8);
        h ^= v;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        i += 8;
    }
    if (i + 4 <= n) {
        uint32_t v;
        std::memcpy(&v, p + i, 4);
        h ^= v;
        h *= 0x94d049bb133111ebULL;
        h ^= h >> 31;
        i += 4;
    }
    while (i < n) {
        h ^= static_cast<uint64_t>(p[i]) << ((i & 7) * 8);
        h *= 0x100000001b3ULL;
        ++i;
    }
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    return h ? h : 1ULL;
}

struct LongSlot {
    uint64_t hash;
    uint32_t offset;
    uint32_t token_id;
    uint16_t length;
};

struct SpecialToken {
    std::vector<uint8_t> content;
    uint32_t token_id;
};

struct FastVocab {
    // 1-byte tokens: direct array lookup
    uint32_t single_byte_rank[256];

    // 2..7-byte tokens (~88% of lookups): inline 64-bit key table, zero pointer chase!
    std::vector<uint64_t> short_keys;
    std::vector<uint32_t> short_ids;
    uint32_t short_mask = 0;

    // >=8-byte tokens: arena + open-addressing table
    std::vector<uint8_t> arena;
    std::vector<LongSlot> long_table;
    uint32_t long_mask = 0;

    std::vector<SpecialToken> specials;
    uint8_t special_first_byte[256];
    bool has_specials = false;
    bool all_specials_lt_pipe = false;

    static constexpr uint32_t NOT_FOUND = UINT32_MAX;

    void init_tables(size_t num_entries) {
        size_t scap = 1024;
        while (scap < num_entries * 2) scap <<= 1;
        short_keys.assign(scap, 0ULL);
        short_ids.assign(scap, NOT_FOUND);
        short_mask = static_cast<uint32_t>(scap - 1);

        size_t lcap = 1024;
        while (lcap < (num_entries / 2 + 1024) * 2) lcap <<= 1;
        long_table.assign(lcap, LongSlot{0, 0, NOT_FOUND, 0});
        long_mask = static_cast<uint32_t>(lcap - 1);

        for (int i = 0; i < 256; ++i) single_byte_rank[i] = NOT_FOUND;
        std::memset(special_first_byte, 0, sizeof(special_first_byte));
    }

    void insert(const uint8_t* bytes, size_t len, uint32_t token_id) {
        if (len == 1) {
            single_byte_rank[bytes[0]] = token_id;
            return;
        }
        if (len >= 2 && len <= 7) {
            uint64_t k = pack_short_key(bytes, len);
            uint32_t idx = static_cast<uint32_t>(hash_u64(k)) & short_mask;
            while (short_keys[idx] != 0ULL) {
                idx = (idx + 1) & short_mask;
            }
            short_keys[idx] = k;
            short_ids[idx] = token_id;
            return;
        }
        uint32_t off = static_cast<uint32_t>(arena.size());
        arena.insert(arena.end(), bytes, bytes + len);
        uint64_t h = hash_bytes(bytes, len);
        uint32_t idx = static_cast<uint32_t>(h) & long_mask;
        while (long_table[idx].hash != 0) {
            idx = (idx + 1) & long_mask;
        }
        long_table[idx] = LongSlot{h, off, token_id, static_cast<uint16_t>(len)};
    }

    inline uint32_t lookup(const uint8_t* bytes, size_t len) const noexcept {
        if (len == 1) return single_byte_rank[bytes[0]];
        if (len <= 7) {
            uint64_t k = pack_short_key(bytes, len);
            uint32_t idx = static_cast<uint32_t>(hash_u64(k)) & short_mask;
            while (true) {
                uint64_t sk = short_keys[idx];
                if (sk == k) return short_ids[idx];
                if (sk == 0ULL) return NOT_FOUND;
                idx = (idx + 1) & short_mask;
            }
        }
        uint64_t h = hash_bytes(bytes, len);
        uint32_t idx = static_cast<uint32_t>(h) & long_mask;
        const uint8_t* base = arena.data();
        while (true) {
            const LongSlot& s = long_table[idx];
            if (s.hash == 0) return NOT_FOUND;
            if (s.hash == h && s.length == len && std::memcmp(base + s.offset, bytes, len) == 0) {
                return s.token_id;
            }
            idx = (idx + 1) & long_mask;
        }
    }

    void finalize_specials() {
        has_specials = !specials.empty();
        all_specials_lt_pipe = has_specials;
        for (const auto& sp : specials) {
            if (!sp.content.empty()) {
                special_first_byte[static_cast<uint8_t>(sp.content[0])] = 1;
            }
            if (sp.content.size() < 2 || sp.content[0] != '<' || sp.content[1] != '|') {
                all_specials_lt_pipe = false;
            }
        }
    }
};

void build_byte_decoder(int16_t dec[512]) {
    for (int i = 0; i < 512; ++i) dec[i] = -1;
    bool used[256] = {};
    for (int c = '!'; c <= '~'; ++c) { dec[c] = c; used[c] = true; }
    for (int c = 0xA1; c <= 0xAC; ++c) { dec[c] = c; used[c] = true; }
    for (int c = 0xAE; c <= 0xFF; ++c) { dec[c] = c; used[c] = true; }
    int extra = 0;
    for (int b = 0; b < 256; ++b) {
        if (!used[b]) {
            dec[256 + extra] = static_cast<int16_t>(b);
            ++extra;
        }
    }
}

inline size_t match_contraction(const uint8_t* data, size_t len, size_t pos) noexcept {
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

inline size_t match_o200k_b1_body(const uint8_t* data, size_t len, size_t q) noexcept {
    size_t r = q;
    size_t last_lext_end = 0;
    while (r < len) {
        size_t next = r;
        uint32_t cp = decode_utf8(data, len, next);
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
        uint32_t cp = decode_utf8(data, len, next);
        uint8_t fl = ucd_flags(cp);
        if (fl & F_LEXT) {
            r = next;
        } else {
            break;
        }
    }
    size_t m_end = (r > u_end) ? r : last_lext_end;
    if (m_end == 0) return 0;
    return m_end + match_contraction(data, len, m_end);
}

inline size_t match_o200k_b2_body(const uint8_t* data, size_t len, size_t q) noexcept {
    size_t r = q;
    while (r < len) {
        size_t next = r;
        uint32_t cp = decode_utf8(data, len, next);
        if (ucd_flags(cp) & F_UEXT) {
            r = next;
        } else {
            break;
        }
    }
    if (r == q) return 0;
    while (r < len) {
        size_t next = r;
        uint32_t cp = decode_utf8(data, len, next);
        if (ucd_flags(cp) & F_LEXT) {
            r = next;
        } else {
            break;
        }
    }
    return r + match_contraction(data, len, r);
}

inline size_t next_o200k_piece(const uint8_t* data, size_t len, size_t pos) noexcept {
    uint8_t b0 = data[pos];

    // Fast ASCII common paths
    if (b0 < 0x80u) {
        if (b0 >= 'a' && b0 <= 'z') {
            size_t r = pos + 1;
            while (r < len && data[r] >= 'a' && data[r] <= 'z') ++r;
            if (r == len || data[r] < 0x80u) return r + match_contraction(data, len, r);
        } else if (b0 == ' ' && pos + 1 < len && data[pos + 1] < 0x80u) {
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

    // General exact Unicode 16.0 path
    size_t p1 = pos;
    uint32_t cp0 = decode_utf8(data, len, p1);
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
            uint32_t cp = decode_utf8(data, len, next);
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
                uint32_t cp1 = decode_utf8(data, len, next);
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
                uint32_t cp = decode_utf8(data, len, next);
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
            uint32_t cp = decode_utf8(data, len, next);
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

struct PieceCacheEntry {
    uint64_t hash;
    uint8_t piece_len;
    uint8_t num_tokens;
    uint8_t bytes[32];
    uint32_t tokens[8];
};

constexpr size_t PIECE_CACHE_SIZE = 4096;
constexpr size_t PIECE_CACHE_MASK = PIECE_CACHE_SIZE - 1;

void bpe_encode_piece(
    const FastVocab& vocab,
    const uint8_t* piece,
    size_t len,
    std::vector<int32_t>& out,
    PieceCacheEntry* cache
) {
    if (len == 0) return;

    uint32_t direct = vocab.lookup(piece, len);
    if (direct != FastVocab::NOT_FOUND) {
        out.push_back(static_cast<int32_t>(direct));
        return;
    }

    uint64_t ph = 0;
    PieceCacheEntry* slot = nullptr;
    if (len <= 32) {
        ph = hash_bytes(piece, len);
        slot = &cache[ph & PIECE_CACHE_MASK];
        if (slot->hash == ph && slot->piece_len == len && std::memcmp(slot->bytes, piece, len) == 0) {
            for (uint8_t i = 0; i < slot->num_tokens; ++i) {
                out.push_back(static_cast<int32_t>(slot->tokens[i]));
            }
            return;
        }
    }

    uint32_t stack_pos[130];
    uint32_t stack_rank[130];
    std::vector<uint32_t> heap_pos;
    std::vector<uint32_t> heap_rank;
    uint32_t* pos = stack_pos;
    uint32_t* rnk = stack_rank;
    if (len > 128) {
        heap_pos.resize(len + 1);
        heap_rank.resize(len + 1);
        pos = heap_pos.data();
        rnk = heap_rank.data();
    }

    size_t n = len;
    for (size_t i = 0; i <= n; ++i) pos[i] = static_cast<uint32_t>(i);
    for (size_t i = 0; i + 1 < n; ++i) {
        rnk[i] = vocab.lookup(piece + pos[i], pos[i + 2] - pos[i]);
    }
    rnk[n - 1] = FastVocab::NOT_FOUND;

    while (n > 1) {
        uint32_t min_rank = FastVocab::NOT_FOUND;
        size_t min_idx = 0;
        for (size_t i = 0; i + 1 < n; ++i) {
            if (rnk[i] < min_rank) {
                min_rank = rnk[i];
                min_idx = i;
            }
        }
        if (min_rank == FastVocab::NOT_FOUND) break;

        std::memmove(pos + min_idx + 1, pos + min_idx + 2, (n - min_idx - 1) * sizeof(uint32_t));
        std::memmove(rnk + min_idx + 1, rnk + min_idx + 2, (n - min_idx - 2) * sizeof(uint32_t));
        --n;
        rnk[n - 1] = FastVocab::NOT_FOUND;

        if (min_idx > 0) {
            rnk[min_idx - 1] = vocab.lookup(piece + pos[min_idx - 1], pos[min_idx + 1] - pos[min_idx - 1]);
        }
        if (min_idx + 1 < n) {
            rnk[min_idx] = vocab.lookup(piece + pos[min_idx], pos[min_idx + 2] - pos[min_idx]);
        }
    }

    size_t out_start = out.size();
    for (size_t i = 0; i < n; ++i) {
        uint32_t tid = vocab.lookup(piece + pos[i], pos[i + 1] - pos[i]);
        out.push_back(static_cast<int32_t>(tid));
    }

    if (slot != nullptr && n <= 8) {
        slot->hash = ph;
        slot->piece_len = static_cast<uint8_t>(len);
        slot->num_tokens = static_cast<uint8_t>(n);
        std::memcpy(slot->bytes, piece, len);
        for (size_t i = 0; i < n; ++i) {
            slot->tokens[i] = static_cast<uint32_t>(out[out_start + i]);
        }
    }
}

void encode_ordinary_span(
    const FastVocab& vocab,
    const uint8_t* data,
    size_t len,
    std::vector<int32_t>& out,
    PieceCacheEntry* cache
) {
    size_t pos = 0;
    while (pos < len) {
        size_t end = next_o200k_piece(data, len, pos);
        bpe_encode_piece(vocab, data + pos, end - pos, out, cache);
        pos = end;
    }
}

void encode_document(
    const FastVocab& vocab,
    const uint8_t* data,
    size_t len,
    std::vector<int32_t>& out,
    PieceCacheEntry* cache
) {
    if (len == 0) return;
    if (!vocab.has_specials) {
        encode_ordinary_span(vocab, data, len, out, cache);
        return;
    }
    if (vocab.all_specials_lt_pipe) {
        const uint8_t* p = data;
        const uint8_t* end = data + len;
        bool maybe_special = false;
        while (p + 1 < end) {
            const void* found = std::memchr(p, '<', static_cast<size_t>(end - p - 1));
            if (!found) break;
            p = static_cast<const uint8_t*>(found);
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
        if (vocab.special_first_byte[data[scan]]) {
            bool matched = false;
            for (const auto& sp : vocab.specials) {
                size_t slen = sp.content.size();
                if (scan + slen <= len && std::memcmp(data + scan, sp.content.data(), slen) == 0) {
                    if (scan > cur) {
                        encode_ordinary_span(vocab, data + cur, scan - cur, out, cache);
                    }
                    out.push_back(static_cast<int32_t>(sp.token_id));
                    scan += slen;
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

struct BestFitSet {
    int max_val;
    std::vector<uint64_t> bits;

    explicit BestFitSet(int max_v) : max_val(max_v), bits((max_v >> 6) + 2, 0ULL) {}

    inline void add(int space) noexcept { bits[space >> 6] |= (1ULL << (space & 63)); }
    inline void remove(int space) noexcept { bits[space >> 6] &= ~(1ULL << (space & 63)); }

    inline int search(int length) const noexcept {
        size_t w = static_cast<size_t>(length >> 6);
        uint64_t word = bits[w] & (~0ULL << (length & 63));
        if (word) return static_cast<int>((w << 6) | __builtin_ctzll(word));
        size_t nw = bits.size();
        for (++w; w < nw; ++w) {
            if (bits[w]) return static_cast<int>((w << 6) | __builtin_ctzll(bits[w]));
        }
        return max_val;
    }
};

struct PackedBatchResult {
    std::vector<int32_t> input_ids;
    std::vector<int32_t> id_offsets;
    std::vector<int32_t> seq_lengths;
    std::vector<int32_t> seq_offsets;
};

void pack_bfd_batch(
    const int32_t* const* row_ptrs,
    const int32_t* row_lens,
    size_t num_rows,
    int32_t seq_length,
    PackedBatchResult& res
) {
    // Stable descending sort by row_lens[i] in O(num_rows + seq_length) via counting sort.
    std::vector<uint32_t> counts(static_cast<size_t>(seq_length + 1), 0);
    for (size_t i = 0; i < num_rows; ++i) {
        counts[static_cast<size_t>(row_lens[i])]++;
    }
    uint32_t total_ord = 0;
    for (int32_t len = seq_length; len >= 0; --len) {
        uint32_t c = counts[static_cast<size_t>(len)];
        counts[static_cast<size_t>(len)] = total_ord;
        total_ord += c;
    }
    std::vector<uint32_t> order(num_rows);
    for (size_t i = 0; i < num_rows; ++i) {
        order[counts[static_cast<size_t>(row_lens[i])]++] = static_cast<uint32_t>(i);
    }

    BestFitSet bf(seq_length);
    bf.add(seq_length);

    struct BinQueue {
        std::vector<int32_t> items;
        size_t head = 0;
        bool empty() const noexcept { return head >= items.size(); }
        int32_t pop_front() noexcept { return items[head++]; }
        void push_back(int32_t v) { items.push_back(v); }
    };
    std::vector<BinQueue> bins_by_space(static_cast<size_t>(seq_length + 1));
    std::vector<std::vector<uint32_t>> bins;
    bins.reserve(num_rows / 4 + 16);

    for (uint32_t idx : order) {
        int32_t length = row_lens[idx];
        int32_t space = bf.search(length);
        int32_t bin_id;
        if (space < seq_length) {
            bin_id = bins_by_space[static_cast<size_t>(space)].pop_front();
            if (bins_by_space[static_cast<size_t>(space)].empty()) {
                bf.remove(space);
            }
        } else {
            bin_id = static_cast<int32_t>(bins.size());
            bins.emplace_back();
        }
        bins[static_cast<size_t>(bin_id)].push_back(idx);
        int32_t new_space = space - length;
        bins_by_space[static_cast<size_t>(new_space)].push_back(bin_id);
        if (new_space > 0) {
            bf.add(new_space);
        }
    }

    size_t total_tokens = 0;
    size_t total_seqs = 0;
    for (const auto& b : bins) {
        total_seqs += b.size();
        for (uint32_t idx : b) total_tokens += row_lens[idx];
    }
    res.input_ids.reserve(total_tokens);
    res.id_offsets.reserve(bins.size() + 1);
    res.seq_lengths.reserve(total_seqs);
    res.seq_offsets.reserve(bins.size() + 1);
    res.id_offsets.push_back(0);
    res.seq_offsets.push_back(0);
    for (const auto& b : bins) {
        for (uint32_t idx : b) {
            int32_t l = row_lens[idx];
            res.input_ids.insert(res.input_ids.end(), row_ptrs[idx], row_ptrs[idx] + l);
            res.seq_lengths.push_back(l);
        }
        res.id_offsets.push_back(static_cast<int32_t>(res.input_ids.size()));
        res.seq_offsets.push_back(static_cast<int32_t>(res.seq_lengths.size()));
    }
}

} // namespace

extern "C" {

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
    auto* v = new FastVocab();
    v->init_tables(static_cast<size_t>(num_vocab));
    v->arena.reserve(static_cast<size_t>(vocab_offsets[num_vocab] / 2 + 1024));
    for (int64_t i = 0; i < num_vocab; ++i) {
        int64_t s = vocab_offsets[i];
        int64_t e = vocab_offsets[i + 1];
        v->insert(vocab_bytes + s, static_cast<size_t>(e - s), vocab_ids[i]);
    }
    v->specials.reserve(static_cast<size_t>(num_special));
    for (int64_t i = 0; i < num_special; ++i) {
        int64_t s = special_offsets[i];
        int64_t e = special_offsets[i + 1];
        v->specials.push_back(SpecialToken{
            std::vector<uint8_t>(special_bytes + s, special_bytes + e),
            special_ids[i]
        });
    }
    v->finalize_specials();
    return v;
}

// Copy JSON while replacing top-level/model "vocab": {...} and "merges": [...] with {} and [].
// Returns stripped length (>= 0) on success, or -1 on malformed JSON.
int64_t fast_json_strip_vocab_and_merges(
    const uint8_t* json_data,
    int64_t json_len,
    uint8_t* out_buf,
    int64_t out_cap
) {
    const char* s = reinterpret_cast<const char*>(json_data);
    int64_t i = 0;
    int64_t o = 0;
    auto emit = [&](char c) -> bool {
        if (o >= out_cap) return false;
        out_buf[o++] = static_cast<uint8_t>(c);
        return true;
    };
    auto skip_ws = [&]() {
        while (i < json_len && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    };
    auto skip_string = [&]() -> bool {
        if (i >= json_len || s[i] != '"') return false;
        ++i;
        while (i < json_len) {
            if (s[i] == '\\') { i += 2; continue; }
            if (s[i] == '"') { ++i; return true; }
            ++i;
        }
        return false;
    };
    auto skip_balanced = [&](char open_c, char close_c) -> bool {
        if (i >= json_len || s[i] != open_c) return false;
        int depth = 1;
        ++i;
        while (i < json_len && depth > 0) {
            char c = s[i];
            if (c == '"') {
                if (!skip_string()) return false;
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
        return depth == 0;
    };

    while (i < json_len) {
        if (s[i] == '"') {
            int64_t start = i;
            if (!skip_string()) return -1;
            int64_t slen = i - start;
            if (o + slen > out_cap) return -1;
            std::memcpy(out_buf + o, s + start, static_cast<size_t>(slen));
            o += slen;

            bool is_vocab = (slen == 7 && std::memcmp(s + start, "\"vocab\"", 7) == 0);
            bool is_merges = (slen == 8 && std::memcmp(s + start, "\"merges\"", 8) == 0);
            if (is_vocab || is_merges) {
                int64_t save_i = i;
                skip_ws();
                if (i < json_len && s[i] == ':') {
                    ++i;
                    skip_ws();
                    if (is_vocab && i < json_len && s[i] == '{') {
                        if (!skip_balanced('{', '}')) return -1;
                        if (!emit(':') || !emit('{') || !emit('}')) return -1;
                        continue;
                    }
                    if (is_merges && i < json_len && s[i] == '[') {
                        if (!skip_balanced('[', ']')) return -1;
                        if (!emit(':') || !emit('[') || !emit(']')) return -1;
                        continue;
                    }
                }
                i = save_i;
            }
        } else {
            if (!emit(s[i++])) return -1;
        }
    }
    return o;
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
    const char* base = reinterpret_cast<const char*>(json_data);
    const char* end = base + json_len;
    const char* p = base;
    const char* vocab_start = nullptr;
    while (p < end) {
        const char* found = static_cast<const char*>(std::memchr(p, '"', static_cast<size_t>(end - p)));
        if (!found || found + 7 > end) break;
        if (std::memcmp(found, needle, 7) == 0) {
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
    if (!vocab_start) return nullptr;

    int16_t bdec[512];
    build_byte_decoder(bdec);

    auto* v = new FastVocab();
    v->init_tables(static_cast<size_t>(expected_vocab_size > 0 ? expected_vocab_size : 200000));
    v->arena.reserve(static_cast<size_t>(expected_vocab_size > 0 ? expected_vocab_size * 4 : 800000));

    uint8_t tok_buf[4096];
    auto hex_val = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };

    const char* cur = vocab_start;
    int64_t parsed = 0;
    while (cur < end) {
        while (cur < end && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n' || *cur == ',')) ++cur;
        if (cur >= end || *cur == '}') break;
        if (*cur != '"') { delete v; return nullptr; }
        ++cur;
        size_t tlen = 0;
        while (cur < end && *cur != '"') {
            uint32_t cp = 0;
            if (*cur == '\\') {
                ++cur;
                if (cur >= end) { delete v; return nullptr; }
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
                        if (cur + 4 > end) { delete v; return nullptr; }
                        int h0 = hex_val(cur[0]), h1 = hex_val(cur[1]), h2 = hex_val(cur[2]), h3 = hex_val(cur[3]);
                        if (h0 < 0 || h1 < 0 || h2 < 0 || h3 < 0) { delete v; return nullptr; }
                        cp = static_cast<uint32_t>((h0 << 12) | (h1 << 8) | (h2 << 4) | h3);
                        cur += 4;
                        break;
                    }
                    default: delete v; return nullptr;
                }
            } else {
                size_t rel = 0;
                cp = decode_utf8(reinterpret_cast<const uint8_t*>(cur), static_cast<size_t>(end - cur), rel);
                cur += rel;
            }
            if (cp >= 512 || bdec[cp] < 0 || tlen >= sizeof(tok_buf)) {
                delete v;
                return nullptr;
            }
            tok_buf[tlen++] = static_cast<uint8_t>(bdec[cp]);
        }
        if (cur >= end || *cur != '"') { delete v; return nullptr; }
        ++cur;
        while (cur < end && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n')) ++cur;
        if (cur >= end || *cur != ':') { delete v; return nullptr; }
        ++cur;
        while (cur < end && (*cur == ' ' || *cur == '\t' || *cur == '\r' || *cur == '\n')) ++cur;
        if (cur >= end || *cur < '0' || *cur > '9') { delete v; return nullptr; }
        uint32_t tid = 0;
        while (cur < end && *cur >= '0' && *cur <= '9') {
            tid = tid * 10u + static_cast<uint32_t>(*cur - '0');
            ++cur;
        }
        v->insert(tok_buf, tlen, tid);
        ++parsed;
    }

    if (expected_vocab_size > 0 && parsed != expected_vocab_size) {
        delete v;
        return nullptr;
    }
    if (out_vocab_size != nullptr) {
        *out_vocab_size = parsed;
    }

    // Reject if any special token ID collides with a base vocab ID
    for (int64_t i = 0; i < num_special; ++i) {
        uint32_t sid = special_ids[i];
        if (sid < static_cast<uint32_t>(parsed)) {
            // Check exact collision only if sid could be in vocab (usually specials are >= vocab size)
            bool collision = false;
            for (const auto& id : v->short_ids) {
                if (id == sid) { collision = true; break; }
            }
            if (!collision) {
                for (int b = 0; b < 256; ++b) {
                    if (v->single_byte_rank[b] == sid) { collision = true; break; }
                }
            }
            if (!collision) {
                for (const auto& sl : v->long_table) {
                    if (sl.hash != 0 && sl.token_id == sid) { collision = true; break; }
                }
            }
            if (collision) {
                delete v;
                return nullptr;
            }
        }
    }

    v->specials.reserve(static_cast<size_t>(num_special));
    for (int64_t i = 0; i < num_special; ++i) {
        int64_t s = special_offsets[i];
        int64_t e = special_offsets[i + 1];
        v->specials.push_back(SpecialToken{
            std::vector<uint8_t>(special_bytes + s, special_bytes + e),
            special_ids[i]
        });
    }
    v->finalize_specials();
    return v;
}

void fast_vocab_destroy(void* handle) {
    delete static_cast<FastVocab*>(handle);
}

struct PackedOutputHandle {
    std::vector<int32_t> input_ids;
    std::vector<int32_t> id_offsets;
    std::vector<int32_t> seq_lengths;
    std::vector<int32_t> seq_offsets;
    int64_t kept_rows = 0;
};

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
    const auto* vocab = static_cast<const FastVocab*>(vocab_handle);
    int nthreads = num_threads > 1 ? static_cast<int>(num_threads) : 1;
    const int32_t* off32 = static_cast<const int32_t*>(str_offsets);
    const int64_t* off64 = static_cast<const int64_t*>(str_offsets);

    constexpr int64_t CHUNK_ROWS = 128;
    int64_t num_chunks = (num_rows + CHUNK_ROWS - 1) / CHUNK_ROWS;
    struct TokenChunk {
        std::vector<int32_t> tokens;
        std::vector<int32_t> row_offsets;
        std::vector<uint8_t> kept;
    };
    std::vector<TokenChunk> chunks(static_cast<size_t>(num_chunks));
    std::atomic<int64_t> next_chunk{0};

    auto tok_worker = [&]() {
        std::vector<PieceCacheEntry> cache(PIECE_CACHE_SIZE);
        std::memset(cache.data(), 0, cache.size() * sizeof(PieceCacheEntry));
        while (true) {
            int64_t cid = next_chunk.fetch_add(1, std::memory_order_relaxed);
            if (cid >= num_chunks) break;
            int64_t r_start = cid * CHUNK_ROWS;
            int64_t r_end = (r_start + CHUNK_ROWS < num_rows) ? (r_start + CHUNK_ROWS) : num_rows;
            int64_t count = r_end - r_start;
            auto& ch = chunks[static_cast<size_t>(cid)];
            ch.row_offsets.reserve(static_cast<size_t>(count + 1));
            ch.kept.resize(static_cast<size_t>(count), 0);
            ch.tokens.reserve(static_cast<size_t>(count) * 1024);
            ch.row_offsets.push_back(0);
            for (int64_t i = 0; i < count; ++i) {
                int64_t row = r_start + i;
                bool is_valid = true;
                if (null_bitmap != nullptr) {
                    int64_t bit = bitmap_offset + row;
                    is_valid = ((null_bitmap[bit >> 3] >> (bit & 7)) & 1) != 0;
                }
                if (is_valid) {
                    int64_t s = is_large_string ? off64[row] : static_cast<int64_t>(off32[row]);
                    int64_t e = is_large_string ? off64[row + 1] : static_cast<int64_t>(off32[row + 1]);
                    if (e > s) {
                        size_t before = ch.tokens.size();
                        encode_document(*vocab, str_data + s, static_cast<size_t>(e - s), ch.tokens, cache.data());
                        if (eos_token_id >= 0) {
                            ch.tokens.push_back(eos_token_id);
                        }
                        size_t tok_len = ch.tokens.size() - before;
                        if (tok_len > 0) {
                            if (static_cast<int32_t>(tok_len) > seq_length) {
                                ch.tokens.resize(before + static_cast<size_t>(seq_length));
                            }
                            ch.kept[static_cast<size_t>(i)] = 1;
                        }
                    }
                }
                ch.row_offsets.push_back(static_cast<int32_t>(ch.tokens.size()));
            }
        }
    };

    run_parallel(nthreads, tok_worker);

    std::vector<const int32_t*> kept_ptrs;
    std::vector<int32_t> kept_lens;
    kept_ptrs.reserve(static_cast<size_t>(num_rows));
    kept_lens.reserve(static_cast<size_t>(num_rows));
    for (int64_t cid = 0; cid < num_chunks; ++cid) {
        const auto& ch = chunks[static_cast<size_t>(cid)];
        const int32_t* base = ch.tokens.data();
        for (size_t i = 0; i < ch.kept.size(); ++i) {
            if (ch.kept[i]) {
                int32_t s = ch.row_offsets[i];
                int32_t e = ch.row_offsets[i + 1];
                kept_ptrs.push_back(base + s);
                kept_lens.push_back(e - s);
            }
        }
    }

    int64_t total_kept = static_cast<int64_t>(kept_ptrs.size());
    int64_t num_batches = (total_kept + pack_batch_rows - 1) / pack_batch_rows;
    std::vector<PackedBatchResult> packed_batches(static_cast<size_t>(num_batches));

    std::atomic<int64_t> next_batch{0};
    auto pack_worker = [&]() {
        while (true) {
            int64_t bid = next_batch.fetch_add(1, std::memory_order_relaxed);
            if (bid >= num_batches) break;
            int64_t s = bid * pack_batch_rows;
            int64_t e = (s + pack_batch_rows < total_kept) ? (s + pack_batch_rows) : total_kept;
            pack_bfd_batch(
                kept_ptrs.data() + s,
                kept_lens.data() + s,
                static_cast<size_t>(e - s),
                seq_length,
                packed_batches[static_cast<size_t>(bid)]
            );
        }
    };
    run_parallel(nthreads, pack_worker);

    auto* out = new PackedOutputHandle();
    out->kept_rows = total_kept;
    std::vector<int64_t> pack_base(static_cast<size_t>(num_batches + 1), 0);
    std::vector<int64_t> tok_base(static_cast<size_t>(num_batches + 1), 0);
    std::vector<int64_t> seq_base(static_cast<size_t>(num_batches + 1), 0);
    for (int64_t b = 0; b < num_batches; ++b) {
        const auto& pb = packed_batches[static_cast<size_t>(b)];
        int64_t np = static_cast<int64_t>(pb.id_offsets.size()) - 1;
        pack_base[static_cast<size_t>(b + 1)] = pack_base[static_cast<size_t>(b)] + np;
        tok_base[static_cast<size_t>(b + 1)] = tok_base[static_cast<size_t>(b)] + static_cast<int64_t>(pb.input_ids.size());
        seq_base[static_cast<size_t>(b + 1)] = seq_base[static_cast<size_t>(b)] + static_cast<int64_t>(pb.seq_lengths.size());
    }

    int64_t total_packs = pack_base[static_cast<size_t>(num_batches)];
    int64_t total_toks = tok_base[static_cast<size_t>(num_batches)];
    int64_t total_seqs = seq_base[static_cast<size_t>(num_batches)];

    out->input_ids.resize(static_cast<size_t>(total_toks));
    out->id_offsets.resize(static_cast<size_t>(total_packs + 1));
    out->seq_lengths.resize(static_cast<size_t>(total_seqs));
    out->seq_offsets.resize(static_cast<size_t>(total_packs + 1));
    out->id_offsets[0] = 0;
    out->seq_offsets[0] = 0;

    std::atomic<int64_t> next_copy{0};
    auto copy_worker = [&]() {
        while (true) {
            int64_t b = next_copy.fetch_add(1, std::memory_order_relaxed);
            if (b >= num_batches) break;
            const auto& pb = packed_batches[static_cast<size_t>(b)];
            int64_t p0 = pack_base[static_cast<size_t>(b)];
            int64_t t0 = tok_base[static_cast<size_t>(b)];
            int64_t s0 = seq_base[static_cast<size_t>(b)];
            if (!pb.input_ids.empty()) {
                std::memcpy(out->input_ids.data() + t0, pb.input_ids.data(), pb.input_ids.size() * sizeof(int32_t));
            }
            if (!pb.seq_lengths.empty()) {
                std::memcpy(out->seq_lengths.data() + s0, pb.seq_lengths.data(), pb.seq_lengths.size() * sizeof(int32_t));
            }
            size_t np = pb.id_offsets.size() - 1;
            for (size_t i = 1; i <= np; ++i) {
                out->id_offsets[static_cast<size_t>(p0) + i] = static_cast<int32_t>(t0) + pb.id_offsets[i];
                out->seq_offsets[static_cast<size_t>(p0) + i] = static_cast<int32_t>(s0) + pb.seq_offsets[i];
            }
        }
    };
    run_parallel(nthreads, copy_worker);

    return out;
}

void fast_packed_output_info(
    void* handle,
    int64_t* out_kept_rows,
    int64_t* out_num_packs,
    int64_t* out_total_tokens,
    int64_t* out_total_seqs,
    const int32_t** out_input_ids,
    const int32_t** out_id_offsets,
    const int32_t** out_seq_lengths,
    const int32_t** out_seq_offsets
) {
    auto* o = static_cast<PackedOutputHandle*>(handle);
    *out_kept_rows = o->kept_rows;
    *out_num_packs = static_cast<int64_t>(o->id_offsets.size()) - 1;
    *out_total_tokens = static_cast<int64_t>(o->input_ids.size());
    *out_total_seqs = static_cast<int64_t>(o->seq_lengths.size());
    *out_input_ids = o->input_ids.data();
    *out_id_offsets = o->id_offsets.data();
    *out_seq_lengths = o->seq_lengths.data();
    *out_seq_offsets = o->seq_offsets.data();
}

void fast_packed_output_destroy(void* handle) {
    delete static_cast<PackedOutputHandle*>(handle);
}

} // extern "C"
