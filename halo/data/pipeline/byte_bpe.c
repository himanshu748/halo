#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define NONE UINT32_MAX
#define PIECE_CACHE 16384
#define UNICODE_POINTS 0x110000

typedef struct { uint32_t rank, id; } Merge;
typedef struct { uint64_t pair; uint32_t rank1, id; } MergeSlot;
typedef struct { const unsigned char *text; uint32_t size, id; } VocabSlot;
typedef struct { const unsigned char *text; uint32_t size, next; int32_t id; bool complex; } Special;
typedef struct { uint32_t id, prev, next; } Node;
typedef struct { uint32_t rank, left, a, b, merged; } Event;
typedef struct {
    unsigned char bytes[22];
    int32_t ids[8];
    uint8_t length, count;
} Piece;

typedef struct {
    VocabSlot *vocab;
    MergeSlot *merges;
    Special *added;
    size_t vocab_mask, merge_mask;
    uint32_t first_added[256], bytes[256];
    atomic_short unicode[UNICODE_POINTS];
    unsigned char *pieces, *specials;
    bool has_complex;
} Encoder;

typedef struct {
    int32_t *output;
    Node *nodes;
    Event *events;
    size_t length, output_capacity, node_capacity, pending, event_capacity;
    Piece pieces[PIECE_CACHE];
} Scratch;

static size_t table_size(uint32_t count) {
    size_t size = 8;
    while (size / 2 < count) size *= 2;
    return size;
}

static uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
    return x ^ (x >> 31);
}

static uint64_t hash_bytes(const unsigned char *p, size_t n) {
    uint64_t hash = n;
    while (n >= 8) {
        uint64_t part;
        memcpy(&part, p, 8);
        hash = mix(hash ^ part);
        p += 8;
        n -= 8;
    }
    uint64_t tail = 0;
    memcpy(&tail, p, n);
    return mix(hash ^ tail);
}

static VocabSlot *vocab_slot(const Encoder *e, const unsigned char *p, uint32_t n, uint64_t hash) {
    size_t at = hash & e->vocab_mask;
    for (;;) {
        VocabSlot *slot = &e->vocab[at];
        if (!slot->text || (slot->size == n && memcmp(slot->text, p, n) == 0)) return slot;
        at = (at + 1) & e->vocab_mask;
    }
}

static uint64_t pair_key(uint32_t a, uint32_t b) { return ((uint64_t)a << 32) | b; }

static MergeSlot *merge_slot(const Encoder *e, uint64_t pair) {
    size_t at = mix(pair) & e->merge_mask;
    for (;;) {
        MergeSlot *slot = &e->merges[at];
        if (!slot->rank1 || slot->pair == pair) return slot;
        at = (at + 1) & e->merge_mask;
    }
}

static Merge find_merge(const Encoder *e, uint32_t a, uint32_t b) {
    const MergeSlot *slot = merge_slot(e, pair_key(a, b));
    return (Merge){slot->rank1 - 1, slot->id};
}

static void *reserve(void *p, size_t *capacity, size_t n, size_t width) {
    if (n <= *capacity) return p;
    size_t size = *capacity ? *capacity : 64;
    while (size < n) {
        if (size > SIZE_MAX / 2) return NULL;
        size *= 2;
    }
    if (size > SIZE_MAX / width) return NULL;
    void *new_p = realloc(p, size * width);
    if (new_p) *capacity = size;
    return new_p;
}

static bool append(Scratch *s, const void *ids, size_t n) {
    int32_t *output = reserve(s->output, &s->output_capacity, s->length + n, sizeof(*output));
    if (!output) return false;
    s->output = output;
    memcpy(output + s->length, ids, n * sizeof(*output));
    s->length += n;
    return true;
}

static bool event_before(Event a, Event b) {
    return a.rank < b.rank || (a.rank == b.rank && a.left < b.left);
}

static bool queue_pair(const Encoder *e, Scratch *s, uint32_t i) {
    if (i == NONE || s->nodes[i].next == NONE) return true;
    uint32_t a = s->nodes[i].id, b = s->nodes[s->nodes[i].next].id;
    Merge m = find_merge(e, a, b);
    if (m.rank == NONE) return true;
    Event *events = reserve(s->events, &s->event_capacity, s->pending + 1, sizeof(*events));
    if (!events) return false;
    s->events = events;
    Event item = {m.rank, i, a, b, m.id};
    size_t at = s->pending++;
    while (at && event_before(item, events[(at - 1) / 2])) {
        events[at] = events[(at - 1) / 2];
        at = (at - 1) / 2;
    }
    events[at] = item;
    return true;
}

static Event pop_event(Scratch *s) {
    Event *events = s->events, result = events[0], tail = events[--s->pending];
    size_t at = 0;
    while (at * 2 + 1 < s->pending) {
        size_t child = at * 2 + 1;
        if (child + 1 < s->pending && event_before(events[child + 1], events[child])) ++child;
        if (!event_before(events[child], tail)) break;
        events[at] = events[child];
        at = child;
    }
    events[at] = tail;
    return result;
}

static bool encode_long(const Encoder *e, Scratch *s, const unsigned char *text, uint32_t n) {
    Node *nodes = reserve(s->nodes, &s->node_capacity, n, sizeof(*nodes));
    if (!nodes) return false;
    s->nodes = nodes;
    s->pending = 0;
    for (uint32_t i = 0; i < n; ++i)
        nodes[i] = (Node){e->bytes[text[i]], i ? i - 1 : NONE, i + 1 < n ? i + 1 : NONE};
    for (uint32_t i = 0; i + 1 < n; ++i)
        if (!queue_pair(e, s, i)) return false;
    while (s->pending) {
        Event item = pop_event(s);
        Node *left = &nodes[item.left];
        if (left->next == NONE || left->id != item.a || nodes[left->next].id != item.b) continue;
        Node *right = &nodes[left->next];
        left->id = item.merged;
        left->next = right->next;
        right->next = NONE;
        if (left->next != NONE) nodes[left->next].prev = item.left;
        if (!queue_pair(e, s, left->prev) || !queue_pair(e, s, item.left)) return false;
    }
    for (uint32_t i = 0; i != NONE; i = nodes[i].next)
        if (!append(s, &nodes[i].id, 1)) return false;
    return true;
}

static bool encode_uncached(const Encoder *e, Scratch *s, const unsigned char *text, uint32_t n, uint64_t hash) {
    if (e->vocab) {
        const VocabSlot *slot = vocab_slot(e, text, n, hash);
        if (slot->text) return append(s, &slot->id, 1);
    }
    if (n > 64) return encode_long(e, s, text, n);
    uint32_t ids[64];
    Merge edges[63];
    for (uint32_t i = 0; i < n; ++i) ids[i] = e->bytes[text[i]];
    for (uint32_t i = 0; i + 1 < n; ++i) edges[i] = find_merge(e, ids[i], ids[i + 1]);
    for (;;) {
        Merge best = {NONE, 0};
        uint32_t at = 0;
        for (uint32_t i = 0; i + 1 < n; ++i) {
            if (edges[i].rank < best.rank) {
                at = i;
                best = edges[i];
            }
        }
        if (best.rank == NONE) break;
        ids[at] = best.id;
        memmove(ids + at + 1, ids + at + 2, (n - at - 2) * sizeof(*ids));
        --n;
        if (at) edges[at - 1] = find_merge(e, ids[at - 1], ids[at]);
        if (at + 1 < n) {
            edges[at] = find_merge(e, ids[at], ids[at + 1]);
            memmove(edges + at + 1, edges + at + 2, (n - at - 2) * sizeof(*edges));
        }
    }
    return append(s, ids, n);
}

static bool encode_piece(const Encoder *e, Scratch *s, const unsigned char *text, uint32_t n) {
    if (n == 1) return append(s, &e->bytes[*text], 1);
    if (n > sizeof(s->pieces[0].bytes))
        return encode_uncached(e, s, text, n, e->vocab ? hash_bytes(text, n) : 0);
    uint64_t hash = hash_bytes(text, n);
    Piece *entry = &s->pieces[hash & (PIECE_CACHE - 1)];
    if (entry->length == n && memcmp(entry->bytes, text, n) == 0) return append(s, entry->ids, entry->count);
    size_t first = s->length;
    if (!encode_uncached(e, s, text, n, hash)) return false;
    const size_t count = s->length - first;
    if (count <= sizeof(entry->ids) / sizeof(entry->ids[0])) {
        memcpy(entry->bytes, text, n);
        memcpy(entry->ids, s->output + first, count * sizeof(entry->ids[0]));
        entry->length = n;
        entry->count = count;
    }
    return true;
}

static size_t ascii_piece(const unsigned char *p, const unsigned char *end) {
    const unsigned char *start = p;
    if (*p >= '0' && *p <= '9') return 1;
    if (*p == ' ') ++p;
    const unsigned char *letters = p;
    while (p != end && *p >= 'A' && *p <= 'Z') ++p;
    while (p != end && *p >= 'a' && *p <= 'z') ++p;
    return p == letters || (p != end && *p >= 128) ? 0 : (size_t)(p - start);
}

static const unsigned char *find_added(const Encoder *e, const unsigned char *p, const unsigned char *end,
                                       const Special **match, bool complex_only) {
    *match = NULL;
    while (p < end) {
        for (uint32_t i = e->first_added[*p]; i; i = e->added[i - 1].next) {
            const Special *token = &e->added[i - 1];
            if ((!complex_only || token->complex) && (!*match || token->size > (*match)->size) &&
                (size_t)(end - p) >= token->size && memcmp(p, token->text, token->size) == 0) *match = token;
        }
        if (*match) return p;
        ++p;
    }
    return end;
}

enum {
    LETTER = 1, NUMBER = 2, UPPER = 4, TITLE = 8, MODIFIER = 16, OTHER = 32,
    MARK = 64, LOWER = 128, SPACE = 256,
    A_CLASS = UPPER | TITLE | MODIFIER | OTHER | MARK,
    B_CLASS = LOWER | MODIFIER | OTHER | MARK
};

typedef struct { const unsigned char *next; unsigned mask; } Rune;
typedef int (*PropertyMask)(uint32_t);

static Rune rune(Encoder *e, const unsigned char *p, const unsigned char *end, PropertyMask hf_mask) {
    if (p == end) return (Rune){p, 0};
    uint32_t cp = *p++;
    if (cp < 128) {
        unsigned mask = cp >= 'a' && cp <= 'z' ? LETTER | LOWER
            : cp >= 'A' && cp <= 'Z' ? LETTER | UPPER
            : cp >= '0' && cp <= '9' ? NUMBER
            : cp == ' ' || (cp >= '\t' && cp <= '\r') ? SPACE : 0;
        return (Rune){p, mask};
    }
    unsigned rest = cp < 0xe0 ? 1 : cp < 0xf0 ? 2 : 3;
    if (cp < 0xc2 || cp > 0xf4 || (size_t)(end - p) < rest) return (Rune){p, 0};
    cp &= (1u << (6 - rest)) - 1;
    while (rest--) cp = (cp << 6) | (*p++ & 0x3f);
    if (cp >= UNICODE_POINTS || (cp >= 0xd800 && cp <= 0xdfff)) return (Rune){p, 0};
    short entry = atomic_load_explicit(&e->unicode[cp], memory_order_relaxed);
    if (!entry) {
        entry = (short)(hf_mask(cp) + 1);
        atomic_store_explicit(&e->unicode[cp], entry, memory_order_relaxed);
    }
    return (Rune){p, (unsigned)(entry - 1)};
}

static const unsigned char *word(Encoder *e, const unsigned char *p, const unsigned char *end,
                                 PropertyMask hf_mask, bool first) {
    const unsigned char *start = p, *backtrack = NULL;
    Rune ch = rune(e, p, end, hf_mask);
    while (ch.mask & A_CLASS) {
        if (ch.mask & B_CLASS) backtrack = p;
        p = ch.next;
        ch = rune(e, p, end, hf_mask);
    }
    if (first && !(ch.mask & B_CLASS)) {
        if (!backtrack) return NULL;
        p = backtrack;
        ch = rune(e, p, end, hf_mask);
    }
    if (!first && p == start) return NULL;
    while (ch.mask & B_CLASS) {
        p = ch.next;
        ch = rune(e, p, end, hf_mask);
    }
    return p;
}

static bool newline(unsigned char c) { return c == '\r' || c == '\n'; }

static const unsigned char *split_piece(Encoder *e, const unsigned char *p, const unsigned char *end,
                                        PropertyMask hf_mask) {
    const size_t ascii = ascii_piece(p, end);
    if (ascii) return p + ascii;
    const Rune ch = rune(e, p, end, hf_mask);
    const bool prefix = !(ch.mask & (LETTER | NUMBER)) && !newline(*p);
    for (int first = 1; first >= 0; --first) {
        const unsigned char *match;
        if (prefix && (match = word(e, ch.next, end, hf_mask, first))) return match;
        if ((match = word(e, p, end, hf_mask, first))) return match;
    }
    if (ch.mask & NUMBER) return ch.next;
    const unsigned char *q = *p == ' ' ? p + 1 : p;
    const unsigned char *punct = q;
    while (q < end) {
        const Rune part = rune(e, q, end, hf_mask);
        if (part.mask & (SPACE | LETTER | NUMBER)) break;
        q = part.next;
    }
    if (q > punct) {
        while (q < end && (newline(*q) || *q == '/')) ++q;
        return q;
    }
    const unsigned char *last = p, *last_newline = NULL;
    q = p;
    while (q < end) {
        const Rune part = rune(e, q, end, hf_mask);
        if (!(part.mask & SPACE)) break;
        if (newline(*q)) last_newline = part.next;
        last = q;
        q = part.next;
    }
    if (last_newline) return last_newline;
    return q == end || last == p ? q : last;
}

void byte_bpe_destroy(Encoder *e) {
    if (!e) return;
    free(e->vocab);
    free(e->merges);
    free(e->added);
    free(e->pieces);
    free(e->specials);
    free(e);
}

void *byte_bpe_create(
    const char *pieces, const uint32_t *offsets,
    const uint32_t *ids, uint32_t count, const uint32_t *merges, uint32_t merge_count, const uint32_t *bytes,
    const char *specials, const uint32_t *special_offsets, const int32_t *special_ids, const uint8_t *complex,
    uint32_t n_specials, int ignore_merges
) {
    Encoder *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    for (size_t i = 0; i < UNICODE_POINTS; ++i) atomic_init(&e->unicode[i], 0);
    memcpy(e->bytes, bytes, sizeof(e->bytes));
    if (ignore_merges) {
        size_t size = table_size(count);
        e->vocab = calloc(size, sizeof(*e->vocab));
        e->pieces = malloc((size_t)offsets[count] + 1);
        if (!e->vocab || !e->pieces) goto fail;
        e->vocab_mask = size - 1;
        memcpy(e->pieces, pieces, offsets[count]);
        for (uint32_t i = 0; i < count; ++i) {
            const unsigned char *p = e->pieces + offsets[i];
            uint32_t n = offsets[i + 1] - offsets[i];
            *vocab_slot(e, p, n, hash_bytes(p, n)) = (VocabSlot){p, n, ids[i]};
        }
    }
    size_t size = table_size(merge_count);
    e->merges = calloc(size, sizeof(*e->merges));
    if (!e->merges) goto fail;
    e->merge_mask = size - 1;
    for (uint32_t i = 0; i < merge_count; ++i) {
        uint64_t pair = pair_key(merges[(size_t)i * 3], merges[(size_t)i * 3 + 1]);
        *merge_slot(e, pair) = (MergeSlot){pair, i + 1, merges[(size_t)i * 3 + 2]};
    }
    if (n_specials) {
        e->added = calloc(n_specials, sizeof(*e->added));
        e->specials = malloc(special_offsets[n_specials]);
        if (!e->added || !e->specials) goto fail;
        memcpy(e->specials, specials, special_offsets[n_specials]);
        for (uint32_t i = 0; i < n_specials; ++i) {
            const unsigned char *p = e->specials + special_offsets[i];
            uint32_t n = special_offsets[i + 1] - special_offsets[i];
            e->added[i] = (Special){p, n, e->first_added[*p], special_ids[i], complex[i]};
            e->has_complex |= complex[i];
            e->first_added[*p] = i + 1;
        }
    }
    return e;
fail:
    byte_bpe_destroy(e);
    return NULL;
}

void *byte_bpe_scratch(void) { return calloc(1, sizeof(Scratch)); }

void byte_bpe_free_output(void *output) { free(output); }

void *byte_bpe_take_output(Scratch *s) {
    int32_t *output = s->output;
    s->output = NULL;
    s->output_capacity = 0;
    return output;
}

void byte_bpe_free_scratch(Scratch *s) {
    free(s->output);
    free(s->nodes);
    free(s->events);
    free(s);
}

int byte_bpe_encode(Encoder *e, Scratch *s, const unsigned char *text, const int32_t *input_offsets,
                    const uint8_t *validity, uint32_t input_offset, uint32_t rows, int32_t limit, int32_t eos,
                    int (*hf_mask)(uint32_t), int32_t *offsets, uint8_t *fallback) {
    int result = -1;
    s->length = 0;
    offsets[0] = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        offsets[i + 1] = offsets[i];
        const uint32_t j = input_offset + i;
        if (validity && !(validity[j / 8] & (1u << (j % 8)))) continue;
        const int32_t size = input_offsets[j + 1] - input_offsets[j];
        if (size == 0) continue;
        const unsigned char *start = text + input_offsets[j], *end = start + size;
        const Special *match;
        if (e->has_complex && find_added(e, start, end, &match, true) != end) {
            fallback[i] = 1;
            continue;
        }
        const unsigned char *p = start;
        const unsigned char *boundary = find_added(e, p, end, &match, false);
        while (p < end) {
            if (p == boundary) {
                if (!append(s, &match->id, 1)) goto done;
                p += match->size;
                boundary = find_added(e, p, end, &match, false);
            } else {
                const unsigned char *next = split_piece(e, p, boundary, hf_mask);
                if (next <= p || !encode_piece(e, s, p, next - p)) goto done;
                p = next;
            }
            if (limit >= 0 && s->length - offsets[i] >= (size_t)limit) break;
        }
        if (limit >= 0 && s->length - offsets[i] > (size_t)limit) s->length = (size_t)offsets[i] + limit;
        if (eos >= 0 && !append(s, &eos, 1)) goto done;
        if (s->length > INT32_MAX) goto done;
        offsets[i + 1] = (int32_t)s->length;
    }
    result = 0;
done:
    return result;
}
