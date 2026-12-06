#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

typedef struct OnigRegex OnigRegex;
typedef struct {
    int allocated, num_regs;
    int *beg, *end;
    void *history;
} OnigRegion;
extern char OnigEncodingUTF8, OnigSyntaxRuby;
int onig_new(OnigRegex **, const unsigned char *, const unsigned char *, unsigned int, void *, void *, void *);
void onig_free(OnigRegex *);
OnigRegion *onig_region_new(void);
void onig_region_free(OnigRegion *, int);
int onig_search(OnigRegex *, const unsigned char *, const unsigned char *, const unsigned char *,
                const unsigned char *, OnigRegion *, unsigned int);

#define NONE UINT32_MAX
#define PIECE_CACHE 16384
#define UNICODE_POINTS 0x110000

typedef struct { uint32_t rank, id; } Merge;
typedef struct { uint64_t pair; uint32_t rank1, id; } MergeSlot;
typedef struct { const unsigned char *text; uint32_t size, id; } VocabSlot;
typedef struct { const unsigned char *text; uint32_t size, next; } Special;
typedef struct { uint32_t id, prev, next; } Node;
typedef struct { uint32_t rank, left, a, b, merged; } Event;
typedef struct {
    unsigned char bytes[22];
    int32_t ids[8];
    uint8_t length, count;
} Piece;

typedef struct {
    OnigRegex *split, **properties;
    uint32_t n_properties;
    VocabSlot *vocab;
    MergeSlot *merges;
    Special *added;
    size_t vocab_mask, merge_mask;
    uint32_t first_added[256], bytes[256];
    atomic_schar unicode[UNICODE_POINTS];
    unsigned char *pieces, *specials;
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

static bool compatible(Encoder *e, const unsigned char *p, const unsigned char *end,
                       int (*hf_mask)(uint32_t), OnigRegion *region) {
    while (p < end) {
        for (uint32_t i = e->first_added[*p]; i; i = e->added[i - 1].next) {
            const Special *token = &e->added[i - 1];
            if ((size_t)(end - p) >= token->size && memcmp(p, token->text, token->size) == 0) return false;
        }
        uint32_t cp = *p;
        if (cp < 128) { ++p; continue; }
        const unsigned char *start = p++;
        unsigned length = cp < 0xe0 ? 2 : cp < 0xf0 ? 3 : 4;
        if (cp < 0xc2 || cp > 0xf4 || (size_t)(end - start) < length) return false;
        cp &= (1u << (7 - length)) - 1;
        for (unsigned i = 1; i < length; ++i) {
            if ((*p & 0xc0) != 0x80) return false;
            cp = (cp << 6) | (*p++ & 0x3f);
        }
        if (cp >= UNICODE_POINTS) return false;
        signed char status = atomic_load_explicit(&e->unicode[cp], memory_order_relaxed);
        if (!status) {
            int expected = hf_mask(cp), actual = 0;
            for (uint32_t i = 0; i < e->n_properties; ++i)
                if (onig_search(e->properties[i], start, p, start, p, region, 0) >= 0) actual |= 1 << i;
            status = expected == actual ? 1 : -1;
            atomic_store_explicit(&e->unicode[cp], status, memory_order_relaxed);
        }
        if (status < 0) return false;
    }
    return true;
}

static bool compile_regex(OnigRegex **regex, const char *pattern) {
    const unsigned char *p = (const unsigned char *)pattern;
    return onig_new(regex, p, p + strlen(pattern), 0, &OnigEncodingUTF8, &OnigSyntaxRuby, NULL) == 0;
}

void byte_bpe_destroy(Encoder *e) {
    if (!e) return;
    if (e->split) onig_free(e->split);
    for (uint32_t i = 0; i < e->n_properties; ++i) onig_free(e->properties[i]);
    free(e->properties);
    free(e->vocab);
    free(e->merges);
    free(e->added);
    free(e->pieces);
    free(e->specials);
    free(e);
}

void *byte_bpe_create(
    const char *regex, const char *probes, uint32_t probe_count, const char *pieces, const uint32_t *offsets,
    const uint32_t *ids, uint32_t count, const uint32_t *merges, uint32_t merge_count, const uint32_t *bytes,
    const char *specials, const uint32_t *special_offsets, uint32_t n_specials, int ignore_merges
) {
    Encoder *e = calloc(1, sizeof(*e));
    if (!e) return NULL;
    for (size_t i = 0; i < UNICODE_POINTS; ++i) atomic_init(&e->unicode[i], 0);
    if (!compile_regex(&e->split, regex)) goto fail;
    e->properties = calloc(probe_count, sizeof(*e->properties));
    if (!e->properties && probe_count) goto fail;
    for (uint32_t i = 0; i < probe_count; ++i) {
        if (!compile_regex(&e->properties[i], probes)) goto fail;
        ++e->n_properties;
        probes += strlen(probes) + 1;
    }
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
            e->added[i] = (Special){p, n, e->first_added[*p]};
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
    OnigRegion *region = onig_region_new();
    if (!region) return -1;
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
        if (!compatible(e, start, end, hf_mask, region)) {
            fallback[i] = 1;
            continue;
        }
        const unsigned char *p = start;
        while (p < end) {
            const size_t length = ascii_piece(p, end);
            if (length) {
                if (!encode_piece(e, s, p, length)) goto done;
                p += length;
            } else {
                const int match = onig_search(e->split, start, end, p, end, region, 0);
                if (match == -1) {
                    if (!encode_piece(e, s, p, end - p)) goto done;
                    break;
                }
                if (match < 0 || match < p - start || region->end[0] <= match) goto done;
                if (start + match > p && !encode_piece(e, s, p, start + match - p)) goto done;
                if (!encode_piece(e, s, start + match, region->end[0] - match)) goto done;
                p = start + region->end[0];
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
    onig_region_free(region, 1);
    return result;
}
