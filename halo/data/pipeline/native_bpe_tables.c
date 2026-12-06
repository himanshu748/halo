#include <pthread.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { uint32_t start, size, next; char kind; } Node;
typedef struct {
    char *text;
    uint32_t size, pos, used, capacity;
    Node *nodes;
} Json;

static void space(Json *j) {
    while (j->pos < j->size && strchr(" \t\r\n", j->text[j->pos]) && j->text[j->pos]) ++j->pos;
}

static bool take(Json *j, char c) {
    space(j);
    if (j->pos == j->size || j->text[j->pos] != c) return false;
    ++j->pos;
    return true;
}

static unsigned hex4(Json *j) {
    if (j->size - j->pos < 4) return UINT32_MAX;
    unsigned n = 0;
    for (int i = 0; i < 4; ++i) {
        unsigned c = (unsigned char)j->text[j->pos++];
        if (c >= '0' && c <= '9') c -= '0';
        else if ((c | 32) >= 'a' && (c | 32) <= 'f') c = (c | 32) - 'a' + 10;
        else return UINT32_MAX;
        n = (n << 4) | c;
    }
    return n;
}

static unsigned utf8_length(const char *s, unsigned rest) {
    if (!rest) return 0;
    unsigned c = (unsigned char)s[0];
    if (c < 128) return 1;
    unsigned count = c < 0xc2 ? 0 : c < 0xe0 ? 2 : c < 0xf0 ? 3 : c < 0xf5 ? 4 : 0;
    if (!count || count > rest) return 0;
    unsigned trail = (unsigned char)s[1];
    if ((c == 0xe0 && trail < 0xa0) || (c == 0xed && trail >= 0xa0) ||
        (c == 0xf0 && trail < 0x90) || (c == 0xf4 && trail >= 0x90)) return 0;
    for (unsigned k = 1; k < count; ++k)
        if (((unsigned char)s[k] & 0xc0) != 0x80) return 0;
    return count;
}

static bool json_string(Json *j, Node *out) {
    const uint32_t start = j->pos;
    uint32_t dest = start;
    while (j->pos < j->size) {
        unsigned c = (unsigned char)j->text[j->pos++];
        if (c == '"') {
            out->start = start;
            out->size = dest - start;
            return true;
        }
        if (c < 0x20) return false;
        if (c >= 128) {
            unsigned len = utf8_length(j->text + j->pos - 1, j->size - j->pos + 1);
            if (!len) return false;
            memmove(j->text + dest, j->text + j->pos - 1, len);
            dest += len;
            j->pos += len - 1;
            continue;
        }
        if (c != '\\') {
            j->text[dest++] = (char)c;
            continue;
        }
        if (j->pos == j->size) return false;
        c = (unsigned char)j->text[j->pos++];
        if (c != 'u') {
            const char *escapes = "\\\"/bfnrt";
            const char *e = c ? strchr(escapes, (int)c) : NULL;
            if (!e) return false;
            j->text[dest++] = "\\\"/\b\f\n\r\t"[e - escapes];
            continue;
        }
        c = hex4(j);
        if (c >= 0xd800 && c <= 0xdbff) {
            if (j->size - j->pos < 2 || memcmp(j->text + j->pos, "\\u", 2)) return false;
            j->pos += 2;
            unsigned low = hex4(j);
            if (low < 0xdc00 || low > 0xdfff) return false;
            c = 0x10000 + ((c - 0xd800) << 10) + low - 0xdc00;
        }
        if (c > 0x10ffff || (c >= 0xd800 && c <= 0xdfff)) return false;
        if (c < 0x80) j->text[dest++] = (char)c;
        else {
            unsigned tails = c < 0x800 ? 1 : c < 0x10000 ? 2 : 3;
            j->text[dest++] = (char)((0xffU << (7 - tails)) | (c >> (6 * tails)));
            while (tails--) j->text[dest++] = (char)(0x80 | ((c >> (6 * tails)) & 63));
        }
    }
    return false;
}

static bool digits(Json *j) {
    uint32_t start = j->pos;
    while (j->pos < j->size && j->text[j->pos] >= '0' && j->text[j->pos] <= '9') ++j->pos;
    return start != j->pos;
}

static bool number(Json *j) {
    if (j->pos < j->size && j->text[j->pos] == '-') ++j->pos;
    if (j->pos < j->size && j->text[j->pos] == '0') ++j->pos;
    else if (!digits(j)) return false;
    if (j->pos < j->size && j->text[j->pos] == '.') {
        ++j->pos;
        if (!digits(j)) return false;
    }
    if (j->pos < j->size && (j->text[j->pos] == 'e' || j->text[j->pos] == 'E')) {
        ++j->pos;
        if (j->pos < j->size && (j->text[j->pos] == '+' || j->text[j->pos] == '-')) ++j->pos;
        if (!digits(j)) return false;
    }
    return true;
}

static bool value(Json *j, unsigned depth) {
    space(j);
    if (depth >= 64 || j->pos == j->size || j->used >= INT32_MAX) return false;
    if (j->used == j->capacity) {
        uint32_t capacity = j->capacity ? j->capacity * 2 : 256;
        Node *nodes = realloc(j->nodes, sizeof(Node) * capacity);
        if (!nodes) return false;
        j->nodes = nodes;
        j->capacity = capacity;
    }
    const uint32_t index = j->used++;
    Node n = {.start = j->pos, .kind = j->text[j->pos]};
    if (n.kind == '"') {
        ++j->pos;
        if (!json_string(j, &n)) return false;
    } else if (n.kind == '{' || n.kind == '[') {
        ++j->pos;
        const char end = n.kind == '{' ? '}' : ']';
        if (!take(j, end)) {
            do {
                if (n.kind == '{') {
                    space(j);
                    if (j->pos == j->size || j->text[j->pos] != '"' || !value(j, depth + 1) || !take(j, ':'))
                        return false;
                }
                if (!value(j, depth + 1)) return false;
                ++n.size;
            } while (take(j, ','));
            if (!take(j, end)) return false;
        }
    } else {
        const char *literal = n.kind == 'n' ? "null" : n.kind == 't' ? "true" : n.kind == 'f' ? "false" : NULL;
        if (literal) {
            const size_t len = strlen(literal);
            if (j->size - j->pos < len || memcmp(j->text + j->pos, literal, len)) return false;
            j->pos += (uint32_t)len;
        } else {
            if (!number(j)) return false;
            n.kind = '0';
        }
        n.size = j->pos - n.start;
    }
    n.next = j->used;
    j->nodes[index] = n;
    return true;
}

static bool eq(const Json *j, const Node *n, char kind, const char *s) {
    return n && n->kind == kind && n->size == strlen(s) && !memcmp(j->text + n->start, s, n->size);
}

static const Node *field(const Json *j, const Node *n, const char *key) {
    const Node *result = NULL;
    if (n && n->kind == '{') {
        for (const Node *k = n + 1; k < j->nodes + n->next; k = j->nodes + k[1].next) {
            if (eq(j, k, '"', key)) {
                if (result) return NULL;
                result = k + 1;
            }
        }
    }
    return result;
}

static uint32_t integer(const Json *j, const Node *n) {
    if (!n || n->kind != '0' || n->size > 10) return UINT32_MAX;
    uint64_t id = 0;
    for (uint32_t i = 0; i < n->size; ++i) {
        unsigned c = (unsigned char)j->text[n->start + i] - '0';
        if (c > 9) return UINT32_MAX;
        id = id * 10 + c;
    }
    return id < (1U << 31) ? (uint32_t)id : UINT32_MAX;
}

typedef struct {
    char *symbols;
    int32_t *offsets;
    uint32_t *ids, *rules;
    uint32_t symbol_count, rule_count, added_count, unk, vocab_size;
    uint32_t byte_ids[256];
    char safe[128];
} BpeTables;

void bpe_free_tables(BpeTables *t) {
    if (!t) return;
    free(t->symbols);
    free(t->offsets);
    free(t->ids);
    free(t->rules);
    free(t);
}

typedef struct { const Node *token; uint32_t id; } Slot;
typedef struct { const Json *json; Slot *slots; uint32_t mask; } Vocab;

static uint32_t hash(const char *s, uint32_t size, uint32_t h) {
    for (uint32_t i = 0; i < size; ++i) h = (h ^ (unsigned char)s[i]) * 16777619U;
    return h;
}

static Slot *lookup(const Vocab *v, const char *a, uint32_t as, const char *b, uint32_t bs) {
    uint32_t h = hash(b, bs, hash(a, as, 2166136261U));
    for (uint32_t i = (h ^ (h >> 16)) & v->mask; ; i = (i + 1) & v->mask) {
        Slot *s = v->slots + i;
        if (!s->token) return s;
        const char *text = v->json->text + s->token->start;
        if (s->token->size == as + bs && !memcmp(text, a, as) && !memcmp(text + as, b, bs)) return s;
    }
}

static Slot *named(const Vocab *v, const char *name) {
    return lookup(v, name, (uint32_t)strlen(name), "", 0);
}

static bool options(const Json *j, const Node *root, const Node *m, const char *unk) {
    const Node *normalizer = field(j, root, "normalizer");
    const Node *split = field(j, root, "pre_tokenizer");
    const Node *post = field(j, root, "post_processor");
    const Node *single = field(j, post, "single");
    const Node *sequence = single && single->kind == '[' && single->size == 1
        ? field(j, single + 1, "Sequence") : NULL;
    const Node *ignore = field(j, m, "ignore_merges");
    const Node *replace_pattern = field(j, normalizer, "pattern");
    const Node *split_pattern = field(j, split, "pattern");
    return eq(j, field(j, root, "version"), '"', "1.0") &&
        eq(j, field(j, root, "padding"), 'n', "null") &&
        eq(j, field(j, root, "truncation"), 'n', "null") &&
        normalizer && normalizer->size == 3 && eq(j, field(j, normalizer, "type"), '"', "Replace") &&
        replace_pattern && replace_pattern->size == 1 && eq(j, field(j, replace_pattern, "String"), '"', " ") &&
        eq(j, field(j, normalizer, "content"), '"', "▁") &&
        split && split->size == 4 && eq(j, field(j, split, "type"), '"', "Split") &&
        split_pattern && split_pattern->size == 1 && eq(j, field(j, split_pattern, "String"), '"', " ") &&
        eq(j, field(j, split, "behavior"), '"', "MergedWithPrevious") &&
        eq(j, field(j, split, "invert"), 'f', "false") &&
        (eq(j, post, 'n', "null") ||
            (eq(j, field(j, post, "type"), '"', "TemplateProcessing") &&
             sequence && sequence->size == 2 && (single + 1)->size == 1 &&
             eq(j, field(j, sequence, "id"), '"', "A") && integer(j, field(j, sequence, "type_id")) == 0)) &&
        eq(j, field(j, m, "type"), '"', "BPE") && eq(j, field(j, m, "unk_token"), '"', unk) &&
        eq(j, field(j, m, "dropout"), 'n', "null") && eq(j, field(j, m, "continuing_subword_prefix"), 'n', "null") &&
        eq(j, field(j, m, "end_of_word_suffix"), 'n', "null") && eq(j, ignore, 'f', "false") &&
        eq(j, field(j, m, "byte_fallback"), 't', "true") && eq(j, field(j, m, "fuse_unk"), 't', "true");
}

typedef struct {
    const Vocab *vocab;
    const uint32_t *rank_offsets;
    uint32_t begin, end;
    uint32_t *ranks;
    const bool *fallback;
    bool can_split, valid, blocked[128];
} MergeBatch;

static void *merge_batch(void *arg) {
    MergeBatch *batch = arg;
    const Json *j = batch->vocab->json;
    for (uint32_t i = batch->begin; i < batch->end; ++i) {
        const Node *rule = j->nodes + batch->rank_offsets[i];
        if (rule->kind != '[' || rule->size != 2) return NULL;
        const Node *left = rule + 1, *right = rule + 2;
        if (left->kind != '"' || right->kind != '"') return NULL;
        const char *a = j->text + left->start, *b = j->text + right->start;
        Slot *l = lookup(batch->vocab, a, left->size, "", 0);
        Slot *r = lookup(batch->vocab, b, right->size, "", 0);
        Slot *m = lookup(batch->vocab, a, left->size, b, right->size);
        if (!l->token || !r->token || !m->token) return NULL;
        uint32_t *output = batch->ranks + (size_t)i * 3;
        output[0] = l->id; output[1] = r->id; output[2] = m->id;
        if (batch->can_split) {
            if (batch->fallback[l->id] || batch->fallback[r->id] || batch->fallback[m->id]) batch->can_split = false;
            const unsigned char *s = (const unsigned char *)j->text + m->token->start;
            for (uint32_t p = 1; p + 2 < m->token->size; ++p)
                if (s[p - 1] < 128 && s[p] == 0xe2 && s[p + 1] == 0x96 && s[p + 2] == 0x81)
                    batch->blocked[s[p - 1]] = true;
        }
    }
    batch->valid = true;
    return NULL;
}

BpeTables *bpe_parse_tables(const char *source, size_t size, const char *unk, const char *const *specials,
                            uint32_t *special_ids, size_t special_count, size_t workers) {
    if (size >= INT32_MAX) return NULL;
    BpeTables *t = calloc(1, sizeof(*t)), *result = NULL;
    Json j = {.text = malloc(size ? size : 1), .size = (uint32_t)size};
    Vocab vocab = {.json = &j}, added = {.json = &j};
    bool *seen = NULL, *fallback = NULL;
    uint32_t *ranks = NULL;
    if (!t || !j.text) goto cleanup;
    memcpy(j.text, source, size);
    if (!value(&j, 0)) goto cleanup;
    space(&j);
    if (j.pos != j.size) goto cleanup;
    const Node *root = j.nodes, *model = field(&j, root, "model");
    if (!options(&j, root, model, unk)) goto cleanup;
    const Node *words = field(&j, model, "vocab"), *merges = field(&j, model, "merges");
    const Node *extras = field(&j, root, "added_tokens");
    if (!words || words->kind != '{' || !merges || merges->kind != '[' || !extras || extras->kind != '[' ||
        words->size > INT32_MAX - extras->size) goto cleanup;
    uint32_t bound = words->size + extras->size;
    vocab.mask = added.mask = 1;
    while (vocab.mask / 2 < words->size) vocab.mask <<= 1;
    while (added.mask / 2 < extras->size) added.mask <<= 1;
    vocab.slots = calloc(vocab.mask--, sizeof(Slot));
    added.slots = calloc(added.mask--, sizeof(Slot));
    seen = calloc(bound, sizeof(bool));
    fallback = calloc(bound, sizeof(bool));
    t->symbols = malloc(size ? size : 1);
    t->offsets = malloc(sizeof(int32_t) * ((size_t)bound + 1));
    t->ids = malloc(sizeof(uint32_t) * bound);
    t->rules = malloc(sizeof(uint32_t) * (merges->size ? (size_t)merges->size * 3 : 1));
    ranks = malloc(sizeof(uint32_t) * (merges->size ? merges->size : 1));
    if (!vocab.slots || !added.slots || !seen || !fallback || !t->symbols || !t->offsets || !t->ids ||
        !t->rules || !ranks) goto cleanup;
    size_t bytes = 0;
    for (const Node *k = words + 1; k < j.nodes + words->next; k = j.nodes + k[1].next) {
        const uint32_t id = integer(&j, k + 1);
        const char *token = j.text + k->start;
        Slot *s = lookup(&vocab, token, k->size, "", 0);
        if (id >= bound || seen[id] || s->token) goto cleanup;
        seen[id] = true;
        *s = (Slot){k, id};
        if (k->size && utf8_length(token, k->size) == k->size) {
            t->offsets[t->symbol_count] = (int32_t)bytes;
            t->ids[t->symbol_count++] = id;
            memcpy(t->symbols + bytes, token, k->size);
            bytes += k->size;
        }
    }
    Slot *unknown = named(&vocab, unk);
    if (!unknown->token) goto cleanup;
    t->unk = unknown->id;
    fallback[t->unk] = true;
    for (unsigned i = 0; i < 256; ++i) {
        const char hex[] = "0123456789ABCDEF";
        const char key[] = {'<', '0', 'x', hex[i >> 4], hex[i & 15], '>', 0};
        Slot *symbol = named(&vocab, key);
        if (!symbol->token) goto cleanup;
        fallback[t->byte_ids[i] = symbol->id] = true;
    }
    t->vocab_size = words->size;
    for (const Node *a = extras + 1; a < j.nodes + extras->next; a = j.nodes + a->next) {
        const Node *token = field(&j, a, "content"), *special = field(&j, a, "special");
        const uint32_t id = integer(&j, field(&j, a, "id"));
        if (a->size != 7 || !token || token->kind != '"' || !token->size || id >= bound ||
            !eq(&j, field(&j, a, "single_word"), 'f', "false") ||
            !eq(&j, field(&j, a, "lstrip"), 'f', "false") ||
            !eq(&j, field(&j, a, "rstrip"), 'f', "false") ||
            !eq(&j, field(&j, a, "normalized"), 'f', "false") ||
            (!eq(&j, special, 't', "true") && !eq(&j, special, 'f', "false"))) goto cleanup;
        const char *text = j.text + token->start;
        Slot *v = lookup(&vocab, text, token->size, "", 0);
        Slot *s = lookup(&added, text, token->size, "", 0);
        if ((v->token ? v->id != id : seen[id]) || s->token) goto cleanup;
        *s = (Slot){token, id};
        if (!seen[id]) ++t->vocab_size;
        seen[id] = true;
        t->offsets[t->symbol_count] = (int32_t)bytes;
        t->ids[t->symbol_count++] = id;
        memcpy(t->symbols + bytes, text, token->size);
        bytes += token->size;
        ++t->added_count;
    }
    t->offsets[t->symbol_count] = (int32_t)bytes;
    for (size_t i = 0; i < special_count; ++i) {
        Slot *symbol = named(&added, specials[i]);
        if (!symbol->token) goto cleanup;
        special_ids[i] = symbol->id;
    }
    for (const Node *r = merges + 1; r < j.nodes + merges->next; r = j.nodes + r->next)
        ranks[t->rule_count++] = (uint32_t)(r - j.nodes);
    enum { MAX_WORKERS = 4 };
    MergeBatch jobs[MAX_WORKERS];
    pthread_t threads[MAX_WORKERS - 1];
    size_t count = t->rule_count / 4096;
    if (count > workers) count = workers;
    if (count > MAX_WORKERS) count = MAX_WORKERS;
    if (!count) count = 1;
    size_t started = 0;
    for (size_t i = 0; i < count; ++i) {
        jobs[i] = (MergeBatch){
            .vocab = &vocab, .rank_offsets = ranks, .ranks = t->rules,
            .begin = (uint32_t)(t->rule_count * i / count), .end = (uint32_t)(t->rule_count * (i + 1) / count),
            .fallback = fallback, .can_split = named(&vocab, "▁")->token != NULL,
        };
        if (i && pthread_create(&threads[i - 1], NULL, merge_batch, &jobs[i])) break;
        if (i) ++started;
    }
    merge_batch(&jobs[0]);
    for (size_t i = 0; i < started; ++i) pthread_join(threads[i], NULL);
    if (started != count - 1) goto cleanup;
    bool can_split = true, blocked[128] = {false};
    for (size_t i = 0; i < count; ++i) {
        if (!jobs[i].valid) goto cleanup;
        can_split &= jobs[i].can_split;
        for (unsigned c = 1; c < 128; ++c) blocked[c] |= jobs[i].blocked[c];
    }
    if (can_split) {
        unsigned n = 0;
        for (unsigned c = 1; c < 128; ++c)
            if (!blocked[c]) t->safe[n++] = (char)c;
    }
    result = t;
cleanup:
    free(ranks);
    free(fallback);
    free(seen);
    free(added.slots);
    free(vocab.slots);
    free(j.nodes);
    free(j.text);
    if (!result) bpe_free_tables(t);
    return result;
}
