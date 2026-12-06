/* A ByteLevel BPE encoder for Arrow UTF-8 columns. */
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "bpe_categories.h"

#define NONE UINT32_MAX

typedef struct { const char *s; size_t n; } Slice;
typedef struct { Slice text; uint32_t next, children; char kind; } Json;
typedef struct { const char *at, *end; Json *nodes; uint32_t n, cap; } Parser;
typedef struct { uint64_t hash; uint32_t at, len, id; } Vocab;
typedef struct { uint64_t pair; uint32_t rank, id; } Merge;
typedef struct { uint32_t edge, id; } Trie;
typedef struct { uint32_t next, node; uint8_t byte; } Edge;
typedef enum { O200K = 1, LLAMA3, CL100K } Pattern;
typedef struct {
    char *bytes;
    size_t bytes_used, bytes_cap;
    Vocab *vocab;
    Merge *merges;
    size_t vocab_mask, merge_mask;
    uint32_t symbols[256], vocab_size, length;
    Trie *trie;
    Edge *edges;
    uint32_t trie_used, edges_used, trie_cap, edges_cap;
    unsigned leading_count;
    uint8_t first_leading;
    bool leading[256], pairs[65536], single[256], ignore_merges;
    Pattern pattern;
} Bpe;

static bool equal(Slice a, const char *b) {
    return a.n == strlen(b) && !memcmp(a.s, b, a.n);
}

static bool grow(void *p, size_t *cap, size_t need, size_t width) {
    if (need <= *cap) return true;
    size_t target = *cap ? *cap : 32;
    while (target < need) {
        if (target > SIZE_MAX / 2) return false;
        target *= 2;
    }
    if (target > SIZE_MAX / width) return false;
    void *old;
    memcpy(&old, p, sizeof(old));
    void *next = realloc(old, target * width);
    if (!next) return false;
    memcpy(p, &next, sizeof(next));
    *cap = target;
    return true;
}

static bool grow32(void *p, uint32_t *cap, uint32_t need, size_t width) {
    size_t size = *cap;
    if (need > UINT32_MAX / 2 || !grow(p, &size, need, width)) return false;
    *cap = (uint32_t)size;
    return true;
}

static void whitespace(Parser *p) {
    while (p->at < p->end && (*p->at == ' ' || *p->at == '\n' || *p->at == '\r' || *p->at == '\t')) p->at++;
}

static bool json_node(Parser *p, unsigned depth) {
    whitespace(p);
    if (p->at == p->end || depth > 64 || !grow32(&p->nodes, &p->cap, p->n + 1, sizeof(Json))) return false;
    uint32_t id = p->n++;
    char kind = *p->at++;
    const char *start = p->at;
    uint32_t children = 0;
    if (kind == '{' || kind == '[') {
        char end = kind == '{' ? '}' : ']';
        whitespace(p);
        while (p->at < p->end && *p->at != end) {
            if (kind == '{') {
                if (*p->at != '"' || !json_node(p, depth + 1)) return false;
                whitespace(p);
                if (p->at == p->end || *p->at++ != ':') return false;
            }
            if (!json_node(p, depth + 1)) return false;
            children++;
            whitespace(p);
            if (p->at == p->end || *p->at != ',') break;
            p->at++;
            whitespace(p);
            if (p->at == p->end || *p->at == end) return false;
        }
        if (p->at == p->end || *p->at++ != end) return false;
    } else if (kind == '"') {
        while (p->at < p->end && *p->at != '"') {
            if ((unsigned char)*p->at < 32) return false;
            if (*p->at++ == '\\') {
                if (p->at == p->end) return false;
                p->at++;
            }
        }
        if (p->at == p->end) return false;
        p->at++;
    } else {
        start--;
        while (p->at < p->end && !strchr(",]} \t\r\n", *p->at)) p->at++;
        Slice atom = {start, (size_t)(p->at - start)};
        if (equal(atom, "null")) kind = 'n';
        else if (equal(atom, "true")) kind = 't';
        else if (equal(atom, "false")) kind = 'f';
        else {
            for (const char *q = start; q < p->at; q++) {
                if (*q < '0' || *q > '9') return false;
            }
            kind = 'i';
        }
    }
    p->nodes[id] = (Json){{start, (size_t)(p->at - start - (kind == '"'))}, p->n - id, children, kind};
    return true;
}

static const Json absent = {{NULL, 0}, 0, 0, 0};

static const Json *field(const Json *t, const char *key) {
    if (t->kind != '{') return &absent;
    const Json *at = t + 1;
    for (uint32_t i = 0; i < t->children; i++) {
        const Json *val = at + 1;
        if (equal(at->text, key)) return val;
        at = val + val->next;
    }
    return &absent;
}

static uint32_t utf8(const char **p) {
    const uint8_t *s = (const uint8_t *)*p;
    uint32_t c = *s++;
    if (c >= 0x80) {
        unsigned n = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        c &= 0x7f >> (n + 1);
        while (n--) c = (c << 6) | (*s++ & 63);
    }
    *p = (const char *)s;
    return c;
}

static bool hex4(const char **at, const char *end, uint32_t *value) {
    if (end - *at < 4) return false;
    *value = 0;
    for (unsigned i = 0; i < 4; i++) {
        unsigned c = (unsigned char)*(*at)++;
        unsigned digit = c >= '0' && c <= '9' ? c - '0' : (c | 32) - 'a' + 10;
        if (digit > 15 || (digit < 10 && !(c >= '0' && c <= '9'))) return false;
        *value = *value * 16 + digit;
    }
    return true;
}

static bool decode(Slice in, char *out, const int16_t *alphabet, size_t *len) {
    const char *at = in.s, *end = at + in.n;
    char *write = out;
    while (at < end) {
        const char *start = at;
        unsigned first = (unsigned char)*at;
        unsigned width = first < 128 ? 1 : first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
        if (end - at < width || (first >= 128 && (first < 0xc2 || first > 0xf4))) return false;
        for (unsigned i = 1; i < width; i++)
            if (((unsigned char)at[i] & 0xc0) != 0x80) return false;
        uint32_t c = utf8(&at);
        if ((width == 3 && c < 0x800) || (width == 4 && c < 0x10000)) return false;
        if (c == '\\') {
            if (at == end) return false;
            switch (*at++) {
            case '"': c = '"'; break;
            case '\\': c = '\\'; break;
            case '/': c = '/'; break;
            case 'b': c = '\b'; break;
            case 'f': c = '\f'; break;
            case 'n': c = '\n'; break;
            case 'r': c = '\r'; break;
            case 't': c = '\t'; break;
            case 'u':
                if (!hex4(&at, end, &c)) return false;
                if (c >= 0xd800 && c <= 0xdbff) {
                    uint32_t low;
                    if (end - at < 2 || at[0] != '\\' || at[1] != 'u') return false;
                    at += 2;
                    if (!hex4(&at, end, &low) || low < 0xdc00 || low > 0xdfff) return false;
                    c = ((c - 0xd800) << 10) + low - 0xdc00 + 0x10000;
                }
                break;
            default: return false;
            }
        }
        if (c > 0x10ffff || (c >= 0xd800 && c <= 0xdfff)) return false;
        if (alphabet) {
            if (c >= 324 || alphabet[c] < 0) return false;
            *write++ = (char)alphabet[c];
        } else if (*start != '\\') {
            memcpy(write, start, width);
            write += width;
        } else if (c < 0x80) {
            *write++ = (char)c;
        } else if (c < 0x800) {
            *write++ = (char)(0xc0 | (c >> 6));
            *write++ = (char)(0x80 | (c & 63));
        } else {
            if (c >= 0x10000) {
                *write++ = (char)(0xf0 | (c >> 18));
                *write++ = (char)(0x80 | ((c >> 12) & 63));
            } else {
                *write++ = (char)(0xe0 | (c >> 12));
            }
            *write++ = (char)(0x80 | ((c >> 6) & 63));
            *write++ = (char)(0x80 | (c & 63));
        }
    }
    *len = (size_t)(write - out);
    return true;
}

static bool integer(const Json *t, uint32_t *out) {
    if (t->kind != 'i' || t->text.n > 10) return false;
    uint64_t v = 0;
    for (size_t i = 0; i < t->text.n; i++) v = 10 * v + (unsigned)(t->text.s[i] - '0');
    if (v > INT32_MAX) return false;
    *out = (uint32_t)v;
    return true;
}

static bool string_is(const Json *t, const char *s) {
    return t->kind == '"' && equal(t->text, s);
}

static bool nullish(const Json *t) { return t->kind == 'n' || !t->kind; }
static bool falseish(const Json *t) { return t->kind == 'f' || nullish(t); }

static bool preserves_ids(const Json *post) {
    if (nullish(post) || string_is(field(post, "type"), "ByteLevel") ||
        string_is(field(post, "type"), "RobertaProcessing") || string_is(field(post, "type"), "BertProcessing"))
        return true;
    if (!string_is(field(post, "type"), "TemplateProcessing")) return false;
    const Json *single = field(post, "single");
    if (single->kind != '[') return false;
    unsigned count = 0;
    for (const Json *at = single + 1, *end = single + single->next; at < end; at += at->next) {
        const Json *sequence = field(at, "Sequence");
        if (sequence->kind == '{' && string_is(field(sequence, "id"), "A")) count++;
        else if (field(at, "SpecialToken")->kind != '{') return false;
    }
    return count == 1;
}

static Pattern pattern(const Json *root) {
    const Json *pre = field(root, "pre_tokenizer");
    const Json *seq = field(pre, "pretokenizers");
    if (!string_is(field(pre, "type"), "Sequence") || seq->kind != '[' || seq->children != 2) return 0;
    const Json *split = seq + 1, *byte = split + split->next;
    if (!string_is(field(split, "type"), "Split") || !string_is(field(split, "behavior"), "Isolated") ||
        field(split, "invert")->kind != 'f' || !string_is(field(byte, "type"), "ByteLevel") ||
        field(byte, "add_prefix_space")->kind != 'f' || field(byte, "use_regex")->kind != 'f') return 0;
    const Json *regex = field(field(split, "pattern"), "Regex");
    char raw[1024];
    size_t n;
    if (regex->kind != '"' || regex->text.n >= sizeof(raw) || !decode(regex->text, raw, NULL, &n)) return 0;
    Slice re = {raw, n};
    if (equal(re,
        "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+"
        "(?i:'s|'t|'re|'ve|'m|'ll|'d)?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+"
        "[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?|\\p{N}{1,3}|"
        " ?[^\\s\\p{L}\\p{N}]+[\\r\\n/]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")) return O200K;
    if (equal(re, "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\\r\\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}|"
                  " ?[^\\s\\p{L}\\p{N}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+")) return LLAMA3;
    if (equal(re, "'(?i:[sdmt]|ll|ve|re)|[^\\r\\n\\p{L}\\p{N}]?+\\p{L}++|\\p{N}{1,3}+|"
                  " ?[^\\s\\p{L}\\p{N}]++[\\r\\n]*+|\\s++$|\\s*[\\r\\n]|\\s+(?!\\S)|\\s")) return CL100K;
    return 0;
}

static uint64_t hash_bytes(const char *s, size_t n) {
    uint64_t hash = 0xcbf29ce484222325ULL;
    for (size_t i = 0; i < n; i++) hash = (hash ^ (uint8_t)s[i]) * 0x100000001b3ULL;
    return hash;
}

static Vocab *vocab_slot(const Bpe *b, const char *s, size_t n) {
    uint64_t hash = hash_bytes(s, n);
    size_t pos = hash & b->vocab_mask;
    while (b->vocab[pos].len && (b->vocab[pos].hash != hash || b->vocab[pos].len != n ||
           memcmp(b->bytes + b->vocab[pos].at, s, n))) pos = (pos + 1) & b->vocab_mask;
    return &b->vocab[pos];
}

static Merge *merge_slot(const Bpe *b, uint32_t left, uint32_t right) {
    uint64_t key = ((uint64_t)left << 32) | right;
    uint64_t hash = (key ^ (key >> 33)) * 0xff51afd7ed558ccdULL;
    size_t pos = (hash ^ (hash >> 33)) & b->merge_mask;
    while (b->merges[pos].rank && b->merges[pos].pair != key) pos = (pos + 1) & b->merge_mask;
    return &b->merges[pos];
}

static size_t table_size(uint32_t n) {
    size_t size = 8;
    while (size < (size_t)n * 2) size *= 2;
    return size;
}

static bool load_vocab(Bpe *b, const Json *vocab, const int16_t *alphabet) {
    if (vocab->kind != '{' || !vocab->children) return false;
    b->vocab_mask = table_size(vocab->children) - 1;
    b->vocab = calloc(b->vocab_mask + 1, sizeof(Vocab));
    if (!b->vocab) return false;
    b->length = b->vocab_size = vocab->children;
    for (const Json *at = vocab + 1, *end = vocab + vocab->next; at < end; at += 2) {
        uint32_t id;
        size_t n;
        if (!integer(at + 1, &id) || at->text.n > UINT32_MAX - b->bytes_used ||
            !grow(&b->bytes, &b->bytes_cap, b->bytes_used + at->text.n, 1) || !at->text.n) return false;
        char *raw = b->bytes + b->bytes_used;
        if (!decode(at->text, raw, alphabet, &n) || !n) return false;
        Vocab *slot = vocab_slot(b, raw, n);
        if (slot->len) return false;
        *slot = (Vocab){hash_bytes(raw, n), (uint32_t)b->bytes_used, (uint32_t)n, id};
        b->bytes_used += n;
    }
    for (unsigned i = 0; i < 256; i++) {
        char c = (char)i;
        const Vocab *slot = vocab_slot(b, &c, 1);
        if (!slot->len) return false;
        b->symbols[i] = slot->id;
    }
    return true;
}

static bool load_merges(Bpe *b, const Json *merges, const int16_t *alphabet) {
    if (merges->kind != '[') return false;
    b->merge_mask = table_size(merges->children) - 1;
    b->merges = calloc(b->merge_mask + 1, sizeof(Merge));
    if (!b->merges) return false;
    char *raw = NULL;
    size_t cap = 0;
    bool ok = true;
    uint32_t rank = 0;
    for (const Json *at = merges + 1, *end = merges + merges->next; at < end; at += at->next) {
        Slice a, c;
        if (at->kind == '"' && memchr(at->text.s, ' ', at->text.n)) {
            const char *space = memchr(at->text.s, ' ', at->text.n);
            a = (Slice){at->text.s, (size_t)(space - at->text.s)};
            c = (Slice){space + 1, at->text.n - a.n - 1};
        } else if (at->kind == '[' && at->children == 2 && at[1].kind == '"' && at[2].kind == '"') {
            a = at[1].text;
            c = at[2].text;
        } else { ok = false; break; }
        size_t na, nc;
        if (!a.n || !c.n || !grow(&raw, &cap, a.n + c.n, 1) ||
            !decode(a, raw, alphabet, &na) || !decode(c, raw + na, alphabet, &nc) || !na || !nc) {
            ok = false;
            break;
        }
        const Vocab *left = vocab_slot(b, raw, na), *right = vocab_slot(b, raw + na, nc);
        const Vocab *both = vocab_slot(b, raw, na + nc);
        if (!left->len || !right->len || !both->len) { ok = false; break; }
        Merge *slot = merge_slot(b, left->id, right->id);
        *slot = (Merge){((uint64_t)left->id << 32) | right->id, ++rank, both->id};
    }
    free(raw);
    return ok;
}

static uint32_t trie_child(const Bpe *b, uint32_t parent, uint8_t byte) {
    for (uint32_t e = b->trie[parent].edge; e; e = b->edges[e].next)
        if (b->edges[e].byte == byte) return b->edges[e].node;
    return 0;
}

static bool load_added(Bpe *b, const Json *added) {
    if (added->kind != '[' || !grow32(&b->trie, &b->trie_cap, 1, sizeof(Trie))) return false;
    b->trie[b->trie_used++] = (Trie){0, NONE};
    b->edges_used = 1;
    char *raw = NULL;
    size_t cap = 0;
    bool ok = true;
    for (const Json *at = added + 1, *end = added + added->next; at < end; at += at->next) {
        const Json *content = field(at, "content");
        size_t n;
        uint32_t id;
        if (content->kind != '"' || !content->text.n || !integer(field(at, "id"), &id) ||
            field(at, "lstrip")->kind != 'f' || field(at, "rstrip")->kind != 'f' ||
            field(at, "single_word")->kind != 'f' || field(at, "normalized")->kind != 'f' ||
            !grow(&raw, &cap, content->text.n, 1) || !decode(content->text, raw, NULL, &n)) {
            ok = false;
            break;
        }
        uint8_t first = (uint8_t)raw[0];
        if (!b->leading[first]) {
            b->leading_count++;
            b->first_leading = first;
        }
        b->leading[first] = true;
        if (n == 1) b->single[first] = true;
        else b->pairs[(unsigned)first * 256 + (uint8_t)raw[1]] = true;
        uint32_t node = 0;
        for (size_t i = 0; i < n; i++) {
            uint8_t byte = (uint8_t)raw[i];
            uint32_t child = trie_child(b, node, byte);
            if (!child) {
                if (!grow32(&b->trie, &b->trie_cap, b->trie_used + 1, sizeof(Trie)) ||
                    !grow32(&b->edges, &b->edges_cap, b->edges_used + 1, sizeof(Edge))) {
                    ok = false;
                    break;
                }
                child = b->trie_used++;
                b->trie[child] = (Trie){0, NONE};
                b->edges[b->edges_used] = (Edge){b->trie[node].edge, child, byte};
                b->trie[node].edge = b->edges_used++;
            }
            node = child;
        }
        if (!ok || b->trie[node].id != NONE) { ok = false; break; }
        b->trie[node].id = id;
        const Vocab *base = vocab_slot(b, raw, n);
        /* Added tokens that shadow model tokens need the same ID. */
        if (base->len && base->id != id) { ok = false; break; }
        if (id >= b->vocab_size) b->length++;
    }
    free(raw);
    return ok;
}

void bpe_free(Bpe *b) {
    if (!b) return;
    free(b->bytes);
    free(b->vocab);
    free(b->merges);
    free(b->trie);
    free(b->edges);
    free(b);
}

Bpe *bpe_load_from_json(const char *json, size_t len) {
    Parser p = {json, json + len, NULL, 0, 0};
    Bpe *b = NULL;
    if (!json_node(&p, 0)) goto done;
    whitespace(&p);
    if (p.at != p.end) goto done;
    const Json *root = p.nodes, *model = field(root, "model");
    Pattern re = pattern(root);
    if (!re || !string_is(field(model, "type"), "BPE") || !nullish(field(root, "normalizer")) ||
        !preserves_ids(field(root, "post_processor")) ||
        !nullish(field(root, "truncation")) || !nullish(field(root, "padding")) ||
        !nullish(field(model, "dropout")) || !nullish(field(model, "unk_token")) ||
        !nullish(field(model, "continuing_subword_prefix")) || !nullish(field(model, "end_of_word_suffix")) ||
        !falseish(field(model, "byte_fallback"))) goto done;
    const Json *ignore = field(model, "ignore_merges");
    if (ignore->kind != 't' && !falseish(ignore)) goto done;
    int16_t alphabet[324];
    for (unsigned i = 0; i < 324; i++) alphabet[i] = -1;
    unsigned extra = 256;
    for (unsigned i = 0; i < 256; i++) {
        bool direct = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
        alphabet[direct ? i : extra++] = (int16_t)i;
    }
    b = calloc(1, sizeof(Bpe));
    if (!b) goto done;
    b->pattern = re;
    b->ignore_merges = ignore->kind == 't';
    if (!load_vocab(b, field(model, "vocab"), alphabet) ||
        !load_merges(b, field(model, "merges"), alphabet) ||
        !load_added(b, field(root, "added_tokens"))) {
        bpe_free(b);
        b = NULL;
    }
done:
    free(p.nodes);
    return b;
}

uint32_t bpe_vocab_size(const Bpe *b) { return b->vocab_size; }
uint32_t bpe_length(const Bpe *b) { return b->length; }

int32_t bpe_token_id(const Bpe *b, const char *s, size_t n, bool added_only) {
    uint32_t node = 0;
    for (size_t i = 0; i < n; i++) {
        node = trie_child(b, node, (uint8_t)s[i]);
        if (!node) break;
    }
    if (node && b->trie[node].id != NONE) return (int32_t)b->trie[node].id;
    /* Tokenizer metadata uses the model's JSON spelling, not raw bytes. */
    if (added_only || !n) return -1;
    int16_t alphabet[324];
    for (unsigned i = 0; i < 324; i++) alphabet[i] = -1;
    unsigned extra = 256;
    for (unsigned i = 0; i < 256; i++) {
        bool direct = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
        alphabet[direct ? i : extra++] = (int16_t)i;
    }
    char *raw = malloc(n);
    if (!raw) return -1;
    const char *at = s;
    size_t len = 0;
    while (at < s + n) {
        uint32_t c = utf8(&at);
        if (c >= 324 || alphabet[c] < 0) { free(raw); return -1; }
        raw[len++] = (char)alphabet[c];
    }
    const Vocab *slot = vocab_slot(b, raw, len);
    int32_t id = slot->len ? (int32_t)slot->id : -1;
    free(raw);
    return id;
}

enum { UPPER = 1, LOWER = 2, LETTER = 4, NUMBER = 8, SPACE = 16 };

static unsigned category(const char *at, const char **next) {
    uint8_t byte = (uint8_t)*at;
    if (byte < 128) {
        *next = at + 1;
        return category_ascii[byte];
    }
    uint32_t c = utf8(&at);
    *next = at;
    return category_data[category_pages[c >> 8]][c & 255];
}

static bool newline(char c) { return c == '\r' || c == '\n'; }

static const char *contraction(const char *at, const char *end) {
    if (at == end || *at != '\'' || ++at == end) return NULL;
    unsigned c = *at | 32;
    if (c == 's' || c == 't' || c == 'm' || c == 'd') return at + 1;
    if (end - at >= 2 && (uint8_t)at[0] == 0xc5 && (uint8_t)at[1] == 0xbf) return at + 2;
    if (end - at < 2) return NULL;
    unsigned next = at[1] | 32;
    return ((c == 'r' || c == 'v') && next == 'e') || (c == 'l' && next == 'l') ? at + 2 : NULL;
}

static const char *letters(Pattern re, const char *at, const char *end, bool first) {
    const char *start = at, *next;
    if (re != O200K) {
        while (at < end && (category(at, &next) & LETTER)) at = next;
        return at == start ? NULL : at;
    }
    const char *backtrack = NULL;
    while (at < end) {
        unsigned cat = category(at, &next);
        if (!(cat & UPPER)) break;
        if (cat & LOWER) backtrack = at;
        at = next;
    }
    if (!first && at == start) return NULL;
    if (first && (at == end || !(category(at, &next) & LOWER))) {
        if (!backtrack) return NULL;
        at = backtrack;
    }
    while (at < end && (category(at, &next) & LOWER)) at = next;
    const char *suffix = contraction(at, end);
    return suffix ? suffix : at;
}

static const char *split_at(Pattern re, const char *at, const char *end) {
    if (re != O200K) {
        const char *suffix = contraction(at, end);
        if (suffix) return suffix;
    }
    const char *next, *match;
    unsigned cat = category(at, &next);
    bool prefix = !(cat & (LETTER | NUMBER)) && !newline(*at);
    unsigned branches = re == O200K ? 2 : 1;
    for (unsigned i = 0; i < branches; i++) {
        if (prefix && (match = letters(re, next, end, i == 0))) return match;
        if ((re != CL100K || !prefix) && (match = letters(re, at, end, i == 0))) return match;
    }
    if (cat & NUMBER) {
        at = next;
        for (unsigned i = 1; i < 3 && at < end && (category(at, &next) & NUMBER); i++) at = next;
        return at;
    }
    const char *punct = *at == ' ' ? at + 1 : at;
    const char *start = punct;
    while (punct < end && !(category(punct, &next) & (SPACE | LETTER | NUMBER))) punct = next;
    if (punct != start) {
        while (punct < end && (newline(*punct) || (re == O200K && *punct == '/'))) punct++;
        return punct;
    }
    if (cat & SPACE) {
        const char *last_nl = NULL, *last = at, *ws = at;
        while (ws < end && (category(ws, &next) & SPACE)) {
            if (newline(*ws)) last_nl = next;
            last = ws;
            ws = next;
        }
        if (re == CL100K && ws == end) return ws;
        if (last_nl) return last_nl;
        if (ws == end) return ws;
        return last == at ? ws : last;
    }
    return NULL;
}

typedef struct {
    int32_t *ids, *offsets;
    int8_t *mask;
    size_t count, cap;
    uint32_t rows;
    bool ok;
} Block;

typedef struct {
    const void *offsets;
    const char *data;
    const uint8_t *validity;
    int64_t offset, rows;
    int32_t large;
} Input;

typedef struct {
    Block *blocks;
    size_t count;
} Output;

static bool push(Block *block, uint32_t id, size_t limit) {
    if (block->count >= limit) return true;
    if (!grow(&block->ids, &block->cap, block->count + 1, sizeof(*block->ids))) return false;
    block->ids[block->count++] = (int32_t)id;
    return true;
}

static bool encode_piece(const Bpe *b, const char *s, size_t len, Block *block, size_t limit) {
    if (block->count >= limit || !len) return true;
    if (b->ignore_merges) {
        const Vocab *whole = vocab_slot(b, s, len);
        if (whole->len) return push(block, whole->id, limit);
    }
    if (len == 1) return push(block, b->symbols[(uint8_t)*s], limit);
    /* The fallback bounds quadratic work for unusually long single pre-tokens. */
    uint32_t ids[1024];
    if (len > sizeof(ids) / sizeof(*ids)) return false;
    for (size_t i = 0; i < len; i++) ids[i] = b->symbols[(uint8_t)s[i]];
    while (len > 1) {
        uint32_t rank = NONE, id = NONE;
        size_t best = 0;
        for (size_t i = 0; i < len - 1; i++) {
            const Merge *merge = merge_slot(b, ids[i], ids[i + 1]);
            if (merge->rank && merge->rank < rank) {
                rank = merge->rank;
                id = merge->id;
                best = i;
            }
        }
        if (rank == NONE) break;
        ids[best] = id;
        len--;
        memmove(ids + best + 1, ids + best + 2, (len - best - 1) * sizeof(*ids));
    }
    for (size_t i = 0; i < len && block->count < limit; i++)
        if (!push(block, ids[i], limit)) return false;
    return true;
}

static bool encode_ordinary(const Bpe *b, const char *at, const char *end, Block *block, size_t limit) {
    while (at < end && block->count < limit) {
        const char *split = split_at(b->pattern, at, end);
        if (!split) {
            const char *gap = at;
            do {
                utf8(&at);
            } while (at < end && !(split = split_at(b->pattern, at, end)));
            if (!encode_piece(b, gap, (size_t)(at - gap), block, limit)) return false;
            if (!split) break;
        }
        if (!encode_piece(b, at, (size_t)(split - at), block, limit)) return false;
        at = split;
    }
    return true;
}

static bool encode_row(const Bpe *b, const char *start, const char *end, Block *block, size_t limit) {
    if (!b->trie[0].edge) return encode_ordinary(b, start, end, block, limit);
    for (const char *at = start; at < end && block->count < limit; at++) {
        if (b->leading_count == 1) {
            at = memchr(at, b->first_leading, (size_t)(end - at));
            if (!at) break;
        }
        uint8_t first = (uint8_t)*at;
        if (!b->leading[first] ||
            (!b->single[first] && (at + 1 == end || !b->pairs[(unsigned)first * 256 + (uint8_t)at[1]]))) continue;
        const char *stop = NULL;
        uint32_t node = 0, id = NONE;
        for (const char *p = at; p < end && (node = trie_child(b, node, (uint8_t)*p)); p++) {
            if (b->trie[node].id != NONE) {
                id = b->trie[node].id;
                stop = p + 1;
            }
        }
        if (stop) {
            if (!encode_ordinary(b, start, at, block, limit) || !push(block, id, limit)) return false;
            start = stop;
            at = stop - 1;
        }
    }
    return encode_ordinary(b, start, end, block, limit);
}

static void encode_block(const Bpe *b, const Input *in, int64_t start, int64_t rows,
                         int32_t cap, int32_t eos, Block *out) {
    out->offsets = calloc((size_t)rows + 1, sizeof(*out->offsets));
    if (!out->offsets) return;
    for (int64_t i = start + in->offset; i < start + in->offset + rows; i++) {
        if (in->validity && !(in->validity[i >> 3] & (1U << (i & 7)))) continue;
        int64_t a = in->large ? ((const int64_t *)in->offsets)[i] : ((const int32_t *)in->offsets)[i];
        int64_t z = in->large ? ((const int64_t *)in->offsets)[i+1] : ((const int32_t *)in->offsets)[i+1];
        if (z == a) continue;
        size_t limit = cap < 0 ? INT32_MAX : out->count + (uint32_t)cap;
        if (!encode_row(b, in->data + a, in->data + z, out, limit) ||
            (eos >= 0 && !push(out, (uint32_t)eos, INT32_MAX)) || out->count >= INT32_MAX) return;
        out->offsets[++out->rows] = (int32_t)out->count;
    }
    if (out->count) {
        out->mask = malloc(out->count);
        if (!out->mask) return;
        memset(out->mask, 1, out->count);
    }
    out->ok = true;
}

void bpe_free_output(Output *out) {
    if (!out) return;
    for (size_t i = 0; i < out->count; i++) {
        free(out->blocks[i].ids);
        free(out->blocks[i].offsets);
        free(out->blocks[i].mask);
    }
    free(out->blocks);
    free(out);
}

typedef struct { size_t chunk; int64_t start; } Work;

Output *bpe_encode_arrow_chunks(const Bpe *b, const Input *chunks, size_t count,
                               int32_t threads, int32_t cap, int32_t eos) {
    const int64_t block_rows = 256;
    size_t blocks = 0;
    for (size_t i = 0; i < count; i++)
        blocks += (size_t)(chunks[i].rows / block_rows + (chunks[i].rows % block_rows != 0));
    Output *out = calloc(1, sizeof(Output));
    Work *work = blocks ? calloc(blocks, sizeof(Work)) : NULL;
    if (!out || (blocks && !work)) { free(out); free(work); return NULL; }
    out->blocks = blocks ? calloc(blocks, sizeof(Block)) : NULL;
    if (blocks && !out->blocks) { free(out); free(work); return NULL; }
    out->count = blocks;
    for (size_t i = 0, j = 0; i < count; i++) {
        for (int64_t start = 0; start < chunks[i].rows; start += block_rows)
            work[j++] = (Work){i, start};
    }
    #pragma omp parallel for schedule(dynamic) num_threads(threads) if(blocks > 1 && threads > 1)
    for (size_t i = 0; i < blocks; i++) {
        const Input *in = &chunks[work[i].chunk];
        int64_t start = work[i].start, remaining = in->rows - start;
        encode_block(b, in, start, remaining < block_rows ? remaining : block_rows, cap, eos, &out->blocks[i]);
    }
    free(work);
    for (size_t i = 0; i < blocks; i++) {
        if (!out->blocks[i].ok) { bpe_free_output(out); return NULL; }
    }
    return out;
}
