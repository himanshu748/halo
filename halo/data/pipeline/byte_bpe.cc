#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <queue>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

extern "C" {
struct OnigRegex;
struct OnigRegion {
    int allocated, num_regs;
    int *beg, *end;
    void *history;
};
extern char OnigEncodingUTF8, OnigSyntaxRuby;
int onig_new(OnigRegex **, const unsigned char *, const unsigned char *, unsigned int, void *, void *, void *);
void onig_free(OnigRegex *);
OnigRegion *onig_region_new();
void onig_region_free(OnigRegion *, int);
int onig_search(OnigRegex *, const unsigned char *, const unsigned char *, const unsigned char *,
                const unsigned char *, OnigRegion *, unsigned int);
}

namespace {
using Bytes = std::string_view;
struct Merge { uint32_t rank, id; };
constexpr uint32_t none = std::numeric_limits<uint32_t>::max();

struct Expression {
    OnigRegex *value = nullptr;
    explicit Expression(Bytes pattern) {
        auto p = reinterpret_cast<const unsigned char *>(pattern.data());
        if (onig_new(&value, p, p + pattern.size(), 0, &OnigEncodingUTF8, &OnigSyntaxRuby, nullptr) != 0)
            value = nullptr;
    }
    ~Expression() { if (value) onig_free(value); }
    Expression(const Expression &) = delete;
    Expression &operator=(const Expression &) = delete;
};

uint64_t pair_key(uint32_t left, uint32_t right) {
    return (uint64_t(left) << 32) | right;
}

struct Node { uint32_t id, prev, next; };
struct Event {
    uint32_t rank, left, a, b, merged;
    bool operator>(const Event &other) const {
        return rank != other.rank ? rank > other.rank : left > other.left;
    }
};

struct Piece {
    char bytes[16];
    int32_t ids[4];
    uint8_t length = 0, count = 0;
};

struct Scratch {
    std::vector<int32_t> output;
    std::vector<Node> nodes;
    std::array<Piece, 8192> pieces;
};

bool ascii_upper(unsigned char c) { return c >= 'A' && c <= 'Z'; }
bool ascii_lower(unsigned char c) { return c >= 'a' && c <= 'z'; }

// The two letter alternatives agree on a run of ASCII capitals followed by lowercase.
// Leave Unicode continuations and the other alternatives to Oniguruma.
size_t ascii_piece(const unsigned char *p, const unsigned char *end) {
    auto start = p;
    if (*p >= '0' && *p <= '9') return 1;
    if (*p == ' ') ++p;
    auto letters = p;
    while (p != end && ascii_upper(*p)) ++p;
    while (p != end && ascii_lower(*p)) ++p;
    return p == letters || (p != end && *p >= 128) ? 0 : p - start;
}

struct Encoder {
    explicit Encoder(Bytes regex) : split(regex) {
        for (auto &status : unicode) status.store(0, std::memory_order_relaxed);
    }
    Expression split;
    std::vector<std::unique_ptr<Expression>> properties;
    std::unordered_map<Bytes, uint32_t> vocab;
    std::unordered_map<uint64_t, Merge> merges;
    std::array<std::vector<Bytes>, 256> added;
    std::array<uint32_t, 256> bytes{};
    std::array<std::atomic<int8_t>, 0x110000> unicode;
    std::string pieces, specials;
    bool ignore_merges = false;

    Merge find_merge(uint32_t left, uint32_t right) const {
        auto it = merges.find(pair_key(left, right));
        return it == merges.end() ? Merge{none, 0} : it->second;
    }

    void encode_piece(Bytes part, Scratch &scratch) const {
        auto &output = scratch.output;
        if (part.size() == 1) {
            output.push_back(bytes[static_cast<unsigned char>(part.front())]);
            return;
        }
        if (part.size() > sizeof(Piece::bytes)) {
            encode_uncached(part, scratch);
            return;
        }
        auto &entry = scratch.pieces[std::hash<Bytes>{}(part) & (scratch.pieces.size() - 1)];
        if (entry.length == part.size() && std::memcmp(entry.bytes, part.data(), part.size()) == 0) {
            output.insert(output.end(), entry.ids, entry.ids + entry.count);
            return;
        }
        const auto first = output.size();
        encode_uncached(part, scratch);
        const auto count = output.size() - first;
        if (count <= std::size(entry.ids)) {
            std::memcpy(entry.bytes, part.data(), part.size());
            std::copy_n(output.data() + first, count, entry.ids);
            entry.length = part.size();
            entry.count = count;
        }
    }

    void encode_uncached(Bytes part, Scratch &scratch) const {
        auto &output = scratch.output;
        auto &nodes = scratch.nodes;
        if (ignore_merges) {
            auto full = vocab.find(part);
            if (full != vocab.end()) {
                output.push_back(full->second);
                return;
            }
        }
        if (part.size() <= 64) {
            uint32_t ids[64];
            Merge edges[63];
            size_t n = part.size();
            for (size_t i = 0; i < n; ++i) ids[i] = bytes[static_cast<unsigned char>(part[i])];
            for (size_t i = 0; i + 1 < n; ++i) edges[i] = find_merge(ids[i], ids[i + 1]);
            for (;;) {
                auto best = Merge{none, 0};
                size_t at = 0;
                for (size_t i = 0; i + 1 < n; ++i) {
                    if (edges[i].rank < best.rank) {
                        at = i;
                        best = edges[i];
                    }
                }
                if (best.rank == none) break;
                ids[at] = best.id;
                std::move(ids + at + 2, ids + n, ids + at + 1);
                --n;
                if (at > 0) edges[at - 1] = find_merge(ids[at - 1], ids[at]);
                if (at + 1 < n) {
                    edges[at] = find_merge(ids[at], ids[at + 1]);
                    std::move(edges + at + 2, edges + n, edges + at + 1);
                }
            }
            output.insert(output.end(), ids, ids + n);
            return;
        }
        nodes.clear();
        for (uint32_t i = 0; i < part.size(); ++i)
            nodes.push_back({bytes[static_cast<unsigned char>(part[i])], i == 0 ? none : i - 1,
                             i + 1 == part.size() ? none : i + 1});
        std::priority_queue<Event, std::vector<Event>, std::greater<Event>> pending;
        auto queue = [&](uint32_t i) {
            if (i == none || nodes[i].next == none) return;
            auto a = nodes[i].id, b = nodes[nodes[i].next].id;
            auto m = merges.find(pair_key(a, b));
            if (m != merges.end()) pending.push({m->second.rank, i, a, b, m->second.id});
        };
        for (uint32_t i = 0; i + 1 < nodes.size(); ++i) queue(i);
        while (!pending.empty()) {
            auto e = pending.top();
            pending.pop();
            auto &left = nodes[e.left];
            if (left.next == none || left.id != e.a || nodes[left.next].id != e.b) continue;
            auto &right = nodes[left.next];
            left.id = e.merged;
            left.next = right.next;
            right.next = none;
            if (left.next != none) nodes[left.next].prev = e.left;
            queue(left.prev);
            queue(e.left);
        }
        for (uint32_t i = 0; i != none; i = nodes[i].next) output.push_back(nodes[i].id);
    }

    bool compatible(Bytes text, int (*hf_mask)(uint32_t), OnigRegion *region) {
        auto p = reinterpret_cast<const unsigned char *>(text.data());
        auto end = p + text.size();
        while (p < end) {
            if (!added[*p].empty()) {
                Bytes tail(reinterpret_cast<const char *>(p), end - p);
                for (Bytes token : added[*p]) if (tail.substr(0, token.size()) == token) return false;
            }
            uint32_t cp = *p;
            if (cp < 128) { ++p; continue; }
            const auto start = p++;
            unsigned length = cp < 0xe0 ? 2 : cp < 0xf0 ? 3 : 4;
            if (cp < 0xc2 || cp > 0xf4 || end - start < length) return false;
            cp &= (1u << (7 - length)) - 1;
            for (unsigned i = 1; i < length; ++i) {
                if ((*p & 0xc0) != 0x80) return false;
                cp = (cp << 6) | (*p++ & 0x3f);
            }
            if (cp >= unicode.size()) return false;
            auto status = unicode[cp].load(std::memory_order_relaxed);
            if (!status) {
                auto expected = hf_mask(cp);
                int actual = 0;
                for (size_t i = 0; i < properties.size(); ++i)
                    if (onig_search(properties[i]->value, start, p, start, p, region, 0) >= 0) actual |= 1 << i;
                status = expected == actual ? 1 : -1;
                unicode[cp].store(status, std::memory_order_relaxed);
            }
            if (status < 0) return false;
        }
        return true;
    }
};
}

extern "C" void *byte_bpe_create(
    const char *regex, const char *probes, uint32_t probe_count, const char *pieces, const uint32_t *offsets,
    const uint32_t *ids, uint32_t count, const uint32_t *merges, uint32_t merge_count, const uint32_t *bytes,
    const char *specials, const uint32_t *special_offsets, uint32_t n_specials, int ignore_merges
) noexcept {
    try {
        auto e = std::make_unique<Encoder>(regex);
        if (!e->split.value) return nullptr;
        while (probe_count--) {
            auto probe = std::make_unique<Expression>(probes);
            if (!probe->value) return nullptr;
            probes += Bytes(probes).size() + 1;
            e->properties.push_back(std::move(probe));
        }
        e->ignore_merges = ignore_merges;
        std::copy(bytes, bytes + 256, e->bytes.begin());
        e->pieces.assign(pieces, offsets[count]);
        e->specials.assign(specials, special_offsets[n_specials]);
        if (e->ignore_merges) {
            e->vocab.reserve(count);
            for (uint32_t i = 0; i < count; ++i)
                e->vocab.emplace(Bytes(e->pieces.data() + offsets[i], offsets[i + 1] - offsets[i]), ids[i]);
        }
        e->merges.reserve(merge_count);
        for (uint32_t i = 0; i < merge_count; ++i)
            e->merges.insert_or_assign(pair_key(merges[i*3], merges[i*3+1]), Merge{i, merges[i*3+2]});
        for (uint32_t i = 0; i < n_specials; ++i) {
            Bytes token(e->specials.data() + special_offsets[i], special_offsets[i+1] - special_offsets[i]);
            e->added[static_cast<unsigned char>(token.front())].push_back(token);
        }
        return e.release();
    } catch (...) { return nullptr; }
}

extern "C" void byte_bpe_destroy(Encoder *encoder) { delete encoder; }

extern "C" void *byte_bpe_scratch() noexcept {
    try { return new Scratch; } catch (...) { return nullptr; }
}

extern "C" void byte_bpe_free_scratch(Scratch *scratch) { delete scratch; }

static void free_region(OnigRegion *region) { onig_region_free(region, 1); }

extern "C" int byte_bpe_encode(Encoder *e, Scratch *scratch, const char *text, const int32_t *input_offsets, const uint8_t *validity,
                              uint32_t input_offset, uint32_t rows, int32_t limit, int32_t eos, int (*hf_mask)(uint32_t),
                              int32_t *offsets, uint8_t *fallback, const int32_t **out) noexcept {
    try {
        std::unique_ptr<OnigRegion, decltype(&free_region)> region(onig_region_new(), free_region);
        if (!region) return -1;
        auto &output = scratch->output;
        output.clear();
        offsets[0] = 0;
        for (uint32_t i = 0; i < rows; ++i) {
            offsets[i+1] = offsets[i];
            const auto j = input_offset + i;
            if (validity && !(validity[j/8] & (1u << (j % 8)))) continue;
            const int32_t size = input_offsets[j+1] - input_offsets[j];
            if (size == 0) continue;
            Bytes row(text + input_offsets[j], size);
            if (!e->compatible(row, hf_mask, region.get())) {
                fallback[i] = 1;
                continue;
            }
            auto start = reinterpret_cast<const unsigned char *>(row.data());
            auto end = start + size;
            int32_t at = 0;
            while (at < size) {
                if (auto length = ascii_piece(start + at, end)) {
                    e->encode_piece(row.substr(at, length), *scratch);
                    at += length;
                } else {
                    const auto match = onig_search(e->split.value, start, end, start + at, end, region.get(), 0);
                    if (match == -1) { e->encode_piece(row.substr(at), *scratch); break; }
                    if (match < 0 || region->end[0] <= match || match < at) return -1;
                    if (match > at) e->encode_piece(row.substr(at, match - at), *scratch);
                    e->encode_piece(row.substr(match, region->end[0] - match), *scratch);
                    at = region->end[0];
                }
                if (limit >= 0 && output.size() - offsets[i] >= uint32_t(limit)) break;
            }
            if (limit >= 0 && output.size() - offsets[i] > uint32_t(limit)) output.resize(offsets[i]+limit);
            if (eos >= 0) output.push_back(eos);
            if (output.size() > size_t(std::numeric_limits<int32_t>::max())) return -1;
            offsets[i+1] = output.size();
        }
        *out = output.data();
        return 0;
    } catch (...) { return -1; }
}
