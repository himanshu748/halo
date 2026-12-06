#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {
struct Merge { uint32_t rank, id; };
struct Node { uint32_t id; int prev, next; };
struct Edge {
    uint32_t rank;
    int left, right;
    bool operator<(const Edge& other) const {
        return rank != other.rank ? rank > other.rank : left > other.left;
    }
};
constexpr uint32_t absent = std::numeric_limits<uint32_t>::max();
struct StringHash {
    using is_transparent = void;
    size_t operator()(std::string_view text) const { return std::hash<std::string_view>{}(text); }
};
using Symbols = std::unordered_map<std::string, uint32_t, StringHash, std::equal_to<>>;
uint64_t pair_key(uint32_t a, uint32_t b) { return uint64_t{a} << 32 | b; }

struct Bpe {
    Symbols symbols, added;
    std::unordered_map<uint64_t, Merge> merges;
    std::string delimiter, replacement;
    uint32_t unk;
    uint32_t byte_ids[256];
    bool fuse;
    unsigned added_limit = 0;
    size_t max_added = 0;
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    std::vector<int32_t> tokens;

    void add_node(uint32_t id) {
        const int i = nodes.size();
        nodes.push_back({id, i - 1, i + 1});
    }

    void segment(std::string_view text, std::vector<int32_t>& out, size_t end) {
        if (text.empty() || out.size() >= end) return;
        nodes.clear();
        for (size_t i = 0; i < text.size();) {
            const auto c = static_cast<unsigned char>(text[i]);
            const unsigned len = c < 128 ? 1 : c < 224 ? 2 : c < 240 ? 3 : 4;
            const auto pos = symbols.find(text.substr(i, len));
            if (pos != symbols.end()) {
                add_node(pos->second);
            } else if (byte_ids[c] != absent) {
                for (unsigned j = 0; j < len; ++j) add_node(byte_ids[static_cast<unsigned char>(text[i + j])]);
            } else if (!fuse || nodes.empty() || nodes.back().id != unk) {
                add_node(unk);
            }
            i += len;
        }
        nodes.back().next = -1;
        edges.clear();
        auto push = [&](int left) {
            if (left < 0) return;
            const int right = nodes[left].next;
            if (right < 0) return;
            const auto m = merges.find(pair_key(nodes[left].id, nodes[right].id));
            if (m == merges.end()) return;
            edges.push_back({m->second.rank, left, right});
            std::push_heap(edges.begin(), edges.end());
        };
        for (size_t i = 1; i < nodes.size(); ++i) push(i - 1);
        while (!edges.empty()) {
            std::pop_heap(edges.begin(), edges.end());
            const auto e = edges.back();
            edges.pop_back();
            auto& left = nodes[e.left];
            auto& right = nodes[e.right];
            if (left.next != e.right) continue;
            const auto m = merges.find(pair_key(left.id, right.id));
            if (m == merges.end() || m->second.rank != e.rank) continue;
            left.id = m->second.id;
            left.next = right.next;
            if (left.next >= 0) nodes[left.next].prev = e.left;
            right.id = absent;
            right.next = -1;
            push(left.prev);
            push(e.left);
        }
        for (int i = 0; i >= 0 && out.size() < end; i = nodes[i].next) out.push_back(nodes[i].id);
    }

    void normalize(std::string_view raw, std::vector<int32_t>& out, size_t end) {
        if (raw.empty()) return;
        std::string normalized;
        size_t i = 0;
        while (true) {
            const auto at = raw.find(delimiter, i);
            if (at == std::string_view::npos) break;
            normalized.append(raw.substr(i, at - i));
            normalized.append(replacement);
            i = at + delimiter.size();
        }
        if (!i) {
            segment(raw, out, end);
        } else {
            normalized.append(raw.substr(i));
            segment(normalized, out, end);
        }
    }

    void encode(std::string_view raw, std::vector<int32_t>& out, size_t end) {
        size_t start = 0;
        for (size_t i = 0; max_added && i < raw.size() && out.size() < end;) {
            if (!(added_limit & (1U << (static_cast<unsigned char>(raw[i]) & 31)))) {
                ++i;
                continue;
            }
            size_t len = std::min(max_added, raw.size() - i);
            while (len && added.find(raw.substr(i, len)) == added.end()) --len;
            if (!len) {
                ++i;
                continue;
            }
            normalize(raw.substr(start, i - start), out, end);
            if (out.size() < end) out.push_back(added.find(raw.substr(i, len))->second);
            start = i += len;
        }
        normalize(raw.substr(start), out, end);
    }
};
}

extern "C" void* bpe_create(
    const char* vocab, const int32_t* offsets, const uint32_t* ids, uint32_t count,
    const uint32_t* rules, uint32_t rule_count, const uint32_t* bytes, uint32_t unk, int fuse,
    const char* delimiter, const char* replacement, uint32_t added_count
) {
    auto b = std::make_unique<Bpe>();
    b->symbols.reserve(count - added_count);
    b->merges.reserve(rule_count);
    b->delimiter = delimiter;
    b->replacement = replacement;
    b->unk = unk;
    b->fuse = fuse;
    std::memcpy(b->byte_ids, bytes, sizeof(b->byte_ids));
    for (uint32_t i = 0; i < count; ++i) {
        std::string_view token(vocab + offsets[i], offsets[i + 1] - offsets[i]);
        if (i < count - added_count) {
            if (token.size() <= 4) b->symbols.emplace(std::string(token), ids[i]);
        } else {
            b->added.emplace(std::string(token), ids[i]);
            b->added_limit |= 1U << (static_cast<unsigned char>(token[0]) & 31);
            b->max_added = std::max(b->max_added, token.size());
        }
    }
    for (uint32_t i = 0; i < rule_count; ++i) {
        b->merges.insert_or_assign(pair_key(rules[3 * i], rules[3 * i + 1]), Merge{i, rules[3 * i + 2]});
    }
    return b.release();
}

extern "C" void bpe_destroy(void* model) { delete static_cast<Bpe*>(model); }

extern "C" const int32_t* bpe_encode(
    void* model, const char* text, const int32_t* offsets, uint32_t count, const uint8_t* valid,
    size_t valid_offset, size_t cap, int32_t eos, int32_t* lengths, size_t* result_count
) {
    auto& b = *static_cast<Bpe*>(model);
    auto& tokens = b.tokens;
    tokens.clear();
    for (uint32_t i = 0; i < count; ++i) {
        const auto size = offsets[i + 1] - offsets[i];
        const auto bit = valid_offset + i;
        if ((valid && !(valid[bit >> 3] & (1 << (bit & 7)))) || !size) {
            lengths[i] = -1;
            continue;
        }
        const auto start = tokens.size();
        b.encode({text + offsets[i], static_cast<size_t>(size)}, tokens, start + cap);
        if (eos >= 0) tokens.push_back(eos);
        lengths[i] = tokens.size() - start;
    }
    *result_count = tokens.size();
    return tokens.data();
}
