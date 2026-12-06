#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace {
struct Merge { uint32_t rank, id; };
struct Node { uint32_t id; int prev, next; };
struct Edge {
    uint32_t rank, id, left_id, right_id;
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

struct MergeTable {
    struct Entry { uint64_t key = UINT64_MAX; Merge merge{}; };
    std::vector<Entry> entries;
    size_t mask;

    explicit MergeTable(size_t count) {
        size_t size = 1;
        while (size < count * 2) size *= 2;
        mask = size - 1;
        entries.resize(size);
    }

    size_t slot(uint64_t key) const {
        uint64_t hash = (key ^ (key >> 33)) * 0xff51afd7ed558ccdULL;
        size_t i = (hash ^ (hash >> 33)) & mask;
        while (entries[i].key != UINT64_MAX && entries[i].key != key) i = (i + 1) & mask;
        return i;
    }

    const Merge* find(uint64_t key) const {
        const auto& e = entries[slot(key)];
        return e.key == key ? &e.merge : nullptr;
    }
};

struct BpeModel {
    Symbols symbols, added;
    MergeTable merges;
    std::string delimiter, replacement;
    uint32_t unk;
    uint32_t byte_ids[256];
    bool fuse;
    bool added_start[256]{};
    bool split_after[128]{};
    uint32_t ascii[128];
    size_t max_added = 0;

    explicit BpeModel(size_t rule_count) : merges(rule_count) {
        std::fill(std::begin(ascii), std::end(ascii), absent);
    }
};

struct Bpe {
    struct CachedChunk {
        size_t hash = 0;
        std::string text;
        std::vector<int32_t> ids;
    };
    const BpeModel& model;
    std::vector<CachedChunk> cache;
    std::string normalized;
    std::vector<Node> nodes;
    std::vector<Edge> edges;

    explicit Bpe(const BpeModel& model) : model(model) {
        if (std::any_of(std::begin(model.split_after), std::end(model.split_after), [](bool safe) { return safe; })) {
            cache.resize(16384);
        }
    }

    void add_node(uint32_t id) {
        const int i = nodes.size();
        nodes.push_back({id, i - 1, i + 1});
    }

    void segment(std::string_view text, std::vector<int32_t>& out, size_t end) {
        if (text.empty() || out.size() >= end) return;
        nodes.clear();
        bool unknown = false;
        for (size_t i = 0; i < text.size();) {
            const auto c = static_cast<unsigned char>(text[i]);
            const unsigned len = c < 128 ? 1 : c < 224 ? 2 : c < 240 ? 3 : 4;
            uint32_t id = c < 128 ? model.ascii[c] : absent;
            if (c >= 128) {
                const auto pos = model.symbols.find(text.substr(i, len));
                if (pos != model.symbols.end()) id = pos->second;
            }
            if (id != absent) {
                add_node(id);
            } else if (model.byte_ids[c] != absent) {
                for (unsigned j = 0; j < len; ++j) add_node(model.byte_ids[static_cast<unsigned char>(text[i + j])]);
            } else if (!model.fuse || !unknown) {
                add_node(model.unk);
            }
            unknown = id == absent && model.byte_ids[c] == absent;
            i += len;
        }
        nodes.back().next = -1;
        edges.clear();
        auto push = [&](int left) {
            if (left < 0) return;
            const int right = nodes[left].next;
            if (right < 0) return;
            const auto a = nodes[left].id;
            const auto b = nodes[right].id;
            const auto m = model.merges.find(pair_key(a, b));
            if (!m) return;
            edges.push_back({m->rank, m->id, a, b, left, right});
            std::push_heap(edges.begin(), edges.end());
        };
        for (size_t i = 1; i < nodes.size(); ++i) push(i - 1);
        while (!edges.empty()) {
            std::pop_heap(edges.begin(), edges.end());
            const auto e = edges.back();
            edges.pop_back();
            auto& left = nodes[e.left];
            auto& right = nodes[e.right];
            if (left.next != e.right || left.id != e.left_id || right.id != e.right_id) continue;
            left.id = e.id;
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
        if (raw.empty() || out.size() >= end) return;
        auto at = raw.find(model.delimiter);
        if (at == std::string_view::npos) {
            chunks(raw, out, end);
            return;
        }
        normalized.clear();
        normalized.reserve(raw.size());
        size_t i = 0;
        do {
            normalized.append(raw.substr(i, at - i));
            normalized.append(model.replacement);
            i = at + model.delimiter.size();
            at = raw.find(model.delimiter, i);
        } while (at != std::string_view::npos);
        normalized.append(raw.substr(i));
        chunks(normalized, out, end);
    }

    void chunk(std::string_view text, std::vector<int32_t>& out, size_t end) {
        if (text.empty() || out.size() >= end) return;
        if (text.size() > 64 || end - out.size() < text.size()) {
            segment(text, out, end);
            return;
        }
        const auto hash = StringHash{}(text);
        const auto mask = cache.size() - 1;
        auto* target = &cache[hash & mask];
        for (size_t probe = 0; probe < 4; ++probe) {
            auto& entry = cache[(hash + probe) & mask];
            if (entry.text.empty()) {
                target = &entry;
                break;
            }
            if (entry.hash == hash && entry.text == text) {
                out.insert(out.end(), entry.ids.begin(), entry.ids.end());
                return;
            }
        }
        const auto from = out.size();
        segment(text, out, end);
        target->hash = hash;
        target->text.assign(text);
        target->ids.assign(out.begin() + from, out.end());
    }

    void chunks(std::string_view text, std::vector<int32_t>& out, size_t end) {
        if (cache.empty()) {
            segment(text, out, end);
            return;
        }
        size_t start = 0;
        for (size_t at = text.find(model.replacement, 1); at != std::string_view::npos && out.size() < end;
             at = text.find(model.replacement, at + model.replacement.size())) {
            const auto before = static_cast<unsigned char>(text[at - 1]);
            if (before >= 128 || !model.split_after[before]) continue;
            chunk(text.substr(start, at - start), out, end);
            start = at;
        }
        chunk(text.substr(start), out, end);
    }

    void encode(std::string_view raw, std::vector<int32_t>& out, size_t end) {
        size_t start = 0;
        for (size_t i = 0; model.max_added && i < raw.size() && out.size() < end;) {
            if (!model.added_start[static_cast<unsigned char>(raw[i])]) {
                ++i;
                continue;
            }
            size_t len = std::min(model.max_added, raw.size() - i);
            while (len && model.added.find(raw.substr(i, len)) == model.added.end()) --len;
            if (!len) {
                ++i;
                continue;
            }
            normalize(raw.substr(start, i - start), out, end);
            if (out.size() < end) out.push_back(model.added.find(raw.substr(i, len))->second);
            start = i += len;
        }
        normalize(raw.substr(start), out, end);
    }
};

struct BpeHandle {
    const BpeModel model;
    Bpe serial;

    explicit BpeHandle(BpeModel&& model) : model(std::move(model)), serial(this->model) {}
};

using Tokens = std::vector<int32_t>;

void encode_rows(
    Bpe& b, const char* text, const int32_t* offsets, size_t count, const uint8_t* valid,
    size_t valid_offset, size_t cap, int32_t eos, int32_t* lengths, Tokens& tokens
) {
    for (size_t i = 0; i < count; ++i) {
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
}

struct EncodeJob {
    const char* text;
    const int32_t* offsets;
    const uint8_t* valid;
    size_t row_count, valid_offset;
    int32_t* lengths;
    const int32_t* values;
    size_t value_count;
    void* owner;
};
}

extern "C" void* bpe_create(
    const char* vocab, const int32_t* offsets, const uint32_t* ids, uint32_t count,
    const uint32_t* rules, uint32_t rule_count, const uint32_t* bytes, uint32_t unk, int fuse,
    const char* delimiter, const char* replacement, uint32_t added_count, const char* safe
) {
    auto b = std::make_unique<BpeModel>(rule_count);
    b->delimiter = delimiter;
    b->replacement = replacement;
    b->unk = unk;
    b->fuse = fuse;
    if (*safe) {
        for (; *safe; ++safe) b->split_after[static_cast<unsigned char>(*safe)] = true;
    }
    std::memcpy(b->byte_ids, bytes, sizeof(b->byte_ids));
    for (uint32_t i = 0; i < count; ++i) {
        std::string_view token(vocab + offsets[i], offsets[i + 1] - offsets[i]);
        if (i < count - added_count) {
            if (token.size() == 1 && static_cast<unsigned char>(token[0]) < 128) {
                b->ascii[static_cast<unsigned char>(token[0])] = ids[i];
            } else if (token.size() <= 4) {
                b->symbols.emplace(std::string(token), ids[i]);
            }
        } else {
            b->added.emplace(std::string(token), ids[i]);
            b->added_start[static_cast<unsigned char>(token[0])] = true;
            b->max_added = std::max(b->max_added, token.size());
        }
    }
    for (uint32_t i = 0; i < rule_count; ++i) {
        const auto key = pair_key(rules[3 * i], rules[3 * i + 1]);
        b->merges.entries[b->merges.slot(key)] = {key, {i, rules[3 * i + 2]}};
    }
    return new BpeHandle(std::move(*b));
}

extern "C" void bpe_destroy(void* model) { delete static_cast<BpeHandle*>(model); }

extern "C" void bpe_free_tokens(void* tokens) { delete static_cast<Tokens*>(tokens); }

extern "C" const int32_t* bpe_encode(
    void* model, const char* text, const int32_t* offsets, uint32_t count, const uint8_t* valid,
    size_t valid_offset, size_t cap, int32_t eos, int32_t* lengths, size_t* result_count, void** owner
) {
    auto& b = static_cast<BpeHandle*>(model)->serial;
    auto buffer = std::make_unique<Tokens>();
    encode_rows(b, text, offsets, count, valid, valid_offset, cap, eos, lengths, *buffer);
    *result_count = buffer->size();
    const auto* values = buffer->data();
    *owner = buffer.release();
    return values;
}

extern "C" int bpe_encode_parallel(
    const void* model, EncodeJob* jobs, size_t count, size_t workers, size_t cap, int32_t eos
) {
    try {
        const auto& tables = static_cast<const BpeHandle*>(model)->model;
        std::vector<std::unique_ptr<Tokens>> results(count);
        std::atomic_size_t next{0};
        std::atomic_bool failed{false};
        const auto work = [&] {
            try {
                Bpe encoder(tables);
                while (!failed.load(std::memory_order_relaxed)) {
                    const auto i = next.fetch_add(1, std::memory_order_relaxed);
                    if (i >= count) break;
                    const auto& job = jobs[i];
                    auto values = std::make_unique<Tokens>();
                    const auto bytes = static_cast<size_t>(job.offsets[job.row_count] - job.offsets[0]);
                    values->reserve(std::min(bytes / 4, job.row_count * (cap + (eos >= 0))));
                    encode_rows(encoder, job.text, job.offsets, job.row_count, job.valid,
                                job.valid_offset, cap, eos, job.lengths, *values);
                    results[i] = std::move(values);
                }
            } catch (...) {
                failed.store(true, std::memory_order_relaxed);
            }
        };
        {
            std::vector<std::jthread> threads;
            for (size_t t = 1; t < std::min(workers, count); ++t) threads.emplace_back(work);
            work();
        }
        if (failed) return 0;
        for (size_t i = 0; i < count; ++i) {
            jobs[i].values = results[i]->data();
            jobs[i].value_count = results[i]->size();
            jobs[i].owner = results[i].release();
        }
        return 1;
    } catch (...) {
        return 0;
    }
}
