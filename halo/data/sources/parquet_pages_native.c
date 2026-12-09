/* Parallel decoder for version-1 PLAIN BYTE_ARRAY Parquet data pages of flat optional string columns. */

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    const uint8_t *data;
    uint64_t len;
    int64_t rows;
} PPQInput;

typedef struct {
    void *validity;
    void *offsets;
    void *values;
    int64_t rows;
    int64_t value_bytes;
    int64_t non_null;
    int32_t error;
} PPQPageView;

typedef struct {
    PPQPageView *views;
    int n;
} PPQResult;

typedef struct {
    const PPQInput *inputs;
    PPQResult *result;
    int n;
    atomic_int next;
} PPQWork;

static uint32_t ppq_u32(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static int ppq_varint(const uint8_t *buf, size_t len, size_t *pos, uint64_t *out) {
    uint64_t v = 0;
    int shift = 0;
    while (*pos < len && shift < 64) {
        uint8_t b = buf[(*pos)++];
        v |= (uint64_t)(b & 0x7f) << shift;
        if (!(b & 0x80)) {
            *out = v;
            return 0;
        }
        shift += 7;
    }
    return -1;
}

/* Decode the v1 RLE/bit-packed hybrid definition-level section of a flat optional field (bit width 1). */
static int ppq_decode_levels1(const uint8_t *buf, size_t len, int64_t rows, uint8_t *levels) {
    size_t pos = 0;
    int64_t at = 0;
    while (at < rows) {
        uint64_t header = 0;
        if (ppq_varint(buf, len, &pos, &header)) return -1;
        if (header & 1) {
            uint64_t groups = header >> 1;
            uint64_t count = groups * 8;
            uint64_t nbytes = (count + 7) / 8;
            if (nbytes > len - pos) return -1;
            for (uint64_t i = 0; i < count && at < rows; ++i) {
                levels[at++] = (uint8_t)((buf[pos + (i >> 3)] >> (i & 7)) & 1);
            }
            pos += (size_t)nbytes;
        } else {
            uint64_t run = header >> 1;
            if (pos >= len) return -1;
            uint8_t value = buf[pos++];
            for (uint64_t i = 0; i < run && at < rows; ++i) levels[at++] = value;
        }
    }
    return 0;
}

static void ppq_clear_page(PPQPageView *view) {
    free(view->validity);
    free(view->offsets);
    free(view->values);
    view->validity = NULL;
    view->offsets = NULL;
    view->values = NULL;
}

static int ppq_decode_page(const PPQInput *in, PPQPageView *view) {
    const uint8_t *buf = in->data;
    size_t len = (size_t)in->len;
    int64_t rows = in->rows;
    view->rows = rows;
    if (!buf || rows < 0 || rows > INT32_MAX - 1 || len < 4) return -1;

    uint32_t level_len = ppq_u32(buf);
    if ((uint64_t)level_len + 4 > len) return -2;
    uint8_t *levels = (uint8_t *)malloc((size_t)(rows ? rows : 1));
    if (!levels) return -3;
    if (ppq_decode_levels1(buf + 4, level_len, rows, levels)) {
        free(levels);
        return -4;
    }

    size_t pos = 4 + level_len;
    int64_t non_null = 0;
    for (int64_t i = 0; i < rows; ++i) non_null += levels[i] ? 1 : 0;
    uint32_t *lens = (uint32_t *)malloc((size_t)(non_null ? non_null : 1) * sizeof(uint32_t));
    if (!lens) {
        free(levels);
        return -3;
    }

    int64_t total_bytes = 0;
    int64_t value_index = 0;
    for (int64_t row = 0; row < rows; ++row) {
        if (!levels[row]) continue;
        if (pos + 4 > len) {
            free(levels);
            free(lens);
            return -5;
        }
        uint32_t n = ppq_u32(buf + pos);
        pos += 4;
        if ((uint64_t)n > len - pos) {
            free(levels);
            free(lens);
            return -6;
        }
        lens[value_index++] = n;
        total_bytes += n;
        pos += n;
    }
    if (value_index != non_null || total_bytes > INT32_MAX) {
        free(levels);
        free(lens);
        return -7;
    }

    int32_t *offsets = (int32_t *)malloc((size_t)(rows + 1) * sizeof(int32_t));
    uint8_t *values = (uint8_t *)malloc((size_t)(total_bytes ? total_bytes : 1));
    uint8_t *validity = NULL;
    if (!offsets || !values) {
        free(levels);
        free(lens);
        free(offsets);
        free(values);
        return -3;
    }
    if (non_null != rows) {
        size_t validity_bytes = (size_t)((rows + 7) / 8);
        validity = (uint8_t *)calloc(validity_bytes, 1);
        if (!validity) {
            free(levels);
            free(lens);
            free(offsets);
            free(values);
            return -3;
        }
    }

    pos = 4 + level_len;
    int64_t out_pos = 0;
    value_index = 0;
    offsets[0] = 0;
    for (int64_t row = 0; row < rows; ++row) {
        if (levels[row]) {
            uint32_t n = lens[value_index++];
            pos += 4;
            if (n) memcpy(values + out_pos, buf + pos, n);
            out_pos += n;
            pos += n;
            if (validity) validity[row >> 3] |= (uint8_t)(1u << (row & 7));
        }
        offsets[row + 1] = (int32_t)out_pos;
    }

    free(levels);
    free(lens);
    view->validity = validity;
    view->offsets = offsets;
    view->values = values;
    view->value_bytes = total_bytes;
    view->non_null = non_null;
    return 0;
}

static void *ppq_worker(void *argp) {
    PPQWork *work = (PPQWork *)argp;
    for (;;) {
        int i = atomic_fetch_add_explicit(&work->next, 1, memory_order_relaxed);
        if (i >= work->n) break;
        int err = ppq_decode_page(&work->inputs[i], &work->result->views[i]);
        if (err) ppq_clear_page(&work->result->views[i]);
        work->result->views[i].error = err;
    }
    return NULL;
}

void *ppq_decode_plain_pages(PPQInput *inputs, int n, int threads) {
    if (!inputs || n <= 0) return NULL;
    PPQResult *r = (PPQResult *)calloc(1, sizeof(PPQResult));
    if (!r) return NULL;
    r->views = (PPQPageView *)calloc((size_t)n, sizeof(PPQPageView));
    r->n = n;
    if (!r->views) {
        free(r);
        return NULL;
    }
    PPQWork work = {inputs, r, n, 0};
    if (threads < 1) threads = 1;
    if (threads > n) threads = n;
    pthread_t *ts = (pthread_t *)malloc((size_t)threads * sizeof(pthread_t));
    if (!ts) {
        free(r->views);
        free(r);
        return NULL;
    }
    for (int i = 0; i < threads; ++i) pthread_create(&ts[i], NULL, ppq_worker, &work);
    for (int i = 0; i < threads; ++i) pthread_join(ts[i], NULL);
    free(ts);
    return r;
}

PPQPageView *ppq_result_views(void *handle) {
    return ((PPQResult *)handle)->views;
}

void ppq_free_result(void *handle) {
    PPQResult *r = (PPQResult *)handle;
    if (!r) return;
    for (int i = 0; i < r->n; ++i) {
        free(r->views[i].validity);
        free(r->views[i].offsets);
        free(r->views[i].values);
    }
    free(r->views);
    free(r);
}
