#include "rates.h"

uint32_t estimate(uint32_t a, uint32_t b, uint32_t i, uint32_t n, uint32_t mode) {
    uint32_t items[4] = {a, b, 0u, a + b};
    uint32_t *alias = items;
    alias[2] = a + 1u;

    struct Rate cfg = {mode, 0u};
    struct Rate *p = &cfg;
    p->scale = b;
#ifndef MISSING_BOUNDS
    if (i >= 4u)
        return 0u;
#endif
    return score(&cfg, items, i, n);
}
