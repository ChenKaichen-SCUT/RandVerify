#ifndef RATES_H
#define RATES_H
#include <stdint.h>

struct Rate {
    uint16_t mode;
    uint32_t scale;
};

uint32_t score(const struct Rate *cfg, const uint32_t *items, uint32_t i, uint32_t n);
#endif
