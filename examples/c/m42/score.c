#include "rates.h"

uint32_t score(const struct Rate *cfg, const uint32_t *items, uint32_t i, uint32_t n) {
    uint32_t amount = items[i];
    switch (cfg->mode) {
        case 0:
            return amount / (cfg->scale * cfg->scale + 1u);
        case 1:
            amount += cfg->scale;
            break;
        default:
            return amount;
    }

    uint32_t d = 1u;
    for (uint32_t j = 0u; j < n; j++)
        d += 2u;
#ifdef BROKEN
    d -= 1u;
#endif
    return amount / d;
}
