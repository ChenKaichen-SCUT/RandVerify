#include <stdint.h>

#define SCALE 3u
#define DENOMINATOR(y,x) \
    ((y) - SCALE * (x))

uint32_t compute(uint32_t x, uint32_t n) {
    uint32_t y = SCALE * x + 7u;
    while (n != 0u) {
        x++;
#ifdef BROKEN
        y += 2u;
#else
        y += SCALE;
#endif
        --n;
    }
    return 42u / DENOMINATOR(y, x);
}
