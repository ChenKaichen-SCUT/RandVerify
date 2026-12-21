#include <stdint.h>

uint32_t adjust(uint32_t amount, uint32_t scale) {
    return amount / (scale * scale + 1u);
}

uint32_t total(uint32_t amount, uint32_t x, uint32_t y) {
    uint32_t a = adjust(amount, x);
    uint32_t b = adjust(amount, y);
    return a + b;
}
