#include "charge.h"

unsigned total(unsigned x, unsigned y, unsigned amount) {
    unsigned a = charge(amount, x, x + x + x);
    unsigned b = charge(amount, y, 5u * y);
#ifdef BROKEN
    unsigned c = charge(amount, x + y, 2u * x + 2u * y);
#else
    unsigned c = charge(amount, x + y, 7u * x + 7u * y);
#endif
    return a + b + c;
}
