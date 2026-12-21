#include "account.h"

unsigned ledger(unsigned x, unsigned y, unsigned n) {
    unsigned z = 3u*x + 5u*y + 7u;
    unsigned w = x + 2u*y + 9u;
    while (n) {
        --n;
        if (n & 1u) {
            x += y;
            z += 3u*y;
            w += y;
            continue;
        }
        y += x;
#ifdef BROKEN
        z += 4u*x;
#else
        z += 5u*x;
#endif
        w += 2u*x;
    }
    unsigned a = payout(42u, z - combine(x, 5u*y));
    unsigned b = payout(53u, w - combine(y, x-y));
    return a + b + 11u / (z - w - 2u*x - 3u*y);
}
