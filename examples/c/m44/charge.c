#include "charge.h"

unsigned quotient(unsigned amount, unsigned divisor) {
    return amount / divisor;
}

unsigned charge(unsigned amount, unsigned guard, unsigned scale) {
    if (!guard)
        return 0u;
    return quotient(amount, scale);
}
