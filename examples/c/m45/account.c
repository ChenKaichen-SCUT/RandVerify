#include "account.h"

unsigned combine(unsigned a, unsigned b) {
    return b + 4u*a - a;
}

unsigned payout(unsigned amount, unsigned d) {
    return amount / d;
}
