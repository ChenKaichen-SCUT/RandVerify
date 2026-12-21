extern unsigned nondet_uint(void);

int main(void) {
    unsigned g = 1u, d = 1u;
    while (nondet_uint()) {
        for (unsigned i = 0u; i < 5u; i++) {
            unsigned x = nondet_uint();
            unsigned y = nondet_uint();
            g *= x + y;
            d = d * x + d * y;
        }
#ifdef BROKEN
        d = 0u;
#endif
    }
    return g ? 42u / d : 0;
}
