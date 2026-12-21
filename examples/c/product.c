extern unsigned nondet_uint(void);

int main(void) {
    unsigned guard = 1u;
    unsigned divisor = 1u;
    for (unsigned i = 0u; i < 8u; i++) {
        unsigned x = nondet_uint();
        unsigned y = nondet_uint();
        guard *= x + y;
        divisor = divisor * x + divisor * y;
    }
    if (guard == 0u)
        return 0;
#ifdef MUTANT
    divisor -= 1u;
#endif
    return 42u / divisor;
}
