extern unsigned nondet_uint(void);

int main(void) {
    unsigned x = nondet_uint();
    unsigned a = 1u, b = 1u;
    for (unsigned i = 0u; i < 8u; i++) {
        unsigned u = nondet_uint();
        unsigned v = nondet_uint();
        a *= u + v;
        b = b * u + b * v;
    }
    unsigned d = a - b + x * x + 1u;
#ifdef BROKEN
    d -= 1u;
#endif
    return 42u / d;
}
