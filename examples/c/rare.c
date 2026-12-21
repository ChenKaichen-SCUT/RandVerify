extern unsigned nondet_uint(void);

int main(void) {
    unsigned x = nondet_uint();
    unsigned divisor = x - 123456789u;
    return 1u / divisor;
}
