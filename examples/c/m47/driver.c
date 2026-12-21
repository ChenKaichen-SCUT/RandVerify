extern unsigned quanta(unsigned d, unsigned n);

static unsigned range(unsigned short x, unsigned short y,
                      unsigned short a, unsigned short b) {
    if (x > y && a > b) {
#ifdef BAD_RANGE
        return 73u / ((x-y) - (a-b));
#else
        return 73u / ((x-y) + 2 * (a-b));
#endif
    }
    return 0;
}

static unsigned step(unsigned d, unsigned n) {
    if (n) {
#ifdef BAD_RECURSION
        return step(0, n-1);
#else
        return step(d, n-1);
#endif
    }
    return 17u / d;
}

int main(int argc, char **argv) {
    unsigned n = (unsigned)argc;
    return (int)(range(n, 1, n, 1) + step(3, n) + quanta(7, n));
}
