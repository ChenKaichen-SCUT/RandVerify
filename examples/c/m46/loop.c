unsigned running(unsigned x, unsigned y, unsigned n) {
    unsigned z = 3u*x + 5u*y + 7u;
    while (n) {
        --n;
        if (n & 1u) {
            x += y;
            z += 3u*y;
        } else {
            y += x;
#ifdef BROKEN_LOOP
            z += 4u*x;
#else
            z += 5u*x;
#endif
        }
    }
    return 51u / (z - 3u*x - 5u*y);
}
