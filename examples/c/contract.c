static unsigned scale(unsigned value, unsigned divisor) {
    return value / divisor;
}

unsigned compute(unsigned value, unsigned x, unsigned y, unsigned z) {
    unsigned check = x * (y + z);
    if (check == 0u)
        return 0u;
    return scale(value, x * y + x * z);
}
