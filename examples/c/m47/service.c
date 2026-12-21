unsigned quanta(unsigned d, unsigned n) {
    if (n)
        return quanta(d,n-1);
    return 31u / d;
}
