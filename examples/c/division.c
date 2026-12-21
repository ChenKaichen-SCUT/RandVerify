extern int nondet_int(void);

int main(void) {
    int d = nondet_int();
#ifdef FIXED
    if (d == 0)
        return 0;
#endif
    return 12 / d;
}
