typedef unsigned (*operation)(unsigned);

static unsigned ratio(unsigned d) { return 41u / d; }
static unsigned residue(unsigned d) { return 31u % d; }
static operation const operations[] = {ratio, residue};

static unsigned apply(operation op, unsigned d) {
    return op(d);
}

static unsigned offset(unsigned d) { return 23u / d; }
static operation slot = offset;

unsigned dispatch(unsigned which, unsigned short x, unsigned short y) {
    unsigned d = (unsigned)x + 1u;
    unsigned result = apply(operations[which & 1u], d);
#ifdef BAD_SLOT
    result += slot(0);
#else
    result += slot(d);
#endif
    if (x > y)
        result += 53u / (x - y);
    return result;
}

#ifdef ESCAPE
operation expose(void) { return ratio; }
#endif
