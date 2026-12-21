struct Box {
    unsigned bins[2];
    unsigned tag;
};

static unsigned rate(unsigned x, unsigned y) {
#ifdef BROKEN_RATE
    unsigned fee = 42u / (2u * (x + 2u*y));
#else
    unsigned fee = 42u / (x + 2u*y);
#endif
    (void)fee;
    return 3u*x + 6u*y;
}

static void save(struct Box *box, unsigned x, unsigned y) {
    box->bins[1] = 3u*x + 6u*y;
}

static unsigned pull(struct Box *box) {
    return 77u / box->bins[1];
}

unsigned account(struct Box *box, unsigned x, unsigned y) {
    if (!(x + 2u*y))
        return 0u;
    unsigned result = 63u / rate(x,y);
    save(box,x,y);
    box->tag = 0u;
    result += 33u / box->bins[1];
    box->bins[1] = 3u*x + 6u*y;
    box->bins[0] = 0u;
#ifdef BROKEN_STORE
    box->bins[1] = 0u;
#endif
    return result + pull(box);
}
