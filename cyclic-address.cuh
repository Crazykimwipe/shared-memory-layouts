#ifdef __CUDACC__
__host__ __device__
#endif
static inline unsigned bank_address(unsigned x) {
    unsigned s = x >> 3;
    unsigned h = ((s >> 1) & (s >> 2) & 1u)
               | (((s & 1u) & (s >> 2)) << 1)
               | (((s & 1u) & (s >> 1)) << 2);
    x ^= h;
    return x;
}
