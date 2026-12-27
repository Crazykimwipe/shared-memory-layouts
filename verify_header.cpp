// Optional C++ host check of the emitted address function.
// This covers the ordinary C++ branch only. The measurements used PTX.
#include "cyclic-address.cuh"
#include <cstdio>

static unsigned advance(unsigned x) {
    const unsigned column[] = {2, 13, 41, 24, 8, 34};
    unsigned result = 0;
    for (unsigned j=0; j<6; ++j)
        if ((x >> j) & 1u) result ^= column[j];
    return result;
}

int main() {
    const unsigned mask[] = {0, 0, 0, 4, 0, 2, 1, 7};
    for (unsigned x=0; x<64; ++x) {
        const unsigned y = bank_address(x);
        if (y != (x ^ mask[x / 8]) || y >= 64 || bank_address(y) != x)
            return 1;
    }
    unsigned identity = 0, quadratic = 0;
    for (unsigned i=0; i<15; ++i) {
        for (unsigned phase=0; phase<8; ++phase) {
            unsigned a[8] = {}, b[8] = {}, ha = 0, hb = 0;
            for (unsigned lane=0; lane<8; ++lane) {
                unsigned x = 8 * phase + lane;
                for (unsigned j=0; j<i; ++j) x = advance(x);
                x ^= (13 * i + 7) % 64;
                const unsigned u = ++a[x % 8];
                const unsigned v = ++b[bank_address(x) % 8];
                if (u > ha) ha = u;
                if (v > hb) hb = v;
            }
            identity += ha;
            quadratic += hb;
            if (hb != 1) return 2;
        }
    }
    std::printf("64 indices, 120 phases, identity %u, quadratic %u\n",identity,quadratic);
    return identity == 144 && quadratic == 120 ? 0 : 3;
}
