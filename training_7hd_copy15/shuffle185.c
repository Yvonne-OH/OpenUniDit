// Apply CPython Random._randbelow(n) to an existing stream of MT words.
// Offline CPU planner only. Stop before consuming any word of the next shuffle.
#include <stdint.h>
uint32_t perm185(int32_t *a, uint32_t *len, const uint32_t *words, uint32_t count) {
    uint32_t n=*len, i=0;
    while(n>1 && i<count) {
        uint32_t j=words[i++] >> __builtin_clz(n);
        if(j<n) {
            int32_t t=a[n-1]; a[n-1]=a[j]; a[j]=t; --n;
        }
    }
    *len=n; return i;
}
