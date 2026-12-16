// Fused linear HDR shutter gather and display quantization.
#include <math.h>
#include <stdint.h>
#include <string.h>

static inline float grid(const float *p, int w, float a, float b) {
    return p[0]*((1-a)*(1-b)) + p[1]*(a*(1-b))
         + p[w]*((1-a)*b) + p[w+1]*(a*b);
}

// Maps are [sample][axis][h/4+1][w/4+1]. Adjacent grid cells share endpoints.
void gather(float *out, const float *src, const float *maps, int h, int w,
            int sh, int sw, int count, float scale, int threads) {
    int stride=w/4+1, plane=stride*(h/4+1);
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int y=0;y<h;y++) {
        for (int x=0;x<w;x++) {
            float sum[3]={0};
            float a=(x&3)*.25f, b=(y&3)*.25f;
            const float *p=maps+(y/4)*stride+x/4;
            for (int k=0;k<count;k++) {
                const float *m=p+2*k*plane;
                // OpenCV's bilinear table has 32 phases per axis.
                int u=(int)lrintf(grid(m,stride,a,b)*32);
                int v=(int)lrintf(grid(m+plane,stride,a,b)*32);
                float f=(u&31)/32.f, g=(v&31)/32.f;
                int i=(u-(u&31))/32, j=(v-(v&31))/32;
                if ((unsigned)i>=(unsigned)sw) i=(i%sw+sw)%sw;
                if ((unsigned)j>=(unsigned)sh) j=(j%sh+sh)%sh;
                int next=(i+1==sw ? 0 : i+1)*3;
                const float *r=src+3*j*sw, *s=j+1==sh?src:r+3*sw;
                float aa=(1-f)*(1-g), ab=f*(1-g), ba=(1-f)*g, bb=f*g;
                for (int c=0;c<3;c++)
                    sum[c]+=r[3*i+c]*aa+r[next+c]*ab+s[3*i+c]*ba+s[next+c]*bb;
            }
            for (int c=0;c<3;c++) out[(y*w+x)*3+c]+=scale*sum[c];
        }
    }
}

// A monotone tone curve has at most one code transition per table bin.
// The threshold disambiguates the two codes without per-channel pow().
void encode(uint8_t *out, const float *src, int n, float samples,
            const uint8_t *codes, const uint32_t *cut, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for(int i=0;i<n;i++) {
        float z=src[i]/samples;
        uint32_t bits;
        memcpy(&bits,&z,4);
        if (!(z>0)) bits=0;
        unsigned index=bits>>16;
        out[i]=codes[index]+(bits>=cut[index]);
    }
}

// Three contiguous planes: sky+core, sky+halo and unit-gain ghost.
void develop(uint8_t *out, const float *src, int n, float gain, float scatter,
             const uint8_t *codes, const uint32_t *cut, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i=0;i<n;i++) {
        float z=(1-scatter)*src[i]+scatter*src[i+n]+gain*src[i+2*n];
        uint32_t bits;
        memcpy(&bits,&z,4);
        if (!(z>0)) bits=0;
        unsigned index=bits>>16;
        out[i]=codes[index]+(bits>=cut[index]);
    }
}

// Three response values for one color channel, encoded in one 32-bit word.
// The table includes gain and scatter, so the hot loop has no multiplies.
void develop_packed(uint8_t *out, const uint32_t *src, int n, const float *table,
                    const uint8_t *codes, const uint32_t *cut, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i=0;i<n;i++) {
        uint32_t word=src[i];
        float z=table[word&2047]+table[2048+((word>>11)&2047)]+table[4096+(word>>22)];
        uint32_t bits;
        memcpy(&bits,&z,4);
        unsigned index=bits>>16;
        out[i]=codes[index]+(bits>=cut[index]);
    }
}

// Code zero denotes exact zero. Reserve 31 exponent bands plus one partial band.
static inline uint32_t quantize(float x,int shift,int bias,int maxcode) {
    uint32_t bits;
    memcpy(&bits,&x,4);
    int q=(int)((bits+(1u<<(shift-1)))>>shift)-(bias<<(23-shift))+1;
    if (!(x>0)) return 0;
    if (q<1) return x>=ldexpf(1.f,bias-128);
    return q>maxcode ? maxcode : q;
}

void pack_response(uint32_t *out, const float *src, int n, int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i=0;i<n;i++)
        out[i]=quantize(src[i],17,111,2047)
             | (quantize(src[i+n],17,111,2047)<<11)
             | (quantize(src[i+2*n],18,97,1023)<<22);
}
