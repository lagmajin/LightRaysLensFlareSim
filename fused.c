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
