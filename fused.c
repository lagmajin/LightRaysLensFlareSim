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

// CPU dispatch stays outside the AVX2 translation region.
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>
int has_avx2(void) { return !!__builtin_cpu_supports("avx2"); }

__attribute__((target("avx2")))
static void develop_block(uint8_t *out, const float *src, const uint32_t *packed,
                          const float *table, const int *lut, int n, int begin, int end,
                          float gain, float scatter) {
    const __m256i mask=_mm256_set1_epi32(2047);
    for (int i=begin;i<end;i+=8) {
        __m256 z;
        if (packed) {
            __m256i v=_mm256_loadu_si256((const __m256i *)(packed+i));
            __m256 a=_mm256_i32gather_ps(table,_mm256_and_si256(v,mask),4);
            __m256 b=_mm256_i32gather_ps(table+2048,_mm256_and_si256(_mm256_srli_epi32(v,11),mask),4);
            __m256 c=_mm256_i32gather_ps(table+4096,_mm256_srli_epi32(v,22),4);
            z=_mm256_add_ps(_mm256_add_ps(a,b),c);
        } else {
            __m256 a=_mm256_mul_ps(_mm256_set1_ps(1-scatter),_mm256_loadu_ps(src+i));
            __m256 b=_mm256_mul_ps(_mm256_set1_ps(scatter),_mm256_loadu_ps(src+i+n));
            __m256 c=_mm256_mul_ps(_mm256_set1_ps(gain),_mm256_loadu_ps(src+i+2*n));
            z=_mm256_add_ps(_mm256_add_ps(a,b),c);
        }
        __m256i bits=_mm256_castps_si256(_mm256_max_ps(z,_mm256_setzero_ps()));
        __m256i entry=_mm256_i32gather_epi32(lut,_mm256_srli_epi32(bits,16),4);
        __m256i lo=_mm256_and_si256(bits,_mm256_set1_epi32(65535));
        __m256i cut=_mm256_and_si256(entry,_mm256_set1_epi32(131071));
        __m256i code=_mm256_srli_epi32(entry,17);
        __m256i result=_mm256_add_epi32(code,_mm256_add_epi32(_mm256_set1_epi32(1),
                                                  _mm256_cmpgt_epi32(cut,lo)));
        __m128i shorts=_mm_packus_epi32(_mm256_castsi256_si128(result),_mm256_extracti128_si256(result,1));
        _mm_storel_epi64((__m128i *)(out+i),_mm_packus_epi16(shorts,shorts));
    }
}

void develop_vector(uint8_t *out,const float *src,const uint32_t *packed,const float *table,
                    const int *lut,int n,float gain,float scatter,int threads) {
    #pragma omp parallel for schedule(static) num_threads(threads)
    for (int i=0;i<n/8;i+=1024) {
        int end=(n/8-i<1024 ? n/8 : i+1024)*8;
        develop_block(out,src,packed,table,lut,n,i*8,end,gain,scatter);
    }
    for (int i=n/8*8;i<n;i++) {
        float z;
        if (packed) {
            uint32_t v=packed[i];
            z=table[v&2047]+table[2048+((v>>11)&2047)]+table[4096+(v>>22)];
        } else z=(1-scatter)*src[i]+scatter*src[i+n]+gain*src[i+2*n];
        uint32_t bits;
        memcpy(&bits,&z,4);
        if (!(z>0)) bits=0;
        int entry=lut[bits>>16];
        out[i]=(entry>>17)+((bits&65535)>=(entry&131071u));
    }
}
#else
int has_avx2(void) { return 0; }
#endif

// Centered cubic interpolation plus optional positively homogeneous ReLU residual.
#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2")))
void midpoint8(float *out,const float *a,const float *b,const float *c,const float *d,
               const float *weights,int n) {
    int i=0;
    __m256 zero=_mm256_setzero_ps();
    for (;i<=n-8;i+=8) {
        __m256 left=_mm256_loadu_ps(b+i), right=_mm256_loadu_ps(c+i);
        __m256 x=_mm256_sub_ps(_mm256_loadu_ps(a+i),left);
        __m256 y=_mm256_sub_ps(right,left);
        __m256 z=_mm256_sub_ps(_mm256_loadu_ps(d+i),right);
        __m256 base=_mm256_sub_ps(_mm256_mul_ps(_mm256_add_ps(left,right),_mm256_set1_ps(.5f)),
                                  _mm256_mul_ps(_mm256_add_ps(x,z),_mm256_set1_ps(.0625f)));
        __m256 residual=zero;
        if (weights) {
            for(int j=0;j<8;j++) {
                __m256 h=_mm256_add_ps(_mm256_mul_ps(x,_mm256_set1_ps(weights[j])),
                                       _mm256_mul_ps(y,_mm256_set1_ps(weights[j+8])));
                h=_mm256_add_ps(h,_mm256_mul_ps(z,_mm256_set1_ps(weights[j+16])));
                residual=_mm256_add_ps(residual,_mm256_mul_ps(_mm256_max_ps(h,zero),
                                                           _mm256_set1_ps(weights[j+24])));
            }
        }
        _mm256_storeu_ps(out+i,_mm256_max_ps(zero,_mm256_add_ps(base,residual)));
    }
    // Python sends only whole eight-lane blocks.
}
#endif
