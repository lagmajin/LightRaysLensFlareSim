// Two-plane lens integration. Keep the current output row and the two
// neighbouring source rows hot while sweeping a contiguous run of pixels.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

typedef struct {
    int dx,dy;
    float fx,fy;
} Shift;

typedef struct {
    double u,v;
    Shift back,front;
    int left;
    float edge;
} Ray;

static Shift shift(double x, double y) {
    double ix=floor(x),iy=floor(y);
    return (Shift){(int)ix,(int)iy,x-ix,y-iy};
}

static inline float sample(const float *p,int k,int stride,Shift s) {
    float a=p[k]+s.fx*(p[k+1]-p[k]);
    float b=p[k+stride]+s.fx*(p[k+stride+1]-p[k+stride]);
    return a+s.fy*(b-a);
}

static inline __attribute__((always_inline)) void span(float *restrict out,const float *restrict p,int stride,
                        Shift s,int start,int end) {
    #pragma omp simd
    for(int x=start;x<end;x++)
        out[x]+=sample(p,x+s.dx,stride,s);
}

static inline int smaller(int a,int b){return a<b?a:b;}
static inline int larger(int a,int b){return a>b?a:b;}

static inline void edge_pixel(float *out,int x,const float *bg,const float *fg,
                              int bw,int fw,const Ray *r,float alpha) {
    out[x]+=alpha*sample(fg,x+r->front.dx,fw,r->front)
           +(1.f-alpha)*sample(bg,x+r->back.dx,bw,r->back);
}

// Half-open ranges of bilinear sample origins (not source texels).
// A pair of rows is read by every vertical bilinear interpolation.
typedef struct {
    int *offset;
    int *pair;
} Runs;

static int build_runs(Runs *run,const float *image,int width,int rows) {
    run->offset=malloc(rows*sizeof(int));
    // Each new interval needs an inactive gap of at least eight origins.
    run->pair=malloc((size_t)rows*(width/8+1)*2*sizeof(int));
    if(!run->offset || !run->pair)return 0;
    int n=0;
    for(int y=0;y<rows-1;y++) {
        int last=-100;
        const float *a=image+y*width;
        run->offset[y]=n;
        for(int x=0;x<width-1;x++) {
            if(a[x]!=0||a[x+1]!=0||a[x+width]!=0||a[x+width+1]!=0) {
                if(x-last>8) {
                    run->pair[n++]=x;
                    run->pair[n++]=x+1;
                } else run->pair[n-1]=x+1;
                last=x;
            }
        }
    }
    run->offset[rows-1]=n;
    return 1;
}

static void release_runs(Runs run) {
    free(run.offset);
    free(run.pair);
}

typedef struct {
    const float *alpha;
    int *bounds;
    Runs back,front;
    int vignette;
} Layer;

static inline __attribute__((always_inline)) void sparse_spans(
        float *restrict out,const float *b,const float *f,const float *a,
        int stride,const Ray *r,int start,int end,int y,const Layer *layer) {
    int row=y+r->back.dy;
    const Runs *run=&layer->back;
    const Shift back=r->back,front=r->front;
    b+=back.dx;
    a+=front.dx;
    for(int i=run->offset[row];i<run->offset[row+1];i+=2) {
        int lo=larger(start,run->pair[i]-back.dx);
        int hi=smaller(end,run->pair[i+1]-back.dx);
        #pragma omp simd
        for(int x=lo;x<hi;x++) {
            float bg=sample(b,x,stride,back);
            float alpha=sample(a,x,stride,front);
            out[x]+=(1.f-alpha)*bg;
        }
    }
    run=&layer->front;
    row=y+r->front.dy;
    for(int i=run->offset[row];i<run->offset[row+1];i+=2) {
        int lo=larger(start,run->pair[i]-front.dx);
        int hi=smaller(end,run->pair[i+1]-front.dx);
        span(out,f,stride,front,lo,hi);
    }
}

// Premultiplied colour and coverage are interpolated at the SAME pupil point.
// Multiplying separately blurred layers would leak light through silhouettes.
static inline __attribute__((always_inline)) void layered_span(
        float *restrict out,const float *b,const float *f,const float *a,
        int stride,const Ray *r,int start,int end) {
    const Shift front=r->front,back=r->back;
    a+=front.dx;
    f+=front.dx;
    b+=back.dx;
    #pragma omp simd
    for(int x=start;x<end;x++) {
        float alpha=sample(a,x,stride,front);
        float bg_value=sample(b,x,stride,back);
        float fg_value=sample(f,x,stride,front);
        out[x]+=fg_value+(1.f-alpha)*bg_value;
    }
}

// Specialize the complete scanline so that there is no indirect call
// in the per-ray or per-pixel loop. No ISA requirement for the baseline.
#if (defined(__x86_64__) || defined(__i386__)) && defined(__GNUC__)
#define HAS_X86_TARGET 1
#else
#define HAS_X86_TARGET 0
#endif

int pupil_avx2(void) {
#if HAS_X86_TARGET
    return !!__builtin_cpu_supports("avx2");
#else
    return 0;
#endif
}

int pupil_avx512(void) {
#if HAS_X86_TARGET && !defined(__clang__)
    return !!__builtin_cpu_supports("avx512f");
#else
    return 0;
#endif
}

#define ROW_PARAMS const float *bg,const float *fg,float *out,int w,int h,int y, \
    int bw,int fw,int post,const Ray *rays,int count,double clip,Layer layer
#define ROW_ARGS bg,fg,out,w,h,y,bw,fw,post,rays,count,clip,layer

static inline __attribute__((always_inline)) int render_row(ROW_PARAMS) {
    int empty=0;
    int hits[8193]={0};
    for(int x=0;x<w;x++)out[x]=0;
    double v=clip*(2*y+1-h)/w;
    for(int i=0;i<count;i++) {
        const Ray *r=rays+i;
        int start=0,end=w;
        if(clip>0) {
            double dv=v-r->v;
            double z=1.12*1.12-dv*dv;
            if(z<=0)continue;
            double d=sqrt(z),scale=.5*w/clip;
            double lo=(r->u-d)*scale+.5*(w-1);
            double hi=(r->u+d)*scale+.5*(w-1);
            if(lo>w-1||hi<0)continue;
            if(lo>0)start=(int)ceil(lo);
            if(hi<w-1)end=(int)floor(hi)+1;
            if(start>=end)continue;
        }
        if(!layer.vignette) {
            hits[start]++;
            hits[end]--;
        }
        const float *b=bg+(y+r->back.dy)*bw;
        const float *f=fg+(y+r->front.dy)*fw;
        if(layer.alpha) {
            int row=y+r->front.dy;
            if(layer.back.offset) {
                sparse_spans(out,b,f,layer.alpha+row*fw,bw,r,start,end,y,&layer);
                continue;
            }
            int lo=layer.bounds[2*row]-r->front.dx;
            int hi=layer.bounds[2*row+1]-r->front.dx;
            if(hi<=start||lo>=end||lo>=hi) {
                span(out,b,bw,r->back,start,end);
            } else {
                int l=larger(lo,start),rt=smaller(hi,end);
                span(out,b,bw,r->back,start,l);
                layered_span(out,b,f,layer.alpha+row*fw,bw,r,l,rt);
                span(out,b,bw,r->back,rt,end);
            }
            continue;
        }
        int l=r->left,rt=l+post;
        span(out,b,bw,r->back,start,smaller(end,l));
        span(out,f,fw,r->front,larger(start,l+1),smaller(end,rt));
        span(out,b,bw,r->back,larger(start,rt+1),end);
        if(start<=l&&l<end)edge_pixel(out,l,b,f,bw,fw,r,r->edge);
        if(start<=rt&&rt<end)edge_pixel(out,rt,b,f,bw,fw,r,1.f-r->edge);
    }
    if(layer.vignette) {
        for(int x=0;x<w;x++)out[x]/=count;
        return 0;
    }
    int n=0;
    for(int x=0;x<w;x++){
        n+=hits[x];
        if(n)out[x]/=n;
        else empty=1;
    }
    return empty;
}

static int baseline(ROW_PARAMS) {
    return render_row(ROW_ARGS);
}

#if HAS_X86_TARGET
__attribute__((target("avx2")))
static int wide(ROW_PARAMS) {
    return render_row(ROW_ARGS);
}
#if !defined(__clang__)
__attribute__((target("avx512f,prefer-vector-width=512")))
static int experimental(ROW_PARAMS) {
    return render_row(ROW_ARGS);
}
#endif
#endif

// Each row of the ray table contains pupil x,y and signed image offsets
// (far x,y, near x,y). The Python binding supplies contiguous planar buffers.
int pupil_integrate(const float *bg,const float *fg,float *dst,int w,int h,int pad,
          int post,double center,double backshift,const double *data,
          int count,double clip,int threads,int vectorize,const float *alpha) {
    if((vectorize&8) && !pupil_avx512())return 5;
    if(w<1||w>8192||h<1||h>8192||pad<2||pad>1024||post<2||post>8192||
       !(center>=-w&&center<=2*w)||!(fabs(backshift)<pad)||
       !(clip>=0&&clip<=1)||count<1||count>1048576||threads<1||threads>64)
        return 1;
    if(alpha && post+3!=w+2*pad)return 1;
    Ray *rays=malloc(sizeof(Ray)*count);
    if(!rays)return 2;
    for(int i=0;i<count;i++) {
        const double *a=data+6*i;
        if(!(a[0]*a[0]+a[1]*a[1]<=1.000001&&fabs(a[2]+backshift)<pad-1
             &&fabs(a[3])<pad-1&&fabs(a[4])<pad-1&&fabs(a[5])<pad-1)) {
            free(rays);
            return 3;
        }
        double left=alpha?center-.5*w-a[4]:center-.5*post-a[4];
        if(alpha && !(fabs(left)<pad-1)) {
            free(rays);
            return 3;
        }
        int l=(int)floor(left+.5);
        rays[i]=(Ray){a[0],a[1],shift(pad+backshift+a[2],pad+a[3]),
                      shift((alpha?pad:1)-left,pad+a[5]),l,l-left+.5};
    }
    int bw=w+2*pad,fw=post+3,empty=0;
    // Bit 2 counts blocked rays as zero radiance.
    Layer layer={.alpha=alpha,.vignette=vectorize&4};
    // Bit 0 selects AVX2 where available. Bit 1 enables exact sparse traversal.
    if(alpha && (vectorize&2)) {
        if(!build_runs(&layer.back,bg,bw,h+2*pad)||
           !build_runs(&layer.front,fg,fw,h+2*pad)) {
            release_runs(layer.back);
            release_runs(layer.front);
            free(rays);
            return 2;
        }
    } else if(alpha) {
        int rows=h+2*pad;
        layer.bounds=malloc(2*rows*sizeof(int));
        if(!layer.bounds) {free(rays);return 2;}
        for(int j=0;j<rows-1;j++) {
            int lo=bw,hi=0;
            for(int x=0;x<bw;x++) {
                if(alpha[j*bw+x]>0||alpha[(j+1)*bw+x]>0) {
                    lo=smaller(x-1,lo);
                    hi=x+1;
                }
            }
            layer.bounds[2*j]=lo;
            layer.bounds[2*j+1]=hi;
        }
    }
    int (*scan)(ROW_PARAMS)=baseline;
#if HAS_X86_TARGET
    if((vectorize&1) && pupil_avx2())scan=wide;
#if !defined(__clang__)
    if(vectorize&8)scan=experimental;
#endif
#else
    (void)vectorize;
#endif
    #pragma omp parallel for schedule(static) num_threads(threads) reduction(|:empty)
    for(int y=0;y<h;y++) {
        float *out=dst+y*w;
        empty|=scan(ROW_ARGS);
    }
    free(rays);
    free(layer.bounds);
    release_runs(layer.back);
    release_runs(layer.front);
    return empty?4:0;
}
