// Trace the triplet's shared reflection tree in small, compacted ray batches.
// All intersection and energy arithmetic is double precision.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>

#define CAP 128
#define DEPTH 24

typedef struct {
    double x[CAP],y[CAP],z[CAP],dx[CAP],dy[CAP],dz[CAP],power[CAP];
} Batch;

typedef struct {
    double x[CAP],y[CAP],z[CAP],nx[CAP],ny[CAP],nz[CAP],ci[CAP],ct[CAP];
    double t[CAP],det[CAP];
} Hits;

typedef struct { Batch pass,bounce; } Branch;

typedef void (*Intersect)(const Batch *,Hits *,int,double,double,double,double);

// Squared radius and the cap sign are shared by the whole bundle.
static inline __attribute__((always_inline))
void intersections(const Batch *restrict in,Hits *restrict h,int count,
                   double vertex,double radius,double forward,double eta) {
    const double factor=forward/radius;
    const double sign=radius>0?forward:-forward;
    #pragma omp simd
    for(int k=0;k<count;k++) {
        double x=in->x[k],y=in->y[k],z=in->z[k];
        double dx=in->dx[k],dy=in->dy[k],dz=in->dz[k];
        double oz=z-vertex-radius;
        double b=x*dx+y*dy+oz*dz;
        double det=b*b-(x*x+y*y+oz*oz-radius*radius);
        double t=-b-sign*sqrt(det>0?det:0);
        x+=t*dx;
        y+=t*dy;
        z+=t*dz;
        double nx=x*factor,ny=y*factor,nz=(z-vertex-radius)*factor;
        double cosine=-(dx*nx+dy*ny+dz*nz);
        double ci=cosine<0?0:(cosine>1?1:cosine);
        double disc=1-eta*eta*(1-ci*ci);
        h->ci[k]=ci;
        h->ct[k]=sqrt(disc>0?disc:0);
        h->x[k]=x; h->y[k]=y; h->z[k]=z;
        h->nx[k]=nx; h->ny[k]=ny; h->nz[k]=nz;
        h->det[k]=det; h->t[k]=t;
    }
}

static void portable(const Batch *a,Hits *b,int n,double v,double r,double f,double eta) {
    intersections(a,b,n,v,r,f,eta);
}

#if defined(__x86_64__) && defined(__GNUC__)
__attribute__((target("avx2")))
static void vectorized(const Batch *a,Hits *b,int n,double v,double r,double f,double eta) {
    intersections(a,b,n,v,r,f,eta);
}
__attribute__((target("avx512f,prefer-vector-width=512")))
static void wide(const Batch *a,Hits *b,int n,double v,double r,double f,double eta) {
    intersections(a,b,n,v,r,f,eta);
}
int bundle_avx512(void) { return !!__builtin_cpu_supports("avx512f"); }
int bundle_avx2(void) { return !!__builtin_cpu_supports("avx2"); }
#else
int bundle_avx512(void) { return 0; }
int bundle_avx2(void) { return 0; }
#endif

typedef struct {
    const int32_t *nodes;
    const double *surfaces,*media,*tables,*normals;
    double *image;
    int32_t *lit;
    int used;
    int width,height,blades,table_steps;
    double stop,inner2,outer2,scale,sensor;
    Branch *stack;
    Hits hits;
    Intersect intersect;
} Scene;

static inline void store(Batch *dst,int i,double x,double y,double z,
                         double dx,double dy,double dz,double p) {
    dst->x[i]=x; dst->y[i]=y; dst->z[i]=z;
    dst->dx[i]=dx; dst->dy[i]=dy; dst->dz[i]=dz;
    dst->power[i]=p;
}

static void deposit(Scene *s,const Batch *in,int n) {
    for(int i=0;i<n;i++) {
        double t=(s->sensor-in->z[i])/in->dz[i];
        double u=(in->x[i]+t*in->dx[i])*s->scale+s->width*.5;
        double v=(in->y[i]+t*in->dy[i])*s->scale+s->height*.5;
        if(!(u>-1 && u<s->width && v>-1 && v<s->height)) continue;
        int x=(int)floor(u),y=(int)floor(v);
        for(int j=0;j<2;j++) for(int k=0;k<2;k++) {
            if((unsigned)(x+k)<(unsigned)s->width && (unsigned)(y+j)<(unsigned)s->height)
            {
                int pixel=(y+j)*s->width+x+k;
                double value=in->power[i]*(1-fabs(u-x-k))*(1-fabs(v-y-j));
                // All contributions are nonnegative. A pixel leaves zero at most once.
                if(value>0) {
                    if(s->image[pixel]==0) s->lit[s->used++]=pixel;
                    s->image[pixel]+=value;
                }
            }
        }
    }
}

static void visit(Scene *s,const Batch *in,int n,int id,int depth) {
    if(!n || id==-2) return;
    if(id==-1) { deposit(s,in,n); return; }
    const int32_t *node=s->nodes+id*4;
    int i=node[0],forward=node[1],pass=node[2],bounce=node[3];
    const double *surface=s->surfaces+3*i;
    double vertex=surface[0],r=surface[1],limit2=surface[2]*surface[2];
    Batch *a=&s->stack[depth].pass,*b=&s->stack[depth].bounce;
    int na=0,nb=0;
    if(r==0) {
        for(int k=0;k<n;k++) {
            double t=(vertex-in->z[k])/in->dz[k];
            double x=in->x[k]+t*in->dx[k],y=in->y[k]+t*in->dy[k];
            double d2=x*x+y*y;
            if(!(t>=0 && d2<=limit2 && d2<=s->outer2)) continue;
            if(d2>s->inner2) {
                int j=0;
                for(;j<s->blades;j++)
                    if(x*s->normals[2*j]+y*s->normals[2*j+1]>s->stop) break;
                if(j!=s->blades) continue;
            }
            store(a,na++,x,y,in->z[k]+t*in->dz[k],in->dx[k],in->dy[k],in->dz[k],in->power[k]);
        }
    } else {
        double ni=s->media[i+(forward<0)],nt=s->media[i+(forward>0)];
        double eta=ni/nt;
        const double *table=s->tables+i*(s->table_steps+1);
        Hits *h=&s->hits;
        s->intersect(in,h,n,vertex,r,forward,eta);
        for(int k=0;k<n;k++) {
            double x=h->x[k],y=h->y[k],z=h->z[k];
            if(!(h->det[k]>=0 && h->t[k]>=-1e-9 && x*x+y*y<=limit2)) continue;
            double ci=h->ci[k],ct=h->ct[k];
            // Film reciprocity: the air-side angle indexes both directions.
            double u=(ni==1?ci:ct)*s->table_steps;
            int lo=(int)u;
            if(lo>=s->table_steps) lo=s->table_steps-1;
            double R=table[lo]+(u-lo)*(table[lo+1]-table[lo]);
            double dx=in->dx[k],dy=in->dy[k],dz=in->dz[k];
            double nx=h->nx[k],ny=h->ny[k],nz=h->nz[k],p=in->power[k];
            if(pass!=-2 && R<1) {
                double shift=eta*ci-ct;
                double vz=eta*dz+shift*nz;
                if(vz*forward>1e-8)
                    store(a,na++,x,y,z,eta*dx+shift*nx,eta*dy+shift*ny,vz,p*(1-R));
            }
            if(bounce!=-2 && R>0) {
                double vz=dz+2*ci*nz;
                if(-vz*forward>1e-8)
                    store(b,nb++,x,y,z,dx+2*ci*nx,dy+2*ci*ny,vz,p*R);
            }
        }
    }
    if(na) visit(s,a,na,pass,depth+1);
    if(nb) visit(s,b,nb,bounce,depth+1);
}

// The Python wrapper constructs all arrays and limits sizes before entry.
int trace_sparse(double *image,int32_t *lit,double *total,const double *rgb,int width,int height,const double *x,const double *y,int count,
                 const double *direction,const int32_t *nodes,int node_count,
                 const double *surfaces,const double *media,const double *tables,int steps,
                 const double *normals,int blades,double stop,double outer,double scale,
                 double sensor,int simd) {
    if(node_count<1 || node_count>256 || steps<1) return -1;
    int depth[256]={0};
    for(int i=0;i<node_count;i++) {
        const int32_t *node=nodes+4*i;
        if(node[0]<0 || node[0]>=7 || (node[1]!=1 && node[1]!=-1)) return -1;
        for(int j=2;j<4;j++) {
            int child=node[j];
            if(child< -2 || child>=node_count) return -1;
            if(child>=0) {
                if(child<=i || depth[child] || depth[i]+1>=DEPTH) return -1;
                depth[child]=depth[i]+1;
            }
        }
    }
    Scene s={.nodes=nodes,.surfaces=surfaces,.media=media,.tables=tables,.normals=normals,
             .image=image,.lit=lit,.width=width,.height=height,.blades=blades,.table_steps=steps,
             .stop=stop,.inner2=stop*stop,.outer2=outer*outer,.scale=scale,.sensor=sensor,
             .intersect=portable};
#if defined(__x86_64__) && defined(__GNUC__)
    if(simd==1 && bundle_avx2()) s.intersect=vectorized;
    if(simd==2) {
        if(!bundle_avx512()) return -3;
        s.intersect=wide;
    }
#else
    if(simd==2) return -3;
#endif
    s.stack=malloc(DEPTH*sizeof(Branch));
    if(!s.stack) return -2;
    Batch src;
    for(int k=0;k<count;k+=CAP) {
        int n=count-k<CAP?count-k:CAP;
        for(int j=0;j<n;j++)
            store(&src,j,x[k+j],y[k+j],0,direction[0],direction[1],direction[2],1);
        visit(&s,&src,n,0,0);
    }
    for(int i=0;i<s.used;i++) {
        int64_t pixel=lit[i];
        for(int c=0;c<3;c++) total[3*pixel+c]+=image[pixel]*rgb[c];
        image[pixel]=0;
    }
    free(s.stack);
    return 0;
}
