// Vertical pupil strips. Each ray either hits the near post or the far facade.
// Input is a column-major vertical RGB integral with a zero row at the top.
#include <math.h>
#include <stddef.h>
static inline void gather(const double *src, int stride, double x, double y,
                          double radius, double low, double high, double weight, double sum[3]) {
    int ix=(int)x;
    double fx=x-ix;
    double a=y+radius*low, b=y+radius*high;
    int ia=(int)a, ib=(int)b;
    double fa=a-ia, fb=b-ib;
    const double *p=src+3*(ix*stride+ia), *q=src+3*(ix*stride+ib);
    for(int k=0;k<3;k++){
        int j=3*stride+k;
        double l=q[k]+fb*(q[k+3]-q[k])-p[k]-fa*(p[k+3]-p[k]);
        double r=q[j]+fb*(q[j+3]-q[j])-p[j]-fa*(p[j+3]-p[j]);
        sum[k]+=weight*(l+fx*(r-l))/radius;
    }
}

void bokeh(const double *far, const double *near, float *out,
           int w,int h,int pad, int post_width, double center, double backshift,
           double rf,double rn,const double *bounds,int n,double clip,int threads) {
    if(h!=540)return;
    int stride=h+2*pad+1;
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int x=0;x<w;x++){
        double u=clip*(2*x+1-w)/w;
        double col[540][3]={{0}},area[540]={0};
        for(int i=0;i<n;i++){
            double t=(2*i+1.)/n-1;
            double z=1.12*1.12-(t-u)*(t-u);
            if(z<=0)continue;
            double half=sqrt(z);
            double px=x-center+rn*t+post_width*.5;
            double edge=fmin(px,post_width-px);
            // Integrate coverage across a strip, including a one-pixel sensor footprint.
            double weight=fmin(1,fmax(0,.5+edge/fmax(1,-2*rn/n)));
            for(int y=0;y<h;y++){
                double v=clip*(2*y+1-h)/w;
                double lo=fmax(bounds[2*i],v-half),hi=fmin(bounds[2*i+1],v+half);
                if(hi<=lo)continue;
                area[y]+=hi-lo;
                if(weight>0)
                    gather(near,stride,fmin(post_width,fmax(0,px))+1,y+pad+.5,rn,lo,hi,weight,col[y]);
                if(weight<1)
                    gather(far,stride,x+pad+backshift+rf*t,y+pad+.5,rf,lo,hi,1-weight,col[y]);
            }
        }
        for(int y=0;y<h;y++)
            for(int k=0;k<3;k++)out[3*(y*w+x)+k]=(float)(col[y][k]/area[y]);
    }
}
