// Interpolate front and rear projections in the receiver's packed UV space.
// Build as a small shared library. No OpenGL context or render farm required.
#include <stdint.h>
#include <math.h>
static inline int bound(float x, int size) { return (int)fminf(size - 1, fmaxf(0,x)); }
static inline void sample(const uint8_t *src,int w,int h,float u,float v,float gain,float *col){
    u=fminf(w-1.01f,fmaxf(u,0));
    v=fminf(h-1.01f,fmaxf(v,0));
    int x=u,y=v;
    float a=u-x,b=v-y;
    const uint8_t *p=src+(y*w+x)*3;
    for(int i=0;i<3;i++){
        col[i]+=gain*((1-b)*((1-a)*p[i]+a*p[3+i])+b*((1-a)*p[3*w+i]+a*p[3*w+i+3]));
    }
}
void bake(int n,const uint32_t *faces,const float *uv,const float *attrs,
          int fw,int fh,const uint8_t *front,int bw,int bh,const uint8_t *back,
          int hw,int hh,const uint8_t *head,int sw,int sh,const uint8_t *turn,int size,uint8_t *out){
    for(int fi=0;fi<n;fi++,faces+=3){
        uint32_t a=faces[0], b=faces[1], c=faces[2];
        const float *aa=attrs+14*a, *ab=attrs+14*b, *ac=attrs+14*c;
        float x0=uv[2*a]*size-.5f,y0=uv[2*a+1]*size-.5f;
        float x1=uv[2*b]*size-.5f,y1=uv[2*b+1]*size-.5f;
        float x2=uv[2*c]*size-.5f,y2=uv[2*c+1]*size-.5f;
        int xmin=bound(floorf(fminf(x0,fminf(x1,x2))),size),xmax=bound(ceilf(fmaxf(x0,fmaxf(x1,x2))),size);
        int ymin=bound(floorf(fminf(y0,fminf(y1,y2))),size),ymax=bound(ceilf(fmaxf(y0,fmaxf(y1,y2))),size);
        x1-=x0;y1-=y0;x2-=x0;y2-=y0;
        float det=x1*y2-x2*y1;
        if(fabsf(det)<1e-7f) continue;
        for(int y=ymin;y<=ymax;y++){
            for(int x=xmin;x<=xmax;x++){
                float u=((x-x0)*y2-(y-y0)*x2)/det;
                float v=((y-y0)*x1-(x-x0)*y1)/det;
                float t=1-u-v;
                if(u<-.0001f||v<-.0001f||t<-.0001f) continue;
                float q[14], col[3]={0};
                for(int k=0;k<14;k++) q[k]=t*aa[k]+u*ab[k]+v*ac[k];
                sample(front,fw,fh,q[0],q[1],q[4]*(1-q[7]),col);
                sample(back,bw,bh,q[2],q[3],(1-q[4])*(1-q[7]),col);
                if(q[7]>0){
                    sample(head,hw,hh,q[5],q[6],q[7]*q[12],col);
                    sample(turn,sw,sh,q[8],q[9],q[7]*(1-q[12])*(1-q[13]),col);
                    sample(turn,sw,sh,q[10],q[11],q[7]*(1-q[12])*q[13],col);
                }
                uint8_t *p=out+4*(y*size+x);
                for(int k=0;k<3;k++) p[k]=(uint8_t)fminf(255.f,col[k]+.5f);
                p[3]=255;
            }
        }
    }
}
