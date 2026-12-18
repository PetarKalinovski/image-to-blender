// Orthographic inspection of raw positions. Depth increases toward the eye.
// Each vertex has screen x,y,depth, diffuse lighting, part and lateral mm.
#include <stdint.h>
#include <math.h>

void project(int width, int height, int count, const float *v, const int32_t *tri,
             float limit, float *out) {
    for(int j=0; j<count; j++,tri+=3) {
        const float *a=v+tri[0]*6, *b=v+tri[1]*6, *c=v+tri[2]*6;
        float dx=b[0]-a[0], dy=b[1]-a[1], ex=c[0]-a[0], ey=c[1]-a[1];
        float area=dx*ey-dy*ex;
        if(fabsf(area)<1e-6f) continue;
        float h1=fabsf(area)/fmaxf(hypotf(dx-ex,dy-ey),.0001f);
        float h2=fabsf(area)/fmaxf(hypotf(ex,ey),.0001f);
        float h3=fabsf(area)/fmaxf(hypotf(dx,dy),.0001f);
        int left=fmaxf(0,ceilf(fminf(a[0],fminf(b[0],c[0]))));
        int top=fmaxf(0,ceilf(fminf(a[1],fminf(b[1],c[1]))));
        int right=fminf(width-1,floorf(fmaxf(a[0],fmaxf(b[0],c[0]))));
        int bottom=fminf(height-1,floorf(fmaxf(a[1],fmaxf(b[1],c[1]))));
        for(int y=top; y<=bottom; y++) for(int x=left; x<=right; x++){
            float u=((x-a[0])*ey-(y-a[1])*ex)/area;
            float w=(dx*(y-a[1])-dy*(x-a[0]))/area;
            float k=1-u-w;
            if(u<-.00001f||w<-.00001f||k<-.00001f) continue;
            float z=a[2]*k+b[2]*u+c[2]*w;
            float *p=out+4*(y*width+x);
            if(z<=p[0] || fabsf(a[5]*k+b[5]*u+c[5]*w)>limit) continue;
            p[0]=z;
            p[1]=a[3]*k+b[3]*u+c[3]*w;
            p[2]=fminf(k*h1,fminf(u*h2,w*h3));
            p[3]=a[4]*k+b[4]*u+c[4]*w;
        }
    }
}
