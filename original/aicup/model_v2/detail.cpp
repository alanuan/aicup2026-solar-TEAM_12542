// Compute photometrically normalized spot, grid-disruption and local texture evidence.
#include <algorithm>
#include <array>
#include <cmath>
#include <vector>
#include <cstdint>
struct Raster {
    int w,h;
    std::vector<float> v, sum;
    Raster(const uint8_t* pix,int ww,int hh):w(ww),h(hh),v(w*h),sum((w+1)*(h+1)) {
        for(int y=0;y<h;++y){float row=0;for(int x=0;x<w;++x){v[y*w+x]=pix[y*w+x]/255.f;row+=v[y*w+x];
            sum[(y+1)*(w+1)+x+1]=sum[y*(w+1)+x+1]+row;}}
    }
    float at(int x,int y) const {return v[std::clamp(y,0,h-1)*w+std::clamp(x,0,w-1)];}
    float avg(int x,int y,int r)const{
        x=std::clamp(x,0,w-1); y=std::clamp(y,0,h-1);
        int a=std::max(0,x-r),b=std::min(w,x+r+1),c=std::max(0,y-r),d=std::min(h,y+r+1),s=w+1;
        return (sum[d*s+b]-sum[c*s+b]-sum[d*s+a]+sum[c*s+a])/((b-a)*(d-c));
    }
};
static float quant(std::vector<float> v,double q){
    if(v.empty())return 0;int k=int(q*(v.size()-1));std::nth_element(v.begin(),v.begin()+k,v.end());return v[k];
}
static int period(const Raster& g,bool xaxis) {
    int n=xaxis?g.w:g.h;std::vector<float> energy(n,0);
    for(int y=3;y<g.h-3;y+=2)for(int x=3;x<g.w-3;x+=2){
        int i=xaxis?x:y;
        if(xaxis)energy[i]+=std::abs(g.at(x-1,y)-g.at(x+1,y));
        else energy[i]+=std::abs(g.at(x,y-1)-g.at(x,y+1));
    }
    for(int i=2;i<n-2;i+=2)energy[i]=(energy[i-1]+energy[i+1])*.5f;
    float avg=0;for(float z:energy)avg+=z/n;for(float&z:energy)z-=avg;
    int best=n/8;float score=-2;
    for(int d=std::max(5,n/16);d<=n/4;++d){
        float aa=0,bb=0,ab=0;for(int i=5;i<n-d-5;++i){float a=energy[i],b=energy[i+d];aa+=a*a;bb+=b*b;ab+=a*b;}
        float c=ab/std::sqrt(aa*bb+1e-6f);if(c>score){score=c;best=d;}
    }
    return best;
}
// Each grid tile contributes its strongest response for each channel. Summaries retain
// rare large marks even when their absolute contrast is weaker than a neighbouring grid.
extern "C" void signature(const uint8_t* data,int count,int w,int h,float* out){
 for(int k=0;k<count;++k){
    Raster g(data+k*w*h,w,h);int px=period(g,true),py=period(g,false);
    constexpr int channels=18, tiles=6*10;
    std::array<std::array<float,tiles>,channels> block{};
    std::vector<float> vals;float zeros=0,white=0;
    for(int y=2;y<h-2;y+=2)for(int x=2;x<w-2;x+=2){
        float center=g.at(x,y); zeros+=center<.045f;white+=center>.98f;vals.push_back(center);
        if(g.avg(x,y,2)<.055)continue;
        int tile=std::min(5,6*x/w)+6*std::min(9,10*y/h);
        for(int r=1;r<=4;++r){
            float inner=std::min({center,g.at(x-r,y),g.at(x+r,y),g.at(x,y-r),g.at(x,y+r),
                                  g.at(x-r,y-r),g.at(x+r,y+r),g.at(x+r,y-r),g.at(x-r,y+r)});
            int d=2*r+3;std::array<float,8> ring={g.avg(x-d,y,1),g.avg(x+d,y,1),g.avg(x,y-d,1),g.avg(x,y+d,1),
                    g.avg(x-d,y-d,1),g.avg(x+d,y+d,1),g.avg(x+d,y-d,1),g.avg(x-d,y+d,1)};
            std::sort(ring.begin(),ring.end());float surround=(ring[2]+ring[3]+ring[4]+ring[5])*.25f;
            block[r-1][tile]=std::max(block[r-1][tile],inner-surround);
            block[r+3][tile]=std::max(block[r+3][tile],g.avg(x,y,r)-surround);
        }
        std::array<float,8> offset{};int j=0;
        for(auto d:std::array<std::array<int,2>,8>{{{px,0},{-px,0},{0,py},{0,-py},{px,py},{px,-py},{-px,py},{-px,-py}}}){
            int xx=x+d[0],yy=y+d[1];if(xx<2 || yy<2 || xx>=w-2 || yy>=h-2) continue;
            offset[j++]=g.avg(xx,yy,2);
        }
        if(j){
            std::sort(offset.begin(),offset.begin()+j);float bg=offset[j/2];
            block[8][tile]=std::max(block[8][tile],g.avg(x,y,2)-bg);
            block[9][tile]=std::max(block[9][tile],bg-g.avg(x,y,2));
        }
        float dx=std::abs(g.at(x-1,y)-g.at(x+1,y)),dy=std::abs(g.at(x,y-1)-g.at(x,y+1));
        float dia=std::abs(g.at(x-1,y-1)-g.at(x+1,y+1)),dib=std::abs(g.at(x+1,y-1)-g.at(x-1,y+1));
        block[10][tile]+=std::abs(dia-dib);block[11][tile]+=std::min(dx,dy);block[12][tile]+=dx;block[13][tile]+=dy;
        block[14][tile]=std::max(block[14][tile],g.avg(x,y,3)-g.avg(x,y,10));
        block[15][tile]=std::max(block[15][tile],g.avg(x,y,8));
        block[16][tile]=std::max(block[16][tile],g.avg(x,y,12)-g.avg(x,y,23));
        block[17][tile]+=std::abs(g.avg(x,y,1)-g.avg(x,y,5));
    }
    float* dest=out+k*(channels*7+6);
    for(int n=0;n<channels;++n){
        auto& a=block[n];std::sort(a.begin(),a.end());float *p=dest+n*7;
        p[0]=a[30];p[1]=a[50];p[2]=a[55];p[3]=a[57];p[4]=a[59];
        p[5]=a[59]-a[50];p[6]=(a[59]-a[50])/(.008f+a[50]-a[20]);
    }
    dest[126]=quant(vals,.5);dest[127]=quant(vals,.95)-quant(vals,.05);dest[128]=white/vals.size();
    dest[129]=zeros/vals.size();dest[130]=px/float(w);dest[131]=py/float(h);
 }
}
