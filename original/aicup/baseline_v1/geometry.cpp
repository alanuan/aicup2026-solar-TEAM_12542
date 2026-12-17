// Connected components and convex panel proposals, in the input raster's coordinates.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

struct Pt { float x, y; };
static float cross(Pt a, Pt b, Pt c) {
    return (b.x-a.x)*(c.y-a.y) - (b.y-a.y)*(c.x-a.x);
}
static float area(const std::vector<Pt>& p) {
    float s=0;
    for (size_t i=1; i+1<p.size(); ++i) s += cross(p[0],p[i],p[i+1]);
    return std::abs(s)*0.5f;
}
static std::vector<Pt> hull(std::vector<Pt>& pts) {
    std::sort(pts.begin(),pts.end(),[](Pt a, Pt b){return a.x<b.x || (a.x==b.x && a.y<b.y);});
    std::vector<Pt> out;
    for (auto p:pts) {
        while(out.size()>1 && cross(out[out.size()-2],out.back(),p)<=0) out.pop_back();
        out.push_back(p);
    }
    size_t lower=out.size();
    for (auto it=pts.rbegin()+1; it!=pts.rend(); ++it) {
        while(out.size()>lower && cross(out[out.size()-2],out.back(),*it)<=0) out.pop_back();
        out.push_back(*it);
    }
    out.pop_back();
    return out;
}
static void simplify(std::vector<Pt>& p, float full_area) {
    while(p.size()>4) {
        float loss=1e30f;
        size_t at=0, n=p.size();
        for(size_t i=0;i<n;++i) {
            float t=cross(p[(i+n-1)%n],p[i],p[(i+1)%n])/2;
            if(t<loss) { loss=t; at=i; }
        }
        if(n<=6 && loss>0.028f*full_area) break;
        p.erase(p.begin()+at);
    }
}
// Each row packs vertex count, method, fill ratio, then up to six (x,y) pairs.
extern "C" int proposals(const uint8_t* gray,int w,int h,int ir,float* out,int capacity) {
    int n=w*h, stride=w+2, count=0;
    std::vector<uint8_t> contrast(n), darkness(n);
    for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
        int i=y*w+x, v=gray[i], bright=0, dark=0;
        for(int r:{2,4}) {
            int a=gray[y*w+std::max(0,x-r)], b=gray[y*w+std::min(w-1,x+r)];
            int c=gray[std::max(0,y-r)*w+x], d=gray[std::min(h-1,y+r)*w+x];
            bright=std::max({bright,v-std::max(a,b),v-std::max(c,d)});
            dark=std::max({dark,std::min(a,b)-v,std::min(c,d)-v});
        }
        contrast[i]=std::max(dark,bright); darkness[i]=dark;
    }
    std::vector<uint8_t> mask((h+2)*stride), active(mask.size());
    std::vector<int> stack, lo(h), hi(h);
    std::vector<Pt> boundary;
    for(int mode=0;mode<5;mode++) {
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            int i=y*w+x, p=(y+1)*stride+x+1;
            bool keep=gray[i]>(mode==0?5:mode==1?15:10);
            if(mode==2) keep=keep && darkness[i]<(ir?14:18);
            if(mode>=3) keep=keep && contrast[i]<(mode==3?28:13);
            mask[p]=keep;
        }
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            int p=(y+1)*stride+x+1;
            active[p]=mask[p] && (mode==0 ||
                ((x==0 || mask[p-1]) && (x==w-1 || mask[p+1]) &&
                 (y==0 || mask[p-stride]) && (y==h-1 || mask[p+stride])));
        }
        for(int y=0;y<h;y++) for(int x=0;x<w;x++) {
            int start=(y+1)*stride+x+1;
            if(!active[start]) continue;
            int bottom=y,pixels=0;
            stack.clear(); stack.push_back(start); active[start]=0;
            lo[y]=w; hi[y]=-1;
            while(!stack.empty()) {
                int p=stack.back(); stack.pop_back();
                int yy=p/stride-1, xx=p%stride-1;
                while(bottom<yy) {++bottom; lo[bottom]=w; hi[bottom]=-1;}
                lo[yy]=std::min(lo[yy],xx); hi[yy]=std::max(hi[yy],xx); ++pixels;
                for(int nb:{p-1,p+1,p-stride,p+stride}) {
                    if(active[nb]) {active[nb]=0; stack.push_back(nb);}
                }
            }
            if(pixels<45 || bottom-y<4) continue;
            boundary.clear();
            for(int yy=y;yy<=bottom;yy++) if(lo[yy]<=hi[yy]) {
                boundary.push_back({float(lo[yy]),float(yy)});
                boundary.push_back({float(hi[yy]),float(yy)});
            }
            auto poly=hull(boundary);
            float original=area(poly);
            if(poly.size()<3 || original<50 || pixels/original<0.53f) continue;
            simplify(poly,original);
            if(count>=capacity) return -1;
            float* row=out+15*count++;
            row[0]=float(poly.size()); row[1]=float(mode); row[2]=std::min(1.f,pixels/original);
            for(size_t k=0;k<poly.size();k++) {row[3+2*k]=poly[k].x; row[4+2*k]=poly[k].y;}
        }
    }
    return count;
}

// Clip a subject polygon to a convex, counterclockwise proposal.
static float intersect(const float* a,int na,const float* b,int nb) {
    if(!na || !nb) return 0;
    std::vector<Pt> p(na), next;
    for(int i=0;i<na;i++) p[i]={a[2*i],a[2*i+1]};
    for(int j=0;j<nb && !p.empty();j++) {
        Pt u={b[2*j],b[2*j+1]}, v={b[2*((j+1)%nb)],b[2*((j+1)%nb)+1]};
        next.clear();
        Pt prev=p.back(); float sp=cross(u,v,prev);
        for(auto curr:p) {
            float sc=cross(u,v,curr);
            if((sp>=0)!=(sc>=0)) {
                float t=sp/(sp-sc);
                next.push_back({prev.x+t*(curr.x-prev.x),prev.y+t*(curr.y-prev.y)});
            }
            if(sc>=0) next.push_back(curr);
            prev=curr; sp=sc;
        }
        p.swap(next);
    }
    return area(p);
}
// Bounding-box rejection precedes all polygon clipping.
extern "C" void intersections(const float* a,const int* na,int n,const float* b,
                              const int* nb,int m,int slots,float* out) {
    struct Box { float x1=1e10f,y1=1e10f,x2=-1e10f,y2=-1e10f; };
    auto boxes=[&](const float* ptr,const int* lens,int count) {
        std::vector<Box> bounds(count);
        for(int i=0;i<count;i++) for(int k=0;k<lens[i];k++) {
            float x=ptr[2*(i*slots+k)], y=ptr[2*(i*slots+k)+1];
            auto &t=bounds[i]; t.x1=std::min(t.x1,x); t.y1=std::min(t.y1,y);
            t.x2=std::max(t.x2,x); t.y2=std::max(t.y2,y);
        }
        return bounds;
    };
    auto aa=boxes(a,na,n), bb=boxes(b,nb,m);
    for(int i=0;i<n;i++) for(int j=0;j<m;j++) {
        auto u=aa[i],v=bb[j];
        out[i*m+j]=(u.x1>=v.x2 || v.x1>=u.x2 || u.y1>=v.y2 || v.y1>=u.y2)
            ? 0.f : intersect(a+2*i*slots,na[i],b+2*j*slots,nb[j]);
    }
}
