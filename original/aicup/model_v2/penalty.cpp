#include <vector>
#include <cmath>
#include <algorithm>
#include <utility>
struct Edge { double x,y,dx,dy; int id; };
// Measure pred intersect (union of secondary GTs) outside of the main GT.
// At consecutive x events all edges retain their ordering, so one midpoint
// integration per slab is exact for polygonal boundaries.
extern "C" double other_area(const double* xy, const int* lens, int n) {
 std::vector<Edge> edge; std::vector<double> xs; int offset=0;
 for(int i=0;i<n;++i){
   for(int k=0;k<lens[i];++k){
     const double* a=xy+2*(offset+k); const double* b=xy+2*(offset+(k+1)%lens[i]);
     xs.push_back(a[0]); edge.push_back({a[0],a[1],b[0]-a[0],b[1]-a[1],i});
   }
   offset+=lens[i];
 }
 for(size_t i=0;i<edge.size();++i)for(size_t j=0;j<i;++j){
   Edge a=edge[i], b=edge[j];
   double det=a.dx*b.dy-a.dy*b.dx;
   if(std::abs(det)<1e-12)continue;
   double dx=b.x-a.x,dy=b.y-a.y;
   double t=(dx*b.dy-dy*b.dx)/det, u=(dx*a.dy-dy*a.dx)/det;
   if(t>0 && t<1 && u>0 && u<1)xs.push_back(a.x+t*a.dx);
 }
 std::sort(xs.begin(),xs.end()); double area=0;
 std::vector<std::pair<double,int>> ys; std::vector<int> inside(n);
 for(size_t j=1;j<xs.size();++j){
   double width=xs[j]-xs[j-1]; if(width<=1e-10)continue;
   double x=(xs[j]+xs[j-1])*.5; ys.clear();
   for(Edge a:edge){
     if(x<=std::min(a.x,a.x+a.dx)||x>=std::max(a.x,a.x+a.dx))continue;
     ys.emplace_back(a.y+a.dy*(x-a.x)/a.dx,a.id);
   }
   std::sort(ys.begin(),ys.end()); std::fill(inside.begin(),inside.end(),0);
   double prev=0;int others=0;
   for(auto h:ys){
     if(inside[0] && !inside[1] && others>0)area+=width*(h.first-prev);
     int i=h.second;inside[i]^=1;
     if(i>=2)others+=(inside[i]?1:-1);
     prev=h.first;
   }
 }
 return area;
}
