// Clip a labeled surface triangle to the lateral square of an oriented CT view.
// The remaining polygon's depth extrema test both the slab and the three sampled planes.
#include <algorithm>
#include <cmath>
#include <cstdint>

struct Point { double p[3]; };

static int clip(const Point* in, int n, Point* out, int axis, double sign, double half) {
    if (!n) return 0;
    int count = 0;
    Point a = in[n-1];
    double da = half - sign*a.p[axis];
    for (int i=0; i<n; ++i) {
        Point b = in[i];
        double db = half - sign*b.p[axis];
        if ((da >= 0) != (db >= 0)) {
            double t = da/(da-db);
            Point cross;
            for (int j=0; j<3; ++j) cross.p[j] = a.p[j] + t*(b.p[j]-a.p[j]);
            out[count++] = cross;
        }
        if (db >= 0) out[count++] = b;
        a=b;
        da=db;
    }
    return count;
}

extern "C" void intersections(int triangles, const double* positions, const uint8_t* labels,
                              int views, const double* axes, double half, uint8_t* masks) {
    for (int v=0; v<views; ++v) {
        const double* frame = axes + 9*v;
        auto* bits = masks + 5*v;
        for (int i=0; i<triangles; ++i) {
            uint8_t mark = labels[i];
            if ((bits[0]&bits[1]&bits[2]&bits[3]&bits[4]&mark) != 0) continue;
            Point a[12], b[12];
            for (int k=0; k<3; ++k) {
                const double* pt=positions + 9*i + 3*k;
                for (int j=0; j<3; ++j)
                    a[k].p[j]=pt[0]*frame[3*j]+pt[1]*frame[3*j+1]+pt[2]*frame[3*j+2];
            }
            int n=3;
            for (int axis=1; axis<=2 && n; ++axis) {
                n=clip(a,n,b,axis,1,half);
                n=clip(b,n,a,axis,-1,half);
            }
            if (!n) continue;
            double lo=a[0].p[0], hi=lo;
            for (int k=1;k<n;++k) {
                lo=std::min(lo,a[k].p[0]);
                hi=std::max(hi,a[k].p[0]);
            }
            if (lo<=19.2 && hi>=-19.2) bits[3]|=mark;
            if (lo<=1.2 && hi>=-1.2) bits[4]|=mark;
            for (double d: {-19.2, 0., 19.2}) {
                if (lo<=d && hi>=d) bits[0]|=mark;
                if (lo<=d+2.4 && hi>=d-2.4) bits[1]|=mark;
                if (lo<=d+9.6 && hi>=d-9.6) bits[2]|=mark;
            }
        }
    }
}
