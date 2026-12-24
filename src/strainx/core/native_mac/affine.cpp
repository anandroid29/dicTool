// Double precision inverse-compositional affine solver. No image copies or
// nested worker pools. The Python domain scheduler owns the parallelism.
#include <cmath>
#include <algorithm>
#include <vector>
#include <limits>

namespace {
inline int mirror(int i, int n) {
    if (n <= 1) return 0;
    int m = 2*(n-1);
    i %= m;
    if (i < 0) i += m;
    return i < n ? i : m-i;
}

// Uniform B-spline basis, knots spaced by one pixel. The six samples span
// floor(x)-2 through floor(x)+3, in the same order as scipy.ndimage.
inline void basis(double t, double *w) {
    w[0] = 1;
    for (int k=1; k<=5; ++k) {
        double carry = 0;
        for (int j=0; j<k; ++j) {
            double q = w[j]/k;
            w[j] = carry + (j+1-t)*q;
            carry = (k-1-j+t)*q;
        }
        w[k] = carry;
    }
}

inline double value(const double *c, int W, int H, double x, double y) {
    int ix = int(std::floor(x)), iy = int(std::floor(y));
    double a[6], b[6];
    basis(x-ix, a); basis(y-iy, b);
    ix -= 2; iy -= 2;
    double sum=0;
    if (ix>=0 && iy>=0 && ix+5<W && iy+5<H) {
        for (int j=0;j<6;++j) {
            const double *s = c+(iy+j)*W+ix;
            double row=0;
            for (int k=0;k<6;++k) row+=s[k]*a[k];
            sum+=row*b[j];
        }
    } else {
        for (int j=0;j<6;++j) {
            double row=0;
            for (int k=0;k<6;++k)
                row+=c[mirror(iy+j,H)*W+mirror(ix+k,W)]*a[k];
            sum+=row*b[j];
        }
    }
    return sum;
}
}

extern "C" int affine(const double *coeff, const double *dx, const double *dy,
    const double *ref, const double *sd, const double *L, double *p,
    double *out, const double *limits, int W, int H, int n, int iterations,
    double cx, double cy, double radius, double tol) {
    thread_local std::vector<double> scratch;
    scratch.resize(n);
    double *g=scratch.data();
    std::copy(p,p+6,out);
    out[6]=std::numeric_limits<double>::infinity();
    for (int it=0; it<iterations; ++it) {
        double sum=0, sx=0, sy=0;
        int occ=0;
        for (int i=0; i<n; ++i) {
            double x=cx+(p[0]+(1+p[2])*dx[i]+p[3]*dy[i]);
            double y=cy+(p[1]+p[4]*dx[i]+(1+p[5])*dy[i]);
            if (!(x>=-.5 && x<=W-.5 && y>=-.5 && y<=H-.5)) return 0;
            double v=value(coeff,W,H,x,y);
            if (v<=limits[0] || v>=limits[1]) {
                ++occ; sx+=dx[i]; sy+=dy[i];
            }
            g[i]=v; sum+=v;
        }
        if (occ>n*limits[2] || 4*std::hypot(sx,sy)>limits[3]*n*radius) break;
        double mean=sum/n, ss=0;
        for (int i=0;i<n;++i) { g[i]-=mean; ss+=g[i]*g[i]; }
        double norm=std::sqrt(ss);
        if (!(norm>=1e-12)) break;
        double cost=0, d[6]={};
        for (int i=0;i<n;++i) {
            double residual=g[i]/norm-ref[i];
            cost+=residual*residual;
            for (int j=0;j<6;++j) d[j]+=sd[6*i+j]*residual;
        }
        if (cost<out[6]) { std::copy(p,p+6,out); out[6]=cost; }
        // L is the original subset's fixed Cholesky factor.
        for (int i=0;i<6;++i) {
            for (int j=0;j<i;++j) d[i]-=L[6*i+j]*d[j];
            d[i]/=L[6*i+i];
        }
        for (int i=5;i>=0;--i) {
            for (int j=i+1;j<6;++j) d[i]-=L[6*j+i]*d[j];
            d[i]/=L[6*i+i];
            if (!std::isfinite(d[i])) return 0;
        }
        double det=(1+d[2])*(1+d[5])-d[3]*d[4];
        if (std::abs(det)<1e-12) break;
        double s=d[0]*d[0]+d[1]*d[1];
        for (int i=2;i<6;++i) s+=radius*radius*d[i]*d[i];
        if (std::sqrt(s)<tol) return 1;
        const double a=1+p[2], b=p[3], c=p[4], e=1+p[5];
        double tx=(d[3]*d[1]-d[0]*(1+d[5]))/det;
        double ty=(d[0]*d[4]-(1+d[2])*d[1])/det;
        p[0]+=a*tx+b*ty; p[1]+=c*tx+e*ty;
        p[2]=(a*(1+d[5])-b*d[4])/det-1;
        p[3]=(b*(1+d[2])-a*d[3])/det;
        p[4]=(c*(1+d[5])-e*d[4])/det;
        p[5]=(e*(1+d[2])-c*d[3])/det-1;
    }
    return 0;
}

// Fused fast path for fully supported subsets. A false return delegates all
// clipping, retries and near-singular decisions to the original Python path.
extern "C" int interior(const double *ref, const double *gx, const double *gy,
    const double *coeff, const unsigned char *mask, const unsigned char *dest,
    const double *dx, const double *dy, double *p, double *out, const double *limits,
    int W, int H, int n, int iterations, int x, int y, double radius, double tol) {
    thread_local std::vector<double> buffer;
    buffer.resize(7*n);
    double *f=buffer.data(), *J=f+n;
    double mean=0, means[6]={};
    auto supported=[&](const double *q, int i) {
        double a=std::nearbyint(x+(q[0]+(1+q[2])*dx[i]+q[3]*dy[i]));
        double b=std::nearbyint(y+(q[1]+q[4]*dx[i]+(1+q[5])*dy[i]));
        return a>=0 && a<W && b>=0 && b<H && dest[int(b)*W+int(a)];
    };
    for (int i=0;i<n;++i) {
        int a=x+int(dx[i]), b=y+int(dy[i]);
        if (a<0 || b<0 || a>=W || b>=H || !mask[b*W+a] || !supported(p,i))
            return 0;
        int k=b*W+a;
        if (!(ref[k]>limits[0] && ref[k]<limits[1])) return 0;
        f[i]=ref[k]; mean+=f[i];
        double *row=J+6*i;
        row[0]=gx[k]; row[1]=gy[k]; row[2]=gx[k]*dx[i]; row[3]=gx[k]*dy[i];
        row[4]=gy[k]*dx[i]; row[5]=gy[k]*dy[i];
        for (int j=0;j<6;++j) means[j]+=row[j];
    }
    mean/=n;
    for (double &v: means) v/=n;
    double norm=0, corr[6]={};
    for (int i=0;i<n;++i) {
        f[i]-=mean; norm+=f[i]*f[i];
        for (int j=0;j<6;++j) {
            J[6*i+j]-=means[j];
            corr[j]+=f[i]*J[6*i+j];
        }
    }
    norm=std::sqrt(norm);
    if (!(norm>1e-12)) return 0;
    for (double &v: corr) v/=norm;
    double L[36]={};
    for (int i=0;i<n;++i) {
        f[i]/=norm;
        double *row=J+6*i;
        for (int j=0;j<6;++j) {
            row[j]=(row[j]-f[i]*corr[j])/norm;
            for (int k=0;k<=j;++k) L[6*j+k]+=row[j]*row[k];
        }
    }
    // H is positive semidefinite. trace(H) bounds its largest eigenvalue.
    // Forward substitution bounds ||inv(L)||_inf without forming an inverse.
    double trace=0, bounds[6]={}, maximum=0;
    for (int i=0;i<6;++i) {
        trace+=L[6*i+i];
        double bound=1;
        for (int j=0;j<=i;++j) {
            double z=L[6*i+j];
            for (int k=0;k<j;++k) z-=L[6*i+k]*L[6*j+k];
            if (i==j) {
                if (!(z>0)) return 0;
                L[6*i+j]=std::sqrt(z);
            } else {
                L[6*i+j]=z/L[6*j+j];
                bound+=std::abs(L[6*i+j])*bounds[j];
            }
        }
        bounds[i]=bound/L[6*i+i];
        maximum=std::max(maximum,bounds[i]);
    }
    if (!(trace*6*maximum*maximum < 1e12)) return 0;
    affine(coeff,dx,dy,f,J,L,p,out,limits,W,H,n,iterations,x,y,radius,tol);
    if (!std::isfinite(out[6])) return 0;
    for (int i=0;i<n;++i) if (!supported(out,i)) return 0;
    return 1;
}
