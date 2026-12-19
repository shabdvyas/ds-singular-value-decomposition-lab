#!/usr/bin/env python3
"""Singular Value Decomposition from scratch via power iteration with deflation, applied to matrix compression."""
import math, random
random.seed(42)

def mean(xs): return sum(xs)/len(xs) if xs else 0.0
def variance(xs):
    m=mean(xs); return sum((x-m)**2 for x in xs)/len(xs) if xs else 0.0
def std(xs): return math.sqrt(variance(xs))
def rmse(a,b): return math.sqrt(mean([(x-y)**2 for x,y in zip(a,b)]))
def mae(a,b): return mean([abs(x-y) for x,y in zip(a,b)])
def dot(a,b): return sum(x*y for x,y in zip(a,b))
def clamp(x,lo,hi): return max(lo,min(hi,x))
def fmt(xs,nd=3): return "["+", ".join(f"{x:.{nd}f}" for x in xs)+"]"
def bar(label,value,scale=40):
    n=int(clamp(abs(value),0,1)*scale) if abs(value)<=1 else int(min(scale,abs(value)))
    print(f"{label:<28} {value:8.3f} "+"#"*n)


def percentile(xs,q):
    if not xs: return 0.0
    s=sorted(xs); pos=q*(len(s)-1); lo=int(pos); hi=min(lo+1,len(s)-1)
    return s[lo]+(s[hi]-s[lo])*(pos-lo)
def median(xs): return percentile(xs,0.5)
def correlation(a,b):
    ma,mb=mean(a),mean(b)
    num=sum((x-ma)*(y-mb) for x,y in zip(a,b))
    den=math.sqrt(sum((x-ma)**2 for x in a)*sum((y-mb)**2 for y in b)) or 1.0
    return num/den
def zscores(xs):
    m,s=mean(xs),std(xs) or 1.0
    return [(x-m)/s for x in xs]
def train_test_split(X,y,test_frac=0.25,seed=42):
    idx=list(range(len(y))); random.Random(seed).shuffle(idx)
    cut=int(len(y)*(1-test_frac)); tr,te=idx[:cut],idx[cut:]
    return [X[i] for i in tr],[X[i] for i in te],[y[i] for i in tr],[y[i] for i in te]
def summary_stats(xs,label="values"):
    print(f"{label}: n={len(xs)} mean={mean(xs):.3f} median={median(xs):.3f} "
          f"std={std(xs):.3f} min={min(xs):.3f} max={max(xs):.3f} "
          f"p25={percentile(xs,0.25):.3f} p75={percentile(xs,0.75):.3f}")
def ascii_histogram(xs,bins=10,label="histogram"):
    lo,hi=min(xs),max(xs); width=(hi-lo)/bins or 1.0
    counts=[0]*bins
    for x in xs: counts[min(bins-1,int((x-lo)/width))]+=1
    peak=max(counts) or 1
    print(label)
    for i,c in enumerate(counts):
        print(f" {lo+i*width:7.2f} |"+"#"*int(c/peak*36)+f" {c}")
    return counts

def mat_vec(A,v): return [dot(row,v) for row in A]
def transpose(A): return [list(col) for col in zip(*A)]
def normalize(v):
    n=math.sqrt(dot(v,v)) or 1.0; return [x/n for x in v]

def top_singular(A,iters=300):
    At=transpose(A); v=normalize([random.gauss(0,1) for _ in range(len(A[0]))])
    for _ in range(iters):
        v_new=normalize(mat_vec(At,mat_vec(A,v)))
        if sum(abs(a-b) for a,b in zip(v,v_new))<1e-10: v=v_new; break
        v=v_new
    Av=mat_vec(A,v); sigma=math.sqrt(dot(Av,Av))
    u=[x/sigma for x in Av] if sigma>1e-12 else [0.0]*len(A)
    return sigma,u,v

def svd(A,k):
    work=[row[:] for row in A]; comps=[]
    for _ in range(k):
        sigma,u,v=top_singular(work); comps.append((sigma,u,v))
        for i in range(len(work)):
            for j in range(len(work[0])): work[i][j]-=sigma*u[i]*v[j]
    return comps

def reconstruct(comps,rows,cols):
    out=[[0.0]*cols for _ in range(rows)]
    for sigma,u,v in comps:
        for i in range(rows):
            for j in range(cols): out[i][j]+=sigma*u[i]*v[j]
    return out

def frob(A): return math.sqrt(sum(x*x for row in A for x in row))

def main():
    print("=== SVD Lab (power iteration + deflation) ===")
    rows,cols=9,7
    A=[[math.sin(i*0.7)+0.6*math.cos(j*0.9)+0.08*i*j/rows+random.gauss(0,0.02) for j in range(cols)] for i in range(rows)]
    comps=svd(A,min(rows,cols))
    print("Singular values:",fmt([c[0] for c in comps]))
    total=sum(c[0]**2 for c in comps)
    for k in range(1,len(comps)+1):
        rec=reconstruct(comps[:k],rows,cols)
        err=frob([[A[i][j]-rec[i][j] for j in range(cols)] for i in range(rows)])/frob(A)
        energy=sum(c[0]**2 for c in comps[:k])/total
        stored=k*(rows+cols+1)
        print(f"rank {k}: rel. error={err:.4f} energy kept={energy*100:5.1f}% stored={stored}/{rows*cols} numbers")
    print("Low rank keeps most energy: that is image/data compression in action.")

if __name__=="__main__":
    main()
