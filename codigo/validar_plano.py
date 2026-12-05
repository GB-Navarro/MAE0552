import numpy as np
from scipy.special import gammaln

L2 = np.log(2)

def kl(p, q):
    return p*np.log2(p/q) + (1-p)*np.log2((1-p)/(1-q))

def G_direct(p, m, lam):
    fs = (p-m)/(1-m); f = lam*fs
    return p*np.log2(1+f*(1-m)/m) + (1-p)*np.log2(1-f)

print("== (i) identidade G(lam) = D(p||m) - D(p||q_lam) ==")
mx = 0
for (m, p) in [(.5,.6),(.6,.7),(.2,.3),(.9,.95),(.01,.02),(.05,.04)]:
    if p < m: continue
    fs = (p-m)/(1-m)
    for lam in np.linspace(0, min(2.5, .999/fs), 40):
        q = m+lam*(p-m)
        mx = max(mx, abs(G_direct(p,m,lam) - (kl(p,m)-kl(p,q))))
print("max abs erro:", mx)

print("== (ii) aproximacao lam(2-lam) e raiz exata de G=0 ==")
from scipy.optimize import brentq
for (m, p) in [(.5,.52),(.5,.6),(.6,.7),(.2,.3),(.9,.95)]:
    fs=(p-m)/(1-m); D=kl(p,m)
    rel = lambda lam: G_direct(p,m,lam)/D
    zero = brentq(lambda l: G_direct(p,m,l), 1.0001, min(2.5,.9999/fs)) if min(2.5,.9999/fs)>1.0001 and G_direct(p,m,min(2.5,.9999/fs))<0 else None
    print(f"m={m} p={p} f*={fs:.3f}  G(.5)/D={rel(.5):.3f} (aprox .75)  G(1.5)/D={rel(1.5) if 1.5*fs<1 else float('nan'):.3f} (aprox .75)  zero em lam={zero} (aprox 2)")

print("== (iii) log2 W = L_m - L_q trajetoria a trajetoria ==")
rng = np.random.default_rng(1); n=500; p=.7; m=.5
y = rng.random(n) < p
kt = np.zeros(n); k=0
for t in range(n):
    q1 = (k+.5)/(t+1); kt[t]= q1 if y[t] else 1-q1; k+=y[t]
Lkt = -np.log2(kt).sum(); Lm = n*1.0
logW = np.sum(np.log2(np.where(y, (np.cumsum(y)-y+.5)/(np.arange(n)+1)/m, 1-(np.cumsum(y)-y+.5)/(np.arange(n)+1)/(1-m)*0 ) ))  # placeholder
# riqueza multiplicativa direta
W=1.0; k=0
for t in range(n):
    q1=(k+.5)/(t+1); a=q1 if y[t] else 1-q1; mm = m if y[t] else 1-m
    W*= a/mm; k+=y[t]
print("log2 W direto:", np.log2(W), " Lm - Lkt:", Lm - Lkt, " diff:", abs(np.log2(W)-(Lm-Lkt)))

print("== (iv) KT forma fechada == sequencial; redundancia vs n ==")
def lkt_closed(k, n): return -(gammaln(k+.5)+gammaln(n-k+.5)-gammaln(.5)*2-gammaln(n+1))/L2
print("sequencial", Lkt, " fechada", lkt_closed(y.sum(), n))
rng = np.random.default_rng(0)
for p in (.5,.7,.9):
    red=[]
    ns=[10,100,1000,10000,100000]
    for n in ns:
        R = 20000
        k = rng.binomial(n, p, R)
        Lp = -(k*np.log2(p)+(n-k)*np.log2(1-p)); red.append((lkt_closed(k,n)-Lp).mean())
    slopes=[(red[i+1]-red[i])/np.log2(10) for i in range(4)]
    print(f"p={p}: redundancia={np.round(red,3)}  inclinacao por decada/ log2(10) (esperado .5)={np.round(slopes,3)}  c=red-.5log2n={np.round(np.array(red)-.5*np.log2(ns),3)}")
