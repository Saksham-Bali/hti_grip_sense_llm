import numpy as np
from scipy import stats
rng=np.random.default_rng(7)
def sim(design,N,d,nsim=4000,icc=0.4,sd_block=0.35):
    # outcome in total-SD units; var = person(icc) + person x block + residual
    sp=np.sqrt(icc); sb=sd_block; se=np.sqrt(max(1-icc-sb**2,0.05))
    hits=0
    for _ in range(nsim):
        u=rng.normal(0,sp,N)[:,None,None]
        if design=="blocked":      # 2 blocks x 3 episodes, repair constant within block
            b=rng.normal(0,sb,(N,2,1)); rep=np.zeros((N,2,3)); rep[:,1,:]=1
        elif design=="episode":    # 2 tasks x 3 episodes, pattern RNR|NRN or complement
            b=rng.normal(0,sb,(N,2,1)); base=np.array([[1,0,1],[0,1,0]])
            rep=np.stack([base if i%2==0 else 1-base for i in range(N)]).astype(float)
        elif design=="single":     # 1 task x 3 episodes, 1 or 2 repaired
            b=rng.normal(0,sb,(N,1,1)); pats=[[1,0,1],[0,1,0]]
            rep=np.array([[pats[i%2]] for i in range(N)],float)
        y=u+b+d*rep+rng.normal(0,se,rep.shape)
        yr=np.array([y[i][rep[i]==1].mean() for i in range(N)])
        yn=np.array([y[i][rep[i]==0].mean() for i in range(N)])
        hits+=stats.ttest_rel(yr,yn).pvalue<.05
    return hits/nsim
def mde(design,N):
    for d in np.arange(0.2,1.61,0.05):
        if sim(design,N,d,nsim=1500)>=0.8: return round(d,2)
    return ">1.6"
for design,N in [("blocked",24),("blocked",16),("blocked",12),("episode",20),("episode",16),("episode",12),("single",24)]:
    print(design,N,"min detectable effect (80% power, total-SD units):",mde(design,N), "| power at d=0.5:",round(sim(design,N,0.5),2))
