import sys, numpy as np
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); import E28_Polar_v3_1 as E
from scipy.stats import mannwhitneyu
info,frozen=E.build_info_set(); v=E.FrozenVerifier(info,frozen)
fpos=v.frozen_positions
pc=np.array([bin(i).count('1') for i in range(E.N)])
cfg={1.5:(24121801,.55),2.0:(24121811,.45),2.5:(24121821,.35)}
def auc(s,y):
    s=np.asarray(s,float); y=np.asarray(y,bool)
    if y.all() or (~y).all(): return np.nan
    return mannwhitneyu(s[y],s[~y]).statistic/(y.sum()*(~y).sum())
for snr,(seed,alpha) in cfg.items():
    x,u,_=E.dataset_min_fail(seed,snr,info,frozen,6000,1000,60000)
    h,dec=E.sc_decode(x,frozen,record_frozen=True)
    fail=np.flatnonzero(~E.crc_ok(h[:,info]))
    hi=h[fail][:,info]; ui=u[fail]
    wrong=hi!=ui; tau=np.where(wrong.any(1),wrong.argmax(1),-1)
    base=E.rank_metric(dec[fail][:,info],alpha)
    rows={k:[] for k in ('y','neg','mag','nb')}
    for r in range(len(fail)):
        B=base[r,0]
        for k in (1,2,3):
            A=base[r,k]
            if A>=B: continue
            if tau[r] not in (A,B): continue
            PA,PB=info[A],info[B]
            S=fpos[(fpos>PA)&(fpos<PB)&(pc[fpos & ~int(PA)]==1)]
            if len(S)==0: continue
            L=dec[fail[r],S]
            rows['y'].append(tau[r]==A); rows['neg'].append((L<0).mean())
            rows['mag'].append(-np.abs(L).mean()); rows['nb'].append(len(S))
    y=np.array(rows['y'])
    print(f"{snr} dB: cap A-vs-B co FE={len(y)}, ty le A la FE={y.mean():.3f}, AUC ty le am={auc(rows['neg'],y):.3f}, AUC chi do lon (|L| nho)={auc(rows['mag'],y):.3f}, N_F trung vi={np.median(rows['nb']):.0f}")
