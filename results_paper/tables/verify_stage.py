"""Run from the extracted Results directory with Python, numpy, pandas and scipy."""
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import sem, t, ttest_1samp
folder = Path(__file__).resolve().parent
cells = pd.read_csv(folder / '18_VisA_stage_cells.csv')
tests = pd.read_csv(folder / '19_VisA_stage_contrasts.csv')
keys = ['metric','est','K','category','seed']
assert not cells.duplicated(keys).any() and len(cells)==648
assert len(tests)==162 and not tests.duplicated(['metric','est','K','policy','contrast']).any()
assert set(cells.seed)=={0,1,2} and cells.category.nunique()==12
assert cells.loc[cells.K==12].filter(regex='^fx_|^ad_minus_fx').isna().all().all()
assert cells.loc[cells.K!=12].notna().all().all()
assert cells.filter(regex='^ad_(DD|DR|RD|RR)$').notna().all().all()
def diff(c, p, contrast):
    a = c.filter(regex='^'+p+'_').rename(columns=lambda s:s[3:])
    if contrast=='stage':
        return a.DD - a.DR - a.RD + a.RR
    x,y = contrast.split('-')
    return a[x]-a[y]
pvals = []
ties = []
for r in tests.itertuples():
    z=cells[(cells.metric==r.metric)&(cells.est==r.est)&(cells.K==r.K)]
    assert len(z)==36 and (z.groupby('category').size()==3).all()
    v=diff(z, 'ad' if r.policy=='adaptive' else 'fx', r.contrast)
    if r.policy=='adaptive-fixed128':
        v=diff(z,'ad',r.contrast)-v
    x=v.groupby(z.category).mean()
    assert len(x)==r.n==12 and (x>1e-8).sum()==r.positive
    if (abs(x)<=1e-8).any():
        ties.append((r.metric,r.est,r.K,r.policy,r.contrast,list(x[abs(x)<=1e-8].index)))
    mu=x.mean()
    margin=t.ppf(.975,len(x)-1)*sem(x)
    p=ttest_1samp(x,0).pvalue
    pvals.append(p)
    np.testing.assert_allclose([mu,mu-margin,mu+margin,p],[r.mean_pp,r.ci95_lo,r.ci95_hi,r.p_two_sided],rtol=0,atol=1e-8)
assert tests.holm_p.notna().sum()==6
for policy,n in [('fixed128',4),('adaptive-fixed128',2)]:
    idx=tests.index[(tests.policy==policy)&tests.holm_p.notna()]
    assert len(idx)==n
    idx=idx[np.argsort(np.array(pvals)[idx])]
    adj=np.minimum(1,np.maximum.accumulate(np.array(pvals)[idx]*np.arange(n,0,-1)))
    np.testing.assert_allclose(adj,tests.loc[idx,'holm_p'],atol=1e-8,rtol=0)
print('PASS: 648 input rows, 162/162 contrasts, 6 Holm p-values.')
print('Numerical ties:',ties)
