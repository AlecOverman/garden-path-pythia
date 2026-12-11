import numpy as np, pandas as pd
from scipy import stats
d=pd.read_csv("gp_effect_by_item.csv"); st=pd.read_csv("garden_path_stimuli.csv")
d=d.merge(st.drop_duplicates('verb')[['verb','garnsey_that_pref']],on='verb')
steps=sorted(d.step.unique())
def holm(p):
    p=np.array(p);o=np.argsort(p);m=len(p);adj=np.empty(m);run=0
    for r,i in enumerate(o):
        run=max(run,(m-r)*p[i]);adj[i]=min(1,run)
    return adj
print("== Test1: paired (by frame) DO vs SC, crit & spill ==")
for col in ['gp_crit','gp_spill']:
    rows=[]
    for s in steps:
        w=d[d.step==s].pivot(index='frame_id',columns='verb_bias',values=col)
        t=stats.ttest_rel(w.DO,w.SC); diff=(w.DO-w.SC)
        rows.append((s,w.DO.mean(),w.SC.mean(),diff.mean(),t.statistic,t.pvalue))
    r=pd.DataFrame(rows,columns=['step','DO','SC','diff','t','p']); r['p_holm']=holm(r.p)
    print(col); print(r.round(4).to_string(index=False))
print("== Test2: corr bias_score vs gp_crit (32 verbs) ==")
for s in steps:
    x=d[d.step==s]; r=stats.pearsonr(x.bias_score,x.gp_crit)
    # within-group only
    rd=stats.pearsonr(*x[x.verb_bias=='DO'][['bias_score','gp_crit']].T.values)
    rs=stats.pearsonr(*x[x.verb_bias=='SC'][['bias_score','gp_crit']].T.values)
    print(s, round(r.statistic,2), f"{r.pvalue:.2g}", "| withinDO",round(rd.statistic,2),f"{rd.pvalue:.2g}","withinSC",round(rs.statistic,2),f"{rs.pvalue:.2g}")
print("== Test6: OLS gp_crit ~ bias_score + that_pref ==")
for s in steps:
    x=d[d.step==s]; X=np.column_stack([np.ones(len(x)),x.bias_score,x.garnsey_that_pref]); y=x.gp_crit.values
    b,_,_,_=np.linalg.lstsq(X,y,rcond=None); res=y-X@b; df=len(y)-3; s2=res@res/df
    se=np.sqrt(np.diag(s2*np.linalg.inv(X.T@X))); t=b/se; p=2*stats.t.sf(abs(t),df)
    print(s, "bias b=%.2f p=%.3g | that b=%.2f p=%.3g"%(b[1],p[1],b[2],p[2]))
print("== Test3: onset ==")
for s in steps:
    x=d[d.step==s]
    o=[stats.ttest_1samp(x[x.verb_bias==g].gp_crit,0,alternative='greater').pvalue for g in ['DO','SC']]
    print(s,"DO>0 p=%.3g SC>0 p=%.3g"%tuple(o))
rng=np.random.default_rng(0); frames=d.frame_id.unique()
def onsets(dd):
    out={}
    g=dd.groupby(['step','verb_bias']).gp_crit.mean().unstack()
    # onset = first step where mean > threshold and stays > for all later? use first step with mean>0.5 bits
    out['basic']=next(s for s in steps if g.loc[s,'DO']>0.5 and g.loc[s,'SC']>0.5)
    dif=g.DO-g.SC
    out['bias']=next(s for s in steps if dif[s]>0.5)
    return out
print("point:",onsets(d))
B=[]
for _ in range(2000):
    fs=rng.choice(frames,len(frames),replace=True)
    dd=pd.concat([d[d.frame_id==f] for f in fs]); B.append(onsets(dd))
B=pd.DataFrame(B)
print(B.basic.value_counts().sort_index().to_dict()); print(B.bias.value_counts().sort_index().to_dict())
print("P(bias onset later than basic)",(B.bias>B.basic).mean(), "same",(B.bias==B.basic).mean())
print("== Test5: DO peak(20000) vs final ==")
for g in ['DO','SC']:
    a=d[(d.step==20000)&(d.verb_bias==g)].set_index('verb').gp_crit; c=d[(d.step==143000)&(d.verb_bias==g)].set_index('verb').gp_crit
    print(g, a.mean().round(2), c.mean().round(2), stats.ttest_rel(a,c[a.index]))
print("== weak verbs at final ==")
f=d[d.step==143000].sort_values('gp_crit')[['verb','verb_bias','bias_score','garnsey_that_pref','gp_crit']]
print(f.round(2).to_string(index=False))
