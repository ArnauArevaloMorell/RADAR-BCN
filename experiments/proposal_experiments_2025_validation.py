from __future__ import annotations
import sys, types, math
from pathlib import Path
import numpy as np
import pandas as pd

# The bundled runtime lacks SciPy. Provide only the small statistical functions
# used by the project's validation module, in memory; the project sources stay unchanged.
scipy = types.ModuleType('scipy'); stats = types.ModuleType('scipy.stats')
def spearmanr(a, b=None):
    a=pd.Series(a); b=pd.Series(b) if b is not None else a
    d=pd.concat([a.reset_index(drop=True),b.reset_index(drop=True)],axis=1).dropna()
    rho=d.iloc[:,0].rank(method='average').corr(d.iloc[:,1].rank(method='average')) if len(d)>1 else np.nan
    return (rho,np.nan)
class Hypergeom:
    @staticmethod
    def sf(x,M,n,N):
        lo,hi=max(int(x)+1,0),min(int(n),int(N))
        if M<0 or n>M or N>M:return np.nan
        den=math.comb(int(M),int(N))
        return sum(math.comb(int(n),k)*math.comb(int(M-n),int(N-k))/den for k in range(lo,hi+1)
                   if 0<=k<=n and 0<=N-k<=M-n)
stats.spearmanr=spearmanr; stats.hypergeom=Hypergeom
scipy.stats=stats; sys.modules['scipy']=scipy; sys.modules['scipy.stats']=stats
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import codes as C, spillover as SP, tourism as TM, telefonica_io as TIO
import indicators as I, eti as E, pipeline as P, validation as V

OUT=ROOT/'outputs'/'real'; OUT.mkdir(parents=True,exist_ok=True)
pop=SP.load_population(ROOT/'data/public/Padro_population_by_neighbourhood_2023_2025.csv')
cmap=C.load_codemap(ROOT/'data/telefonica/mobility_monthly_od_codemap.csv')
tv_b=TM.load_barrio_month(ROOT/'data/telefonica/output_limite_legal_turismo_v2.zip',cmap)
tv_c=TM.load_city_month(ROOT/'data/telefonica/output_limite_legal_turismo_v2.zip')
mobseg=pd.read_csv(ROOT/'data/telefonica/mobility_monthly_od.csv',
                   dtype={'origin':str,'dest':str,'segment':str},parse_dates=['month'])
flows_all=TIO.load_monthly_aggregate(ROOT/'data/telefonica/mobility_monthly_od.csv')
flows_int=(mobseg[mobseg['segment'].eq('Internacional')]
           .groupby(['month','origin','dest'],as_index=False)['viajes'].sum()
           .rename(columns={'viajes':'trips'}))
flows_int=flows_int[flows_int.origin.ne(flows_int.dest)].reset_index(drop=True)

# Frozen training/test windows: features and saturated set stop at 2024-12;
# only the truth target is calculated for Jan-Aug 2025.
REF=('2023-01-01','2024-12-01')
TRAIN=('2024-01-01','2024-12-01')
TEST=('2025-01-01','2025-08-01')
TRAIN_M=pd.date_range(*TRAIN,freq='MS')
WEIGHTS={
 'equal4 (original)':{'pressure':1,'growth':1,'mix':1,'spill':1},
 'no-pressure equal G/M/S':{'pressure':0,'growth':1,'mix':1,'spill':1},
 'no-pressure 50/25/25':{'pressure':0,'growth':0.50,'mix':0.25,'spill':0.25},
 'growth-only':{'pressure':0,'growth':1,'mix':0,'spill':0},
}

def run_scope(tvb,tvc,flow):
    return P.run(pop,tvb,tvc,flow,ref=REF,train=TRAIN,test=TEST,k_saturated=10,k=10,rule='top_quartile')

def intl_growth_mix(vp,city,train_months,base_eligible):
    """Intl visitor/resident log YoY growth, relative to city, averaged over train window."""
    cols=['month','barrio','intl','population','completeness']
    b=vp[cols].copy(); bp=b[cols].rename(columns={'intl':'intl_prev','population':'population_prev','completeness':'completeness_prev'})
    bp['month']=bp['month']+pd.DateOffset(years=1); d=b.merge(bp,on=['month','barrio'],how='left')
    c=city[['month','intl','population','completeness']].copy()
    cp=c.rename(columns={'intl':'intl_prev','population':'population_prev','completeness':'completeness_prev'})
    cp['month']=cp['month']+pd.DateOffset(years=1); c=c.merge(cp,on='month',how='left').set_index('month')
    cv=(c.completeness>=I.MIN_COMPLETENESS)&(c.completeness_prev>=I.MIN_COMPLETENESS)&(c.intl>0)&(c.intl_prev>0)&(c.population>0)&(c.population_prev>0)
    c['city_intl_growth']=np.where(cv,np.log((c.intl/c.population)/(c.intl_prev/c.population_prev)),np.nan)
    d=d[d.month.isin(train_months)].copy()
    ok=(d.completeness>=I.MIN_COMPLETENESS)&(d.completeness_prev>=I.MIN_COMPLETENESS)&(d.intl>0)&(d.intl_prev>0)&(d.population>0)&(d.population_prev>0)
    d['intl_growth_rel']=np.where(ok,np.log((d.intl/d.population)/(d.intl_prev/d.population_prev))-d.month.map(c.city_intl_growth),np.nan)
    g=d.groupby('barrio').intl_growth_rel.agg(['mean','count']); x=g['mean'].rename('intl_growth_mix')
    ref=base_eligible.reindex(x.index,fill_value=False)&(g['count']>=4)
    return I.robust_z(x,ref=ref).where(g['count']>=4),int(ref.sum())

def alt_spill(comp,flow,sat,train_months):
    """YoY percent growth in spill trips per 1,000 residents, using only training months."""
    t=SP.add_yoy(SP.spillover_table(flow,pop,sat)); w=t[t.month.isin(train_months)]
    g=w.groupby('dest').agg(per1k_growth=('per1k_yoy_pct','median'),n_alt=('per1k_yoy_pct','count'),
       censoring=('censoring_rate','mean'),is_saturated=('is_saturated','max'),low_pop=('low_pop','max'))
    elig=(~g.is_saturated.astype(bool)&~g.low_pop.astype(bool)&(g.censoring<=0.5)&(g.n_alt>=4))
    z=I.robust_z(g.per1k_growth,ref=elig)
    measurable=(g.censoring<=0.5)&(g.n_alt>=4)
    out=comp.copy(); out['spillover_z']=z.reindex(out.index).where(measurable.reindex(out.index,fill_value=False))
    return out,int(elig.sum()),g

def spearman(x,y):
    d=pd.concat([x.rename('x'),y.rename('y')],axis=1).dropna()
    if len(d)<2:return np.nan
    return float(d.x.rank(method='average').corr(d.y.rank(method='average')))

def metrics(comp,weights,target,target_eligible,universe,baseline,scope,target_name,mix,spill,weight_name,candidate):
    ranked=E.composite(comp,weights,name='eti'); score=ranked.eti.where(ranked.eti_eligible).reindex(universe)
    uv=universe.intersection(target_eligible[target_eligible].index)
    hits=V.hit_flags(target.reindex(uv),'top_quartile')
    ss=score.reindex(uv).dropna(); top=ss.sort_values(ascending=False,kind='mergesort').head(10).index
    nh=int(hits.reindex(top).fillna(False).sum()); hpos=int(hits.reindex(ss.index).fillna(False).sum())
    chance=10*hpos/len(ss) if len(ss) else np.nan
    bs=baseline.reindex(uv).dropna(); btop=bs.sort_values(ascending=False,kind='mergesort').head(10).index
    bh=int(hits.reindex(btop).fillna(False).sum()); bpos=int(hits.reindex(bs.index).fillna(False).sum())
    return {'scope':scope,'target':target_name,'candidate':candidate,'weights':weight_name,'mix':mix,'spillover':spill,
       'universe_n':len(uv),'ranked_n':len(ss),'top10_count':len(top),'hits_top10':nh,'precision_at_10':nh/10,
       'chance_hits':round(10*hpos/len(ss),2) if len(ss) else np.nan,
       'baseline_hits':bh,'baseline_chance_hits':round(10*bpos/len(bs),2) if len(bs) else np.nan,
       'delta_vs_baseline':nh-bh,'spearman_vs_growth':spearman(ss,target.reindex(ss.index)),
       'eligible_hits_n':hpos}

# Scope all visitors, then build candidate feature variations from training-only components.
r_all=run_scope(tv_b,tv_c,flows_all)
comp_all=r_all['components'].copy(); truth_all=r_all['truth']
univ_all=pd.Index(r_all['result']['universe'])
baseline_all=E.baseline_scores(comp_all)
vp_train=r_all['visitor_pressure'][r_all['visitor_pressure'].month<=pd.Timestamp('2024-12-01')]
city_train=r_all['city_pressure'][r_all['city_pressure'].month<=pd.Timestamp('2024-12-01')]
flow_train=flows_all[flows_all.month<=pd.Timestamp('2024-12-01')]
mi,mi_n=intl_growth_mix(vp_train,city_train,TRAIN_M,comp_all['eligible_visitors'])
comp_mix=comp_all.copy(); comp_mix['mix_z']=mi.reindex(comp_mix.index)
comp_spill,sp_n,sp_table=alt_spill(comp_all,flow_train,r_all['saturated'],TRAIN_M)
comp_mix_spill,_,_=alt_spill(comp_mix,flow_train,r_all['saturated'],TRAIN_M)

rows=[]
for mix_name,cm in [('original mix',comp_all),('intl-per-capita growth as mix',comp_mix)]:
  for spill_name,cs in [('original spillover',cm),('spill-per-capita growth',comp_spill if mix_name=='original mix' else comp_mix_spill)]:
    for weight_name,w in WEIGHTS.items():
      label=f'{weight_name} | {mix_name} | {spill_name}'
      rows.append(metrics(cs,w,truth_all.growth_rel_log,truth_all.eligible_visitors,univ_all,baseline_all,
                          'all visitors','total visitor pressure',mix_name,spill_name,weight_name,label))

# International-only scope: pressure/growth from international visitors; mix is international tourists vs day-trippers.
tv_b_i=tv_b[tv_b.origen.eq('Internacional')].copy(); tv_c_i=tv_c[tv_c.origen.eq('Internacional')].copy()
expected=TM.EXPECTED_SEGMENTS; TM.EXPECTED_SEGMENTS=2
r_i=run_scope(tv_b_i,tv_c_i,flows_int); TM.EXPECTED_SEGMENTS=expected
comp_i=r_i['components'].copy(); comp_i['mix_z']=comp_i['mix_tourist_z']; truth_i=r_i['truth']
univ_i=pd.Index(r_i['result']['universe']); baseline_i=E.baseline_scores(comp_i)
flow_i_train=flows_int[flows_int.month<=pd.Timestamp('2024-12-01')]
comp_i_alt,spi_n,spi_table=alt_spill(comp_i,flow_i_train,r_i['saturated'],TRAIN_M)
for spill_name,cs in [('original spillover',comp_i),('spill-per-capita growth',comp_i_alt)]:
  for weight_name,w in WEIGHTS.items():
    label=f'{weight_name} | international-only | international tourist/day-trip mix | {spill_name}'
    # Primary objective: total visitor-pressure growth, benchmarked against current total pressure.
    rows.append(metrics(cs,w,truth_all.growth_rel_log,truth_all.eligible_visitors,univ_all,baseline_all,
                        'international only','total visitor pressure','international tourist/day-trip mix',spill_name,weight_name,label))
    # Secondary diagnostic: international visitor-pressure growth vs current international pressure.
    rows.append(metrics(cs,w,truth_i.growth_rel_log,truth_i.eligible_visitors,univ_i,baseline_i,
                        'international only','international visitor pressure','international tourist/day-trip mix',spill_name,weight_name,label))

results=pd.DataFrame(rows)
results.to_csv(OUT/'proposal_experiments_2025_validation.csv',index=False)
summary=(results.groupby(['scope','target','candidate'],as_index=False)
 .agg(ranked_n=('ranked_n','first'),hits_top10=('hits_top10','first'),baseline_hits=('baseline_hits','first'),
      chance_hits=('chance_hits','first'),delta_vs_baseline=('delta_vs_baseline','first'),
      spearman_vs_growth=('spearman_vs_growth','first')))
summary.to_csv(OUT/'proposal_experiments_2025_summary.csv',index=False)
coverage=pd.DataFrame([
 {'scope':'all visitors','universe_n':len(univ_all),'mix_alt_reference_n':mi_n,'spill_alt_eligible_n':sp_n,
  'spill_alt_months_median':float(sp_table.n_alt.median())},
 {'scope':'international only','universe_n':len(univ_i),'mix_international_tourist_share_n':int((comp_i.mix_z.notna()&comp_i.eligible_visitors).sum()),
  'spill_alt_eligible_n':spi_n,'spill_alt_months_median':float(spi_table.n_alt.median())},
])
coverage.to_csv(OUT/'proposal_experiments_2025_coverage.csv',index=False)

print('EXISTING PIPELINE 2025 CONTROL, TOP QUARTILE, K=10')
print(r_all['result']['table'][r_all['result']['table'].k.eq(10)].to_string(index=False))
print('\nALL-VISITOR VARIANTS, RANKED BY HITS (FIXED 2023-24 RECIPE)')
print(summary[(summary.scope=='all visitors')&(summary.target=='total visitor pressure')]
      .sort_values(['hits_top10','spearman_vs_growth'],ascending=False).to_string(index=False))
print('\nINTERNATIONAL-ONLY VARIANTS VS TOTAL GROWTH')
print(summary[(summary.scope=='international only')&(summary.target=='total visitor pressure')]
      .sort_values(['hits_top10','spearman_vs_growth'],ascending=False).to_string(index=False))
print('\nINTERNATIONAL-ONLY VARIANTS VS INTERNATIONAL GROWTH')
print(summary[(summary.scope=='international only')&(summary.target=='international visitor pressure')]
      .sort_values(['hits_top10','spearman_vs_growth'],ascending=False).to_string(index=False))
print('\nVALIDATION COVERAGE')
print(coverage.to_string(index=False))
print('\nFILES')
print(OUT/'proposal_experiments_2025_validation.csv')
print(OUT/'proposal_experiments_2025_summary.csv')
