from __future__ import annotations
import sys, types, math, json
from pathlib import Path
import numpy as np
import pandas as pd

# Lightweight in-memory replacements for the two scipy.stats functions required
# by this project. They avoid editing/installing anything in the project.
scipy = types.ModuleType('scipy'); stats = types.ModuleType('scipy.stats')
def spearmanr(a, b=None):
    a = pd.Series(a); b = pd.Series(b) if b is not None else a
    d = pd.concat([a.reset_index(drop=True), b.reset_index(drop=True)], axis=1).dropna()
    rho = d.iloc[:, 0].rank(method='average').corr(d.iloc[:, 1].rank(method='average')) if len(d) > 1 else np.nan
    return (rho, np.nan)
class Hypergeom:
    @staticmethod
    def sf(x, M, n, N):
        lo, hi = max(int(x)+1, 0), min(int(n), int(N))
        if M < 0 or n > M or N > M: return np.nan
        den = math.comb(int(M), int(N))
        return sum(math.comb(int(n), k)*math.comb(int(M-n), int(N-k))/den
                   for k in range(lo, hi+1) if 0 <= k <= n and 0 <= N-k <= M-n)
stats.spearmanr = spearmanr; stats.hypergeom = Hypergeom
scipy.stats = stats; sys.modules['scipy'] = scipy; sys.modules['scipy.stats'] = stats
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import codes as C, spillover as SP, tourism as TM, telefonica_io as TIO
import indicators as I, eti as E, pipeline as P, validation as V

OUT = ROOT / 'outputs' / 'real'
OUT.mkdir(parents=True, exist_ok=True)
POP_PATH = ROOT / 'data' / 'public' / 'Padro_population_by_neighbourhood_2023_2025.csv'
MOB_PATH = ROOT / 'data' / 'telefonica' / 'mobility_monthly_od.csv'
TOURISM_ZIP = ROOT / 'data' / 'telefonica' / 'output_limite_legal_turismo_v2.zip'
CODEMAP_PATH = ROOT / 'data' / 'telefonica' / 'mobility_monthly_od_codemap.csv'

pop = SP.load_population(POP_PATH)
cmap = C.load_codemap(CODEMAP_PATH)
tv_b_all = TM.load_barrio_month(TOURISM_ZIP, cmap)
tv_c_all = TM.load_city_month(TOURISM_ZIP)
# Read segment-level mobility only to create the international-only flow stream.
# The report files contain aggregate performance metrics only, never trip counts.
mobseg = pd.read_csv(MOB_PATH, dtype={'origin': str, 'dest': str, 'segment': str}, parse_dates=['month'])
flows_all = TIO.load_monthly_aggregate(MOB_PATH)
flows_int = (mobseg[mobseg['segment'].eq('Internacional')]
             .groupby(['month', 'origin', 'dest'], as_index=False)['viajes'].sum()
             .rename(columns={'viajes': 'trips'}))
flows_int = flows_int[flows_int['origin'] != flows_int['dest']].reset_index(drop=True)

# Hard cutoff: 2025 is not even passed into these experiments.
end24 = pd.Timestamp('2024-12-01')
tv_b = tv_b_all[tv_b_all['month'] <= end24].copy()
tv_c = tv_c_all[tv_c_all['month'] <= end24].copy()
flows_all = flows_all[flows_all['month'] <= end24].copy()
flows_int = flows_int[flows_int['month'] <= end24].copy()

SPLITS = {
  'Jan-Jun -> Jul-Dec 2024 (Pol)': (('2024-01-01','2024-06-01'), ('2024-07-01','2024-12-01')),
  'Jan-Apr -> May-Aug 2024': (('2024-01-01','2024-04-01'), ('2024-05-01','2024-08-01')),
  'May-Aug -> Sep-Dec 2024': (('2024-05-01','2024-08-01'), ('2024-09-01','2024-12-01')),
}
WEIGHTS = {
  'equal4 (original)': {'pressure':1, 'growth':1, 'mix':1, 'spill':1},
  'no-pressure equal G/M/S': {'pressure':0, 'growth':1, 'mix':1, 'spill':1},
  'no-pressure 50/25/25': {'pressure':0, 'growth':0.50, 'mix':0.25, 'spill':0.25},
  'growth-only': {'pressure':0, 'growth':1, 'mix':0, 'spill':0},
}


def run_window(tv_bx, tv_cx, flowx, train, test):
    return P.run(pop, tv_bx, tv_cx, flowx,
                 ref=('2023-01-01','2023-12-01'), train=train, test=test,
                 k_saturated=10, k=10, rule='top_quartile')


def intl_growth_mix(vp, city, train_months, base_eligible):
    """YoY log growth of international visitors/resident, relative to city, averaged over training months."""
    cols = ['month','barrio','intl','population','completeness']
    b = vp[cols].copy()
    bp = b[cols].rename(columns={'intl':'intl_prev','population':'population_prev','completeness':'completeness_prev'})
    bp['month'] = bp['month'] + pd.DateOffset(years=1)
    d = b.merge(bp, on=['month','barrio'], how='left')
    c = city[['month','intl','population','completeness']].copy()
    cp = c.rename(columns={'intl':'intl_prev','population':'population_prev','completeness':'completeness_prev'})
    cp['month'] = cp['month'] + pd.DateOffset(years=1)
    c = c.merge(cp, on='month', how='left').set_index('month')
    cvalid = ((c['completeness'] >= I.MIN_COMPLETENESS) &
              (c['completeness_prev'] >= I.MIN_COMPLETENESS) &
              (c['intl'] > 0) & (c['intl_prev'] > 0) &
              (c['population'] > 0) & (c['population_prev'] > 0))
    c['city_intl_growth'] = np.where(cvalid,
        np.log((c['intl']/c['population'])/(c['intl_prev']/c['population_prev'])), np.nan)
    d = d[d['month'].isin(train_months)].copy()
    valid = ((d['completeness'] >= I.MIN_COMPLETENESS) &
             (d['completeness_prev'] >= I.MIN_COMPLETENESS) &
             (d['intl'] > 0) & (d['intl_prev'] > 0) &
             (d['population'] > 0) & (d['population_prev'] > 0))
    d['intl_growth_rel'] = np.where(valid,
        np.log((d['intl']/d['population'])/(d['intl_prev']/d['population_prev'])) -
        d['month'].map(c['city_intl_growth']), np.nan)
    g = d.groupby('barrio')['intl_growth_rel'].agg(['mean','count'])
    x = g['mean'].rename('intl_growth_mix')
    ref = base_eligible.reindex(x.index, fill_value=False) & (g['count'] >= 4)
    z = I.robust_z(x, ref=ref)
    return z.where(g['count'] >= 4), int(ref.sum())


def alt_spill(comp, flowx, sat, train_months):
    """Alternative spill score: YoY percent growth in saturated-origin trips per 1,000 residents."""
    t = SP.add_yoy(SP.spillover_table(flowx, pop, sat))
    w = t[t['month'].isin(train_months)]
    g = w.groupby('dest').agg(
        per1k_growth=('per1k_yoy_pct','median'), n_alt=('per1k_yoy_pct','count'),
        censoring=('censoring_rate','mean'), is_saturated=('is_saturated','max'),
        low_pop=('low_pop','max'))
    eligible = (~g['is_saturated'].astype(bool) & ~g['low_pop'].astype(bool) &
                (g['censoring'] <= 0.5) & (g['n_alt'] >= 4))
    z = I.robust_z(g['per1k_growth'], ref=eligible)
    # Keep a score for saturated barrios if measurable, as the existing composite does;
    # use eligible barrios only to set the robust-z reference distribution.
    measurable = (g['censoring'] <= 0.5) & (g['n_alt'] >= 4)
    out = comp.copy()
    out['spillover_z'] = z.reindex(out.index).where(measurable.reindex(out.index, fill_value=False))
    return out, int(eligible.sum()), g


def spearman(x, y):
    d = pd.concat([x.rename('x'), y.rename('y')], axis=1).dropna()
    if len(d) < 2: return np.nan
    return float(d['x'].rank(method='average').corr(d['y'].rank(method='average')))


def metrics(comp_scope, weights, target, target_eligible, universe, baseline_score,
            split, scope, target_label, mix_label, spill_label, weight_label, candidate):
    ranked = E.composite(comp_scope, weights, name='eti')
    score = ranked['eti'].where(ranked['eti_eligible']).reindex(universe)
    universe_valid = universe.intersection(target_eligible[target_eligible].index)
    # V.evaluate fixes the hit threshold to the eligible target universe.
    hits = V.hit_flags(target.reindex(universe_valid), 'top_quartile')
    # Rank each candidate within its available scores, matching validation.precision_at_k.
    candidate_scores = score.reindex(universe_valid).dropna()
    top = candidate_scores.sort_values(ascending=False, kind='mergesort').head(10).index
    hits_count = int(hits.reindex(top).fillna(False).sum())
    candidate_positive = int(hits.reindex(candidate_scores.index).fillna(False).sum())
    chance = 10*candidate_positive/len(candidate_scores) if len(candidate_scores) else np.nan
    baseline_scores = baseline_score.reindex(universe_valid).dropna()
    b = baseline_scores.sort_values(ascending=False, kind='mergesort').head(10).index
    base_hits = int(hits.reindex(b).fillna(False).sum())
    baseline_positive = int(hits.reindex(baseline_scores.index).fillna(False).sum())
    baseline_chance = 10*baseline_positive/len(baseline_scores) if len(baseline_scores) else np.nan
    return {
      'split':split,'scope':scope,'target':target_label,'candidate':candidate,
      'weights':weight_label,'mix':mix_label,'spillover':spill_label,
      'universe_n':len(universe_valid),'ranked_n':len(candidate_scores),
      'top10_count':len(top),'hits_top10':hits_count,'precision_at_10':hits_count/10,
      'chance_hits':round(chance,2) if pd.notna(chance) else np.nan,
      'baseline_chance_hits':round(baseline_chance,2) if pd.notna(baseline_chance) else np.nan,
      'baseline_hits':base_hits,'delta_vs_baseline':hits_count-base_hits,
      'spearman_vs_growth':spearman(candidate_scores, target.reindex(candidate_scores.index)),
      'eligible_hits_n':candidate_positive
    }

rows=[]; coverage=[]
orig_expected = TM.EXPECTED_SEGMENTS
for split, (train_tuple, test_tuple) in SPLITS.items():
    train_m = pd.date_range(*train_tuple, freq='MS')
    test_m = pd.date_range(*test_tuple, freq='MS')
    r_all = run_window(tv_b, tv_c, flows_all, train_tuple, test_tuple)
    comp_all = r_all['components'].copy()
    truth_all = r_all['truth']
    default = E.composite(comp_all, WEIGHTS['equal4 (original)'], name='eti')
    univ_total = default.index[default['eti_eligible'] & truth_all['growth_rel_log'].notna() &
                               truth_all['eligible_visitors'].reindex(default.index).fillna(False)]
    baseline_total = E.baseline_scores(comp_all)
    baseline_total_hits = int(V.hit_flags(truth_all['growth_rel_log'].reindex(univ_total), 'top_quartile').reindex(
        baseline_total.reindex(univ_total).dropna().sort_values(ascending=False,kind='mergesort').head(10).index).fillna(False).sum())
    mix_intl_z, mix_ref_n = intl_growth_mix(r_all['visitor_pressure'], r_all['city_pressure'], train_m,
                                             comp_all['eligible_visitors'])
    comp_mix_intl = comp_all.copy(); comp_mix_intl['mix_z'] = mix_intl_z.reindex(comp_mix_intl.index)
    comp_spill_alt, spill_alt_ref_n, spill_alt_tbl = alt_spill(comp_all, flows_all, r_all['saturated'], train_m)
    comp_mix_spill, spill_alt_ref_n2, _ = alt_spill(comp_mix_intl, flows_all, r_all['saturated'], train_m)
    current_spill_alt_mix, _, _ = alt_spill(comp_all, flows_all, r_all['saturated'], train_m)
    coverage.append({'split':split,'scope':'all visitors','intl_mix_ref_barris':mix_ref_n,
                     'alt_spill_eligible_barris':spill_alt_ref_n,
                     'alt_spill_median_months':float(spill_alt_tbl['n_alt'].median()),
                     'base_universe_total':len(univ_total),'base_hits_total':int(V.hit_flags(
                       truth_all['growth_rel_log'].reindex(univ_total),'top_quartile').sum()),
                     'baseline_hits_total':baseline_total_hits})

    # Full 2x2x4 factorial: mix definition x spillover definition x predeclared weight recipes.
    for mix_label, comp_m in [('original mix',comp_all),('intl-per-capita growth as mix',comp_mix_intl)]:
      for spill_label, comp_ms in [('original spillover',comp_m),('spill-per-capita growth',
          (comp_spill_alt if mix_label=='original mix' else comp_mix_spill))]:
        for weight_label, w in WEIGHTS.items():
          label=f'{weight_label} | {mix_label} | {spill_label}'
          rows.append(metrics(comp_ms,w,truth_all['growth_rel_log'],truth_all['eligible_visitors'],univ_total,
                              baseline_total,split,'all visitors','total visitor pressure',mix_label,
                              spill_label,weight_label,label))

    # International-only stream. The two international visit types are tourist and day trip;
    # their balance is used as the mix component since international share itself is 100% by construction.
    tv_b_i = tv_b[tv_b['origen'].eq('Internacional')].copy()
    tv_c_i = tv_c[tv_c['origen'].eq('Internacional')].copy()
    TM.EXPECTED_SEGMENTS = 2
    r_i = run_window(tv_b_i, tv_c_i, flows_int, train_tuple, test_tuple)
    comp_i = r_i['components'].copy()
    comp_i['mix_z'] = comp_i['mix_tourist_z']
    truth_i = r_i['truth']
    default_i = E.composite(comp_i, WEIGHTS['equal4 (original)'], name='eti')
    univ_i = default_i.index[default_i['eti_eligible'] & truth_i['growth_rel_log'].notna() &
                              truth_i['eligible_visitors'].reindex(default_i.index).fillna(False)]
    baseline_i = E.baseline_scores(comp_i)
    comp_i_alt, spill_i_ref_n, spill_i_tbl = alt_spill(comp_i, flows_int, r_i['saturated'], train_m)
    coverage.append({'split':split,'scope':'international only','intl_mix_ref_barris':int(
                       (comp_i['mix_tourist_z'].notna() & comp_i['eligible_visitors']).sum()),
                     'alt_spill_eligible_barris':spill_i_ref_n,
                     'alt_spill_median_months':float(spill_i_tbl['n_alt'].median()),
                     'base_universe_total':len(univ_total),'base_hits_total':np.nan,
                     'baseline_hits_total':np.nan})
    for spill_label, comp_is in [('original spillover',comp_i),('spill-per-capita growth',comp_i_alt)]:
      for weight_label,w in WEIGHTS.items():
        label=f'{weight_label} | international-only | international tourist/day-trip mix | {spill_label}'
        # Primary target: total visitor-pressure growth; compare with general pressure baseline.
        rows.append(metrics(comp_is,w,truth_all['growth_rel_log'],truth_all['eligible_visitors'],univ_total,
                            baseline_total,split,'international only','total visitor pressure',
                            'international tourist/day-trip mix',spill_label,weight_label,label))
        # Secondary target: international visitor-pressure growth; compare with international-pressure baseline.
        rows.append(metrics(comp_is,w,truth_i['growth_rel_log'],truth_i['eligible_visitors'],univ_i,
                            baseline_i,split,'international only','international visitor pressure',
                            'international tourist/day-trip mix',spill_label,weight_label,label))
    TM.EXPECTED_SEGMENTS = orig_expected

results=pd.DataFrame(rows)
coverage_df=pd.DataFrame(coverage)
results.to_csv(OUT/'proposal_experiments_2023_24.csv',index=False)
coverage_df.to_csv(OUT/'proposal_experiment_coverage_2023_24.csv',index=False)

# Summaries retain all variants, including duplicates where an unused component cannot affect the score.
summary=(results.groupby(['scope','target','candidate'],as_index=False)
         .agg(splits=('split','nunique'),mean_hits=('hits_top10','mean'),min_hits=('hits_top10','min'),
              max_hits=('hits_top10','max'),mean_baseline_hits=('baseline_hits','mean'),
              splits_beating_baseline=('delta_vs_baseline',lambda x:int((x>0).sum())),
              mean_delta_vs_baseline=('delta_vs_baseline','mean'),mean_spearman=('spearman_vs_growth','mean'),
              min_spearman=('spearman_vs_growth','min'),mean_chance_hits=('chance_hits','mean'),
              min_ranked=('ranked_n','min')))
summary['mean_hits']=summary['mean_hits'].round(2)
summary['mean_baseline_hits']=summary['mean_baseline_hits'].round(2)
summary['mean_delta_vs_baseline']=summary['mean_delta_vs_baseline'].round(2)
summary['mean_spearman']=summary['mean_spearman'].round(3)
summary['min_spearman']=summary['min_spearman'].round(3)
summary.to_csv(OUT/'proposal_experiments_summary_2023_24.csv',index=False)

# Print: control rows, best on objective-5 hits, best on registered Spearman criterion, and samples.
control=results[(results['split']==list(SPLITS)[0]) & (results['scope']=='all visitors') &
                (results['weights']=='equal4 (original)') & (results['mix']=='original mix') &
                (results['spillover']=='original spillover')]
control_growth=results[(results['split']==list(SPLITS)[0]) & (results['scope']=='all visitors') &
                (results['weights']=='growth-only') & (results['mix']=='original mix') &
                (results['spillover']=='original spillover')]
print('CONTROL POL SPLIT')
print(control[['candidate','hits_top10','chance_hits','baseline_hits','spearman_vs_growth','universe_n','ranked_n']].to_string(index=False))
print('\nGROWTH ONLY CONTROL')
print(control_growth[['candidate','hits_top10','chance_hits','baseline_hits','spearman_vs_growth','universe_n','ranked_n']].to_string(index=False))
for scope,target in [('all visitors','total visitor pressure'),('international only','total visitor pressure'),('international only','international visitor pressure')]:
  sub=summary[(summary['scope']==scope)&(summary['target']==target)].copy()
  print(f'\nTOP OBJECTIVE-5 AVG HITS | {scope} | {target}')
  print(sub.sort_values(['mean_hits','splits_beating_baseline','mean_spearman'],ascending=False).head(10).to_string(index=False))
  print(f'\nTOP SPEARMAN | {scope} | {target}')
  print(sub.sort_values(['mean_spearman','splits_beating_baseline','mean_hits'],ascending=False).head(8).to_string(index=False))
print('\nCOVERAGE')
print(coverage_df.to_string(index=False))
print('\nSPLIT RESULTS: equal4, 3-component equal, 50/25/25, growth-only, and all-changes combination')
sel=results[(results['scope']=='all visitors') & (results['mix'].isin(['original mix','intl-per-capita growth as mix'])) &
            (results['spillover'].isin(['original spillover','spill-per-capita growth'])) &
            (results['weights'].isin(['equal4 (original)','no-pressure equal G/M/S','no-pressure 50/25/25','growth-only'])) &
            (results['candidate'].str.contains('no-pressure 50/25/25') | (results['mix']=='original mix') | (results['spillover']=='original spillover'))]
print(sel[['split','candidate','hits_top10','baseline_hits','chance_hits','delta_vs_baseline','spearman_vs_growth','ranked_n']].to_string(index=False))
print('\nOUTPUTS')
print(OUT/'proposal_experiments_2023_24.csv')
print(OUT/'proposal_experiments_summary_2023_24.csv')
