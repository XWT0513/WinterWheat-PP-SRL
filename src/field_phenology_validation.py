# -*- coding: utf-8 -*-
"""Retrospective field-trial timing consistency audit; no fitting or tuning.
Run from the repository; inputs are read from external data and results folders.
Optional: --root <project> or --input-dir <flat folder>, --output <folder>.
Requires pandas and numpy. No model fitting or input modification.
"""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
import pandas as pd

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--root', type=Path, help='Project root containing data and results')
    ap.add_argument('--input-dir', type=Path, help='Optional legacy flat input folder')
    ap.add_argument('--field-csv', type=Path, help='Optional explicit field observations CSV')
    ap.add_argument('--output', type=Path, help='Optional output folder')
    ap.add_argument('--bootstrap', type=int, default=20000)
    ap.add_argument('--seed', type=int, default=20261222)
    a = ap.parse_args()
    if a.bootstrap < 1000: ap.error('--bootstrap must be at least 1000')
    script_dir = Path(__file__).resolve().parent
    root = a.root or script_dir.parent
    results = root / 'results'
    e38 = results / 'E3_8_PAMP_Dynamic_Phenology_Physical_Productivity_Results'
    e33a = results / 'E3_3a_Enhanced_Physical_Tensor_Results'
    e310 = results / 'E3_10_PAMP_Spatiotemporal_MixedEffect_Residual_Results'
    names = ['E3_8_Phenology_Proxies.csv','01_State_Phenology_Anchors.csv','E3_10_Predictions_AllModels.csv','Run_manifest.json','JIA03_Field_Heading_Records_SourceAudited.csv']
    paths = dict(zip(names, [e38/names[0], e33a/names[1], e310/names[2], e38/names[3], root/'data'/names[4]]))
    if a.input_dir is not None:
        paths = {n:a.input_dir/n for n in names}
    if a.field_csv is not None:
        paths[names[4]] = a.field_csv
    o = a.output or ((a.input_dir/'JIA03_Final_Results') if a.input_dir is not None else results/'JIA03_Independent_Field_Phenology_Final')
    print('Input files:')
    for n, path in paths.items():
        print(f'  [{"OK" if path.is_file() else "MISSING"}] {path}')
    missing = [str(path) for path in paths.values() if not path.is_file()]
    if missing:
        ap.exit(2, '\nMissing required files:\n' + '\n'.join(missing) + '\nCheck --root or --field-csv. Use the E3.8 Run_manifest.json, not E3.10.\n')
    o.mkdir(parents=True, exist_ok=True)
    print(f'Output: {o}')
    p,s,y = [pd.read_csv(paths[n], dtype={'fips':str}) for n in names[:3]]
    m = json.loads(paths[names[3]].read_text(encoding='utf-8-sig'))
    f = pd.read_csv(paths[names[4]], dtype={'FIPS':str})
    hashes = {n:hashlib.sha256(paths[n].read_bytes()).hexdigest() for n in names}
    assert not m['smoke'] and not m['diagnostic_only'];assert hashes[names[1]]==next(v for k,v in m['files'].items() if k.endswith(names[1]))
    for d in (p,y):
        assert len(d)==1112 and d.fips.nunique()==218 and d.sample_key.is_unique
        assert (d.sample_key==d.year.astype(str)+'_'+d.fips).all()
    assert set(p.sample_key)==set(y.sample_key);assert len(s)==21 and not s.duplicated(['state_alpha','year']).any()
    peaks=p[[c for c in p if c.endswith('_peak_offset')]].to_numpy(float);count=np.isfinite(peaks).sum(1)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',RuntimeWarning);med=np.nanmedian(peaks,axis=1);spread=np.nanmax(peaks,axis=1)-np.nanmin(peaks,axis=1)
    support=(count>=2)&(spread<=20);assert np.array_equal(support,p.local_shift_supported.astype(bool));assert np.allclose(np.where(support,np.clip(med,-20,20),0),p.local_shift_days);assert np.allclose(med,p.canopy_peak_proxy_median,equal_nan=True)
    s['P1_State']=pd.to_datetime(s.HEADED).dt.dayofyear
    s['P0_Fixed']=[round(s.loc[(s.state_alpha==v.state_alpha)&(s.year!=v.year),'P1_State'].median()) for v in s.itertuples()]
    d=p.merge(s[['state_alpha','year','P0_Fixed','P1_State']],validate='many_to_one');d['P2_RawPeak']=d.P1_State+d.canopy_peak_proxy_median;d['P3_Dual']=d.P1_State+d.local_shift_days
    d=d.merge(y[['sample_key','yield_t_ha','S9_Mixed75_25']],on='sample_key',validate='one_to_one')
    assert not f.duplicated(['State','FIPS','Year','Site','Trial_Group','Source_File','Source_PDF_Page']).any()
    assert f.Year.between(2017,2023).all()
    f['sample_key']=f.Year.astype(str)+'_'+f.FIPS;raw=f.merge(d,on='sample_key',how='left',validate='many_to_one',indicator=True);assert (raw._merge=='both').all();assert (raw.State==raw.state_alpha).all()
    point=raw[raw.Heading_DOY.notna()].copy();assert (pd.to_datetime(point.Heading_Date).dt.dayofyear==point.Heading_DOY).all()
    cols=['P0_Fixed','P1_State','P2_RawPeak','P3_Dual'];keys=['sample_key','State','County','Year','Site'];g=point.groupby(keys,as_index=False).agg(Observed=('Heading_DOY','mean'),Trial_groups=('Heading_DOY','size'),**{c:(c,'first') for c in cols},Supported=('local_shift_supported','first'));assert g.sample_key.is_unique
    for c in cols:g[c+'_error']=g[c]-g.Observed
    g['Dual_abs_gain']=g.P1_State_error.abs()-g.P3_Dual_error.abs();g['County_verified_in_report']=g.State.eq('KS')
    groups={'All_point':g,'Common_raw_peak':g[g.P2_RawPeak.notna()],'Supported':g[g.Supported==1],'Fallback':g[g.Supported==0],'KS_report_county':g[g.State=='KS'],'OK_inferred_county':g[g.State=='OK']}
    groups.update({f"Year_{yr}":z for yr,z in g.groupby("Year")})
    groups["Exclude_known_irrigated"]=g[~g.sample_key.isin(point.loc[point.Trial_Group.eq("Irrigated"),"sample_key"])]
    groups['OK_50pct_heading']=g[g.State=='OK']
    groups["OK_exclude_known_irrigated"]=groups["Exclude_known_irrigated"].query("State == 'OK'")
    rows=[]
    for tag,z in groups.items():
        for c in cols:
            e=z[c+'_error'].dropna();rows.append(dict(Group=tag,Method=c,N=len(e),MAE=e.abs().mean(),RMSE=np.sqrt((e**2).mean()),Bias=e.mean()))
    stats=pd.DataFrame(rows);pairs=[]
    for tag,z in groups.items():
        v=z.Dual_abs_gain;pairs.append(dict(Group=tag,N=len(v),Mean_MAE_gain=v.mean(),Improved=int((v>0).sum()),Worse=int((v<0).sum()),Tied=int((v==0).sum())))
    intervals=raw[raw.Heading_DOY.isna()&raw.Heading_DOY_Min.notna()&raw.Heading_DOY_Max.notna()].copy()
    ir=[]
    for v in intervals.itertuples():
        for c in cols:
            q=getattr(v,c);dist=max(v.Heading_DOY_Min-q,q-v.Heading_DOY_Max,0) if np.isfinite(q) else np.nan;ir.append(dict(Sample=v.sample_key,Method=c,Lower=v.Heading_DOY_Min,Upper=v.Heading_DOY_Max,Predicted=q,Distance_to_interval=dist))
    for n,t in [('01_Matched_Trial_Records',raw),('02_Independent_Point_Units',g),('03_Timing_Metrics',stats),('04_Paired_Comparison',pd.DataFrame(pairs)),('05_Interval_Check',pd.DataFrame(ir)),('06_All_County_Year_References',d)]:t.to_csv(o/(n+'.csv'),index=False,encoding='utf-8-sig')
    (o/'Run_audit.json').write_text(json.dumps(dict(input_paths={n:str(path.resolve()) for n,path in paths.items()},hashes=hashes,n_point=len(g),n_interval=len(intervals),supported=int(support.sum()),notes=['Provisional site-to-county matching; OK and NE inferred, not verified.','Trial group means averaged equally within site-year; not county ground truth.','Fixed DOY is rounded training-year state median, matching JIA02b.','Raw peak unavailable for some units; compare on common subset.','No p-values: small clustered sample.','E3.8 manifest does not hash output proxy CSV or E3.10 predictions.']),indent=2),encoding='utf-8')
    # Paired county/year cluster resampling, separately (not a joint CI).
    g['FIPS']=g.sample_key.str.split('_').str[-1]
    rng=np.random.default_rng(a.seed)
    boot=[]
    contrasts=[('P0_Fixed','P3_Dual'),('P1_State','P3_Dual'),('P2_RawPeak','P3_Dual'),('P0_Fixed','P1_State')]
    for tag in ['All_point','Common_raw_peak','Supported','OK_50pct_heading','OK_exclude_known_irrigated']:
        z=groups[tag].copy();z['FIPS']=z.sample_key.str.split('_').str[-1]
        for base,target in contrasts:
            q=z.dropna(subset=[base+'_error',target+'_error']).copy()
            q['gain']=q[base+'_error'].abs()-q[target+'_error'].abs()
            for cluster in ['FIPS','Year']:
                ag=q.groupby(cluster).gain.agg(['sum','count']); k=len(ag)
                lo=hi=np.nan
                if k>=2:
                    ix=rng.integers(0,k,size=(a.bootstrap,k));v=ag['sum'].to_numpy()[ix].sum(1)/ag['count'].to_numpy()[ix].sum(1)
                    lo,hi=np.quantile(v,[.025,.975])
                boot.append(dict(Group=tag,Baseline=base,Target=target,Cluster=cluster,N=len(q),Clusters=k,Gain=q.gain.mean(),CI_low=lo,CI_high=hi,Replicates=a.bootstrap))
    b=pd.DataFrame(boot)
    b.to_csv(o/'07_Cluster_Bootstrap.csv',index=False,encoding='utf-8-sig')
    leave=[]
    for col in ['Year','FIPS','Site']:
        for key in sorted(g[col].unique()):
            z=g[g[col]!=key];leave.append(dict(Omitted_type=col,Omitted=str(key),N=len(z),Gain=z.Dual_abs_gain.mean()))
    l=pd.DataFrame(leave);l.to_csv(o/'08_Leave_One_Cluster_Out.csv',index=False,encoding='utf-8-sig')
    audit=raw[['State','County','FIPS','Year','Site','Trial_Group','Heading_Definition','Source_File','Source_PDF_Page','Notes']].copy()
    audit['Location_status']=np.where(audit.State.eq('KS'),'County reported; coordinates unverified','County inferred; coordinates unverified')
    audit.to_csv(o/'09_Location_Source_Audit.csv',index=False,encoding='utf-8-sig')
    meta=json.loads((o/'Run_audit.json').read_text(encoding='utf-8'));meta.update(bootstrap=a.bootstrap,seed=a.seed,county_clusters=int(g.FIPS.nunique()),year_clusters=int(g.Year.nunique()),location_status='Provisional; no independently verified station coordinates',cultivar_status='Published trial means only; no cultivar-level ranges except NE reported interval',bootstrap_note='Separate county and year percentile CIs, exploratory, no multiplicity adjustment or p-values.');(o/'Run_audit.json').write_text(json.dumps(meta,indent=2,ensure_ascii=False),encoding='utf-8')
    print(stats.to_string(index=False));print(pd.DataFrame(pairs).to_string(index=False));print(pd.DataFrame(ir).to_string(index=False))
if __name__=='__main__':main()
