"""E4: independent FP32 teacher/student downsizing and tone confusion."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from dfd.metrics import (component_error_counts, normalize_text, word_accuracy,
                         normalized_edit_similarity, tone_confusion_matrix)

COMPONENTS = ('base', 'modifier', 'tone')
MODELS = [('teacher', 42)] + [(m, s) for m in ('ti_ce', 'ti_dfd') for s in (42, 43, 44)]
TONE_PAIRS = [('hook','tilde'), ('tilde','hook'), ('acute','grave'), ('grave','acute')]


def read_run(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if not {'source_id', 'label', 'prediction'} <= set(reader.fieldnames or []):
            raise ValueError(f'{path}: expected source_id,label,prediction')
        records = {}
        for r in reader:
            sid = r['source_id']
            if not sid or sid in records or r['label'] is None or r['prediction'] is None:
                raise ValueError(f'{path}: invalid/duplicate row {sid!r}')
            records[sid] = (normalize_text(r['label']), normalize_text(r['prediction']))
    if not records:
        raise ValueError(f'{path}: empty predictions')
    return records


def per_word(records, ids):
    gt, pred = zip(*(records[i] for i in ids))
    counts = [component_error_counts(p, g) for g, p in zip(gt, pred)]
    a = np.array([[c[k] for k in ('base_errors','modifier_errors','tone_errors','insertions','deletions','total')] for c in counts], dtype=np.int64)
    return a, list(gt), list(pred)


def paired_bootstrap_teacher_student(teacher_predictions, student_predictions,
                                     ground_truths, resamples=1000, seed=42):
    """Paired word-level percentile CI. Component ER is micro-averaged.

    Relative changes use Teacher as baseline; undefined ratios are excluded
    and counted. Absolute deltas remain available when Teacher ER is zero.
    """
    n = len(ground_truths)
    if not n or len(teacher_predictions) != n or len(student_predictions) != n:
        raise ValueError('Expected nonempty aligned prediction lists')
    if resamples < 1:
        raise ValueError('resamples must be positive')
    def stats(preds):
        return np.array([[c['base_errors'], c['modifier_errors'], c['tone_errors'], c['total'],
                          word_accuracy([p], [g])]
                         for p,g in zip(preds, ground_truths)
                         for c in [component_error_counts(p,g)]], dtype=float)
    teacher, student = stats(teacher_predictions), stats(student_predictions)
    t, u = teacher.sum(axis=0), student.sum(axis=0)
    if t[3] == 0: raise ValueError('Zero GT character denominator')
    rng = np.random.default_rng(seed)
    abs_draws = np.full((resamples,3), np.nan)
    rel_draws = np.full((resamples,3), np.nan)
    word_draws = np.empty(resamples)
    for i in range(resamples):
        ids = rng.integers(0,n,size=n)
        a,b = teacher[ids].sum(axis=0), student[ids].sum(axis=0)
        word_draws[i] = (b[4]-a[4])/n
        if a[3] > 0:
            abs_draws[i] = (b[:3]-a[:3])/a[3]
            np.divide(b[:3]-a[:3],a[:3],out=rel_draws[i],where=a[:3]!=0)
    def ci(values):
        finite = values[np.isfinite(values)]
        return np.percentile(finite,[2.5,97.5]).tolist() if len(finite) else (None,None)
    def pct(x): return None if x is None else float(100*x)
    rows=[]
    for j,name in enumerate(COMPONENTS):
        rel = (u[j]-t[j])/t[j] if t[j] else None
        # A zero point-estimate denominator makes the relative CI unusable.
        lo,hi = ci(rel_draws[:,j]) if rel is not None else (None,None)
        al,ah = ci(abs_draws[:,j])
        valid = int(np.isfinite(rel_draws[:,j]).sum())
        rows.append(dict(component=name,baseline_er=float(t[j]/t[3]),target_er=float(u[j]/t[3]),
                         absolute_change_pp=pct((u[j]-t[j])/t[3]),relative_increase_pct=pct(rel),
                         relative_ci_low=pct(lo),relative_ci_high=pct(hi),absolute_ci_low_pp=pct(al),absolute_ci_high_pp=pct(ah),
                         repeats=resamples,finite_relative_repeats=valid,undefined_relative_repeats=resamples-valid,
                         ci_status='defined' if valid==resamples and rel is not None else 'partial' if lo is not None else 'undefined'))
    wl,wh=ci(word_draws)
    return rows,dict(baseline_word_acc=float(t[4]/n),target_word_acc=float(u[4]/n),delta_pp=pct((u[4]-t[4])/n),ci_low_pp=pct(wl),ci_high_pp=pct(wh))


def write_csv(path, rows, fields):
    with path.open('w',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True)
    p.add_argument('--output',type=Path,required=True)
    p.add_argument('--mode',choices=['pytorch','onnx'],default='pytorch')
    p.add_argument('--allow-partial',action='store_true')
    args=p.parse_args()
    spec=json.loads(args.manifest.read_text(encoding='utf-8'))
    if spec.get('backend')!=args.mode:
        raise ValueError('Manifest backend must match --mode; never mix PyTorch with ONNX')
    expected={(m,s,q) for m,s in MODELS for q in ('fp32',)}
    runs={}; audit=[]; hashes=set(); warnings=[]; reference=None
    for item in spec['runs']:
        key=(item['model'],int(item['seed']),item['precision'])
        if key not in expected or key in runs:
            raise ValueError(f'Unexpected/duplicate run {key}')
        path=Path(item['run_dir']); path=path if path.is_absolute() else args.manifest.parent/path
        predpath=path/'predictions/test.csv'
        records=read_run(predpath)
        labels={k:v[0] for k,v in records.items()}
        if reference is None: reference=labels
        if labels!=reference: raise ValueError(f'{path}: source_id or normalized labels differ; no inner-join dropping')
        info_path=path/'eval_info.json'; info=json.loads(info_path.read_text()) if info_path.exists() else {}
        split=info.get('splits',{}).get('test',{})
        h=split.get('lmdb_sha256')
        if h: hashes.add(h)
        else: warnings.append(f'{key}: missing test LMDB hash')
        if split.get('num_samples') not in (None,len(records)): raise ValueError(f'{key}: sample count mismatch')
        if info.get('precision') not in (None,key[2]): raise ValueError(f'{key}: eval_info precision mismatch')
        if info.get('case_sensitive') is True: raise ValueError(f'{key}: incompatible case-sensitive evaluation')
        checkpoint=item.get('source_checkpoint_sha256') or info.get('checkpoint_sha256')
        if not checkpoint: warnings.append(f'{key}: source checkpoint hash missing')
        if not item.get('source_checkpoint_sha256') and args.mode=='onnx': warnings.append(f'{key}: ONNX source checkpoint provenance not explicitly supplied')
        runs[key]=dict(records=records,checkpoint=checkpoint)
        audit.append(dict(model=key[0],seed=key[1],precision=key[2],run_dir=str(path),samples=len(records),lmdb_sha256=h,source_checkpoint_sha256=checkpoint,prediction_sha256=hashlib.sha256(predpath.read_bytes()).hexdigest()))
    if not runs: raise ValueError('No runs supplied')
    if len(hashes)>1: raise ValueError('Test LMDB hashes disagree')
    missing=sorted(expected-runs.keys())
    if missing and not args.allow_partial: raise ValueError(f'Missing runs: {missing}; use --allow-partial for preliminary analysis')
    ids=sorted(reference); matrices=[]; pairs=[]; metrics=[]; arrays={}
    for key, r in runs.items():
        a,gt,pred=per_word(r['records'],ids); arrays[key]=(gt,pred)
        tags=dict(model=key[0],seed=key[1],precision=key[2],backend=args.mode)
        den=a[:,5].sum(); sums=a.sum(axis=0)
        if not den: raise ValueError('Zero test denominator')
        metrics.append(tags|dict(num_words=len(ids),gt_chars=int(den),word_acc=word_accuracy(pred,gt),ned_score=float(np.mean([normalized_edit_similarity(p,g) for p,g in zip(pred,gt)])))|{k:float(sums[j]/den) for j,k in enumerate(('base_er','modifier_er','tone_er','insertion_rate','deletion_rate'))})
        matrix=tone_confusion_matrix(pred,gt)
        for g,row in matrix.items():
            total=sum(row.values())
            for t,n in row.items():
                rec=tags|dict(gt_tone=g,pred_tone=t,count=n,gt_aligned_total=total,row_rate=n/total if total else None)
                matrices.append(rec)
                if (g,t) in TONE_PAIRS: pairs.append(rec)
    comparisons=[]; skipped=[]; down=[]; word_rows=[]
    for m,s in MODELS:
        if m=='teacher': continue
        k1,k2=('teacher',42,'fp32'),(m,s,'fp32')
        if k1 not in arrays or k2 not in arrays:
            skipped.append(dict(kind='downsizing',baseline=k1,target=k2,reason='missing predictions')); continue
        gt,baseline=arrays[k1]; _,target=arrays[k2]
        rows,wa=paired_bootstrap_teacher_student(baseline,target,gt,resamples=1000,seed=42)
        tags=dict(kind='downsizing',backend=args.mode,baseline_model=k1[0],baseline_seed=k1[1],baseline_precision=k1[2],target_model=k2[0],target_seed=k2[1],target_precision=k2[2],num_words=len(gt),source='independent_teacher_student')
        down.extend(tags|r for r in rows)
        word_rows.append(tags|wa)
        base,tone=rows[0],rows[2]
        valid=all(x['ci_status']=='defined' for x in (base,tone))
        comparisons.append(tags|dict(tone_gt_base_nonoverlap=bool(tone['relative_ci_low']>base['relative_ci_high']) if valid else None))
    out=args.output;out.mkdir(parents=True,exist_ok=True)
    tags=['model','seed','precision','backend']
    matrixfields=tags+['gt_tone','pred_tone','count','gt_aligned_total','row_rate']
    pairfields=['kind','backend','baseline_model','baseline_seed','baseline_precision','target_model','target_seed','target_precision','num_words','source']
    bootfields=pairfields+['component','baseline_er','target_er','absolute_change_pp','relative_increase_pct','relative_ci_low','relative_ci_high','absolute_ci_low_pp','absolute_ci_high_pp','repeats','finite_relative_repeats','undefined_relative_repeats','ci_status']
    write_csv(out/'e4_all_metrics.csv',metrics,tags+['num_words','gt_chars','word_acc','ned_score','base_er','modifier_er','tone_er','insertion_rate','deletion_rate'])
    write_csv(out/'e4_bootstrap_teacher_student.csv',down,bootfields)
    write_csv(out/'e4_word_accuracy_delta.csv',word_rows,pairfields+['baseline_word_acc','target_word_acc','delta_pp','ci_low_pp','ci_high_pp'])
    write_csv(out/'e4_tone_confusion.csv',matrices,matrixfields)
    write_csv(out/'e4_tone_pair_comparison.csv',pairs,matrixfields)
    write_csv(out/'e4_rq1_decision.csv',comparisons,pairfields+['tone_gt_base_nonoverlap'])
    audit_data=dict(backend=args.mode,scope='test/all',seed=42,repeats=1000,ci='95% percentile',runs=audit,missing_runs=missing,skipped_comparisons=skipped,warnings=warnings,reference_lmdb_verified=False,teacher_distillation_checkpoint_verified=False,bootstrap_implementation='paired_bootstrap_teacher_student',quantization_recomputed=False)
    (out/'e4_audit.json').write_text(json.dumps(audit_data,indent=2,ensure_ascii=False)+'\n',encoding='utf-8')
    (out/'E4_REPORT.md').write_text(f'# E4 downsizing ({args.mode} FP32)\n\nRuns: {len(runs)}; test crops: {len(ids)}. Teacher–Student pairs: {len(down)//3}.\n\nMissing runs: {len(missing)}; skipped comparisons: {len(skipped)}; provenance warnings: {len(warnings)}. See e4_audit.json.\n\nRelative CIs use finite replicates only; partial CIs are flagged and excluded from the RQ1 decision. Tone rates are conditional on aligned equal-base/equal-modifier pairs. RQ1 is evaluated per pair for downsizing only, not for quantization or the full RQ1. Teacher checkpoint identity for distillation and reference LMDB require external verification. PyTorch and ONNX results must be reported separately.\n',encoding='utf-8')
    # Plot per-pair relative increase and CI; undefined intervals are omitted.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for kind, rows in [('downsizing',down)]:
        valid=[r for r in rows if r['ci_status']=='defined' and r['relative_increase_pct'] is not None]
        if not valid: continue
        fig,ax=plt.subplots(figsize=(10,max(3,len(valid)*0.32)))
        for i,r in enumerate(valid):
            lo,hi=r['relative_ci_low'],r['relative_ci_high']
            ax.hlines(i,lo,hi); ax.plot(r['relative_increase_pct'],i,'o')
        ax.set_yticks(range(len(valid)),[f"{r['baseline_model']} s{r['baseline_seed']} → {r['target_model']} s{r['target_seed']} / {r['component']}" for r in valid]); ax.invert_yaxis(); ax.axvline(0,linestyle='--'); ax.set_xlabel('Relative ER increase (%) and 95% percentile CI'); ax.set_title(kind); fig.tight_layout(); fig.savefig(out/f'e4_bootstrap_{kind}.png',dpi=160); plt.close(fig)
    for key in runs:
        rr=[r for r in matrices if (r['model'],r['seed'],r['precision'])==key]
        tones=list(dict.fromkeys(r['gt_tone'] for r in rr)); data=np.array([[next(r['row_rate'] for r in rr if r['gt_tone']==g and r['pred_tone']==t) for t in tones] for g in tones],dtype=float)
        fig,ax=plt.subplots(figsize=(6,5)); im=ax.imshow(data,vmin=0,vmax=1, cmap="YlGnBu"); fig.colorbar(im,ax=ax,label='Conditional row rate'); ax.set_xticks(range(6),tones,rotation=30); ax.set_yticks(range(6),tones); ax.set_xlabel('Prediction'); ax.set_ylabel('Ground truth'); ax.set_title(f'{key[0]} s{key[1]} {key[2]}');
        for i in range(6):
            for j in range(6):
                n=next(r['count'] for r in rr if r['gt_tone']==tones[i] and r['pred_tone']==tones[j]); ax.text(j,i,str(n),ha='center',va='center',color='black' if data[i,j]<0.5 else 'white',fontsize=8)
        fig.tight_layout(); fig.savefig(out/f'e4_tone_{key[0]}_s{key[1]}_{key[2]}.png',dpi=140); plt.close(fig)
    print(f'Wrote {out}: {len(down)//3} downsizing pairs; {len(warnings)} warnings')

if __name__=='__main__':
    main()
