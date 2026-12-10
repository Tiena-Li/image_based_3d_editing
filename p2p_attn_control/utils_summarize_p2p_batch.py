"""Build an offline P2P batch report from saved target-error plots and metrics."""
import json
import os
import subprocess
from pathlib import Path
import numpy as np


def main():
    base = Path('results/edithero')
    manifest = json.loads((base/'p2p_batch_status.json').read_text())
    if manifest['status'] != 'complete':
        raise ValueError('Finish the batch before summarizing')
    modes = ['baseline','self','cross','both']
    labels = ['Pure SA','Self-attn replacement','Image cross-attn replacement','Self + image cross-attn replacement']
    records = {}
    for case in manifest['cases']:
        root = base/case/'05_03_p2p_ablation'
        data = json.loads((root/'metrics.json').read_text())
        assert all(check['inversion_equal'] and check['reconstruction_equal']
                   for mode,check in data['checks'].items() if mode != 'historical_baseline')
        values = {}
        for mode in modes:
            selected = [m for m in data['metrics'] if m['mode']==mode]
            values[mode] = {}
            for region in sorted({m['region'] for m in selected}):
                values[mode][region] = {}
                for metric in ['error_vs_target','change_vs_reconstruction']:
                    items = [m[metric] for m in selected if m['region']==region and m[metric] is not None]
                    values[mode][region][metric] = float(np.mean(items)) if items else None
        records[case] = dict(values=values,has_part_masks=data['has_part_masks'],checks=data['checks'])
    aggregates = {}
    for region,metric in [('full_image','error_vs_target'),('foreground','error_vs_target'),
                          ('edit_union','error_vs_target'),('unrelated','error_vs_target'),
                          ('unrelated','change_vs_reconstruction')]:
        eligible = [case for case in records if region in records[case]['values']['baseline']
                    and records[case]['values']['baseline'][region][metric] is not None]
        key = region+'/'+metric
        aggregates[key] = dict(cases=len(eligible),means={},improved_cases={},best_cases={})
        for mode in modes:
            vals=[records[c]['values'][mode][region][metric] for c in eligible]
            aggregates[key]['means'][mode] = float(np.mean(vals))
            aggregates[key]['improved_cases'][mode] = sum(
                records[c]['values'][mode][region][metric] < records[c]['values']['baseline'][region][metric]
                for c in eligible)
            aggregates[key]['best_cases'][mode] = sum(mode == min(modes,key=lambda m:records[c]['values'][m][region][metric])
                                                        for c in eligible)
    environment = dict(project_directory=str(Path.cwd().resolve()),
        machine_name=subprocess.check_output(['hostname'],text=True).strip(),
        machine_ip=subprocess.check_output(['hostname','-I'],text=True).split()[0],
        git_commit=subprocess.check_output(['git','rev-parse','HEAD'],text=True).strip())
    if os.environ.get('CODEX_THREAD_ID'):
        environment['codex_session_id'] = os.environ['CODEX_THREAD_ID']
    summary = dict(manifest=manifest,aggregates=aggregates,case_metrics=records,environment=environment)
    (base/'p2p_batch_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(aggregates,indent=2))
    print(base/'p2p_batch_summary.json')


if __name__ == '__main__':
    main()
