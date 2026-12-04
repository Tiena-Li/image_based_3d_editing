"""Build an offline P2P batch report from saved target-error plots and metrics."""
import base64
from html import escape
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
    images = {}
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
        images[case] = base64.b64encode((root/'differences_vs_target.png').read_bytes()).decode()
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
    rows=''
    for case,record in records.items():
        vals=[record['values'][mode]['foreground']['error_vs_target'] for mode in modes]
        best=min(vals)
        rows += '<tr><td>'+escape(case)+'</td>'+''.join(
            f'<td{(" class=best" if val==best else "")}>{val:.5f}</td>' for val in vals)+'</tr>'
    aggregate_rows=''
    for key,value in aggregates.items():
        aggregate_rows += '<tr><td>'+key+'</td><td>'+str(value['cases'])+'</td>'+''.join(
            f'<td>{value["means"][mode]:.5f}</td>' for mode in modes)+'</tr>'
    headers=''.join('<th>'+label+'</th>' for label in labels)
    source=json.dumps(images)
    html='''<!doctype html><html><meta charset="utf-8"><title>P2P all-case batch</title>
<style>body{font:16px system-ui;max-width:1400px;margin:30px auto;color:#222}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #ddd;padding:7px;text-align:right}td:first-child,th:first-child{text-align:left}.best{background:#d8f0dc;font-weight:bold}img{width:100%}select{font-size:18px;padding:8px}pre{white-space:pre-wrap}</style>
<h1>P2P batch: all local EditHero pairs</h1>
<p>All modes use ImageDream, SA, seed42 and 27 steps, with no latent blending. Self replacement uses 4x4/8x8/16x16 spatial layers for steps1-10; image cross replacement uses all layers for steps1-21. Only A is replaced; V stays in the target branch and text attention is unchanged. Target view0 is input; views1-3 are held-out comparisons.</p>
<h2>Case means, then equally weighted across cases</h2><p>RGB MAE in [0,1], lower is better. Foreground is the union of source/target alpha. Part-region metrics apply only to the cases with aligned part masks. No 3D reconstruction or geometry benchmark was performed. One seed per case.</p><table><tr><th>Metric</th><th>Cases</th>'''+headers+'</tr>'+aggregate_rows+'''</table><h2>Foreground target error by case</h2><table><tr><th>Case</th>'''+headers+'</tr>'+rows+'''</table><h2>Target difference figures</h2><select id="case"></select><p id="caption"></p><img id="figure">
<script>const images='''+source+''';const selection=document.getElementById('case');for(const name of Object.keys(images)){let option=document.createElement('option');option.value=name;option.textContent=name;selection.appendChild(option)}function show(){document.getElementById('figure').src='data:image/png;base64,'+images[selection.value];document.getElementById('caption').textContent=selection.value}selection.onchange=show;show();</script>
<h2>Execution and validation</h2><pre>'''+escape(json.dumps(dict(environment=environment,batch=manifest),indent=2))+'''</pre><p>Each case passed identical inversion and source reconstruction controls. Historical baseline comparisons are recorded where comparable prior outputs exist; unavailable history is not counted as a match. Raw metrics and validation details are embedded below for offline use.</p><script type="application/json" id="raw-data">'''+json.dumps(summary)+'''</script></html>'''
    (base/'p2p_batch_report.html').write_text(html)
    print(json.dumps(aggregates,indent=2))
    print(base/'p2p_batch_report.html')


if __name__ == '__main__':
    main()
