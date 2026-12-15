"""Run/resume P2P ablations for every local EditHero pair and plot target errors."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from tools.rendering.utils import MASK_NODES
from tools.attn_control_related.p2p_attn_control import load_config

PROJECT = Path(__file__).resolve().parents[3]
MODES = ['baseline', 'self', 'cross', 'both']
P2P_RUNNER = """import json, sys
from tools.attn_control_related.p2p_attn_control import load_config, run_p2p
run_p2p(load_config(**json.load(sys.stdin)))
"""
RENDER_RUNNER = """import json, sys
from argparse import Namespace
from importlib import import_module
import_module('tools.pipeline.1_render_views').main(Namespace(**json.load(sys.stdin)))
"""


def complete(root):
    try:
        config = json.loads((root/'config.json').read_text())
        expected = json.loads(json.dumps(load_config(
            case=root.parent.name, out=root, modes=MODES), default=str))
        config.setdefault('gt_mask_dir', None)
        config.setdefault('backend', 'sa')  # Historical runs predate backend selection.
        if any(k not in config or config[k] != v for k, v in expected.items()):
            return False
        for mode in MODES:
            for file in ['sde_inversion.pt',*[f'{kind}_{v:03d}.png' for kind in ['source','reconstruction','edited'] for v in range(4)]]:
                if not (root/mode/file).is_file():
                    return False
            if mode != 'baseline' and not (root/mode/'p2p_control.json').is_file():
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def worker(cases, gpu):
    outcomes = []
    for case in cases:
        start = time.time()
        base = PROJECT/'results/edithero'/case
        root = base/'05_03_p2p_ablation'
        root.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1', OMP_NUM_THREADS='8')
        reused = complete(root)
        try:
            with (root/'batch.log').open('w') as log:
                def run(*args, input_text=None):
                    print('COMMAND',sys.executable,*args,file=log,flush=True)
                    subprocess.run([sys.executable,*args],cwd=PROJECT,env=env,stdout=log,stderr=subprocess.STDOUT,
                                   check=True,input=input_text,text=True)
                for state in ['source','target']:
                    if not all((base/f'1_render_views/{state}/rgb_{v:03d}.png').exists() for v in range(4)):
                        run('-c', RENDER_RUNNER, input_text=json.dumps(
                            dict(dataset='edithero', case=case, state=state)))
                if not reused:
                    config = load_config(case=case, out=root, modes=MODES)
                    run('-c', P2P_RUNNER, input_text=json.dumps(config, default=str))
                if case in MASK_NODES:
                    run('tools/rendering/render_part_masks.py','--case',case)
                run('tools/attn_control_related/p2p_attn_control/1_compare.py','--case',case)
            outcome = dict(case=case,status='success',reused=reused,gpu=gpu,seconds=round(time.time()-start,2))
        except Exception as error:
            outcome = dict(case=case,status='failed',reused=reused,gpu=gpu,error=str(error),seconds=round(time.time()-start,2))
        (root/'batch_status.json').write_text(json.dumps(outcome,indent=2)+'\n')
        outcomes.append(outcome)
        print(json.dumps(outcome),flush=True)
    return outcomes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases',nargs='+')
    parser.add_argument('--gpus',nargs='+',type=int,default=[1])
    args = parser.parse_args()
    cases = args.cases or [p.name for p in sorted((PROJECT/'data/edithero').iterdir())
                          if p.is_dir() and len(list(p.glob('turn[0-9][0-9].glb')))==2]
    if len(set(cases)) != len(cases) or any(Path(c).name != c for c in cases):
        parser.error('Case names must be unique directory names')
    manifest = PROJECT/'results/edithero/p2p_batch_status.json'
    manifest.write_text(json.dumps(dict(cases=cases,gpus=args.gpus,status='running'),indent=2)+'\n')
    results = []
    with ThreadPoolExecutor(max_workers=len(args.gpus)) as pool:
        jobs = [pool.submit(worker,cases[i::len(args.gpus)],gpu) for i,gpu in enumerate(args.gpus)]
        for job in as_completed(jobs):
            results.extend(job.result())
    summary = dict(cases=cases,gpus=args.gpus,status='complete' if all(r['status']=='success' for r in results) else 'partial',results=results)
    manifest.write_text(json.dumps(summary,indent=2)+'\n')
    if summary['status'] != 'complete':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
