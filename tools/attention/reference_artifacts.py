"""Resolve shared inputs and remove byte-identical auxiliary artifacts."""
import hashlib
import json
from pathlib import Path


def artifact_path(output, relative):
    manifest = json.loads((output / 'manifest.json').read_text())
    target = manifest.get('artifact_references', {}).get(relative)
    return (output / target).resolve() if target else output / relative


def deduplicate(output, base):
    import os
    candidates = [p for p in base.rglob('*') if p.is_file()
                  and output not in p.parents and p.suffix in {'.png', '.pt'}]
    by_size = {}
    for p in candidates:
        by_size.setdefault(p.stat().st_size, []).append(p)
    manifest = json.loads((output / 'manifest.json').read_text())
    refs = manifest.setdefault('artifact_references', {})
    removed = 0
    for p in list(output.glob('*.png')) + list(output.glob('*.pt')) + list((output/'inputs').glob('*.png')):
        if p.name == 'overview.png':
            continue
        digest = hashlib.sha256(p.read_bytes()).digest()
        match = next((q for q in by_size.get(p.stat().st_size, [])
                      if hashlib.sha256(q.read_bytes()).digest() == digest), None)
        if match:
            refs[str(p.relative_to(output))] = os.path.relpath(match, output)
            # Persist the reference before deleting its verified identical copy.
            (output/'manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
            p.unlink()
            removed += 1
    inputs = output/'inputs'
    if inputs.exists() and not any(inputs.iterdir()):
        inputs.rmdir()
    return removed
