"""Retrieve exact historical figure outputs from the user's local original ZIP.
No photograph or derived photograph is shipped in this repository.
"""
import argparse
import base64
import csv
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile


def restore(archive, output, manifest='results/historical_figures_manifest.csv'):
    out=Path(output);out_root=Path('results/runs').resolve()
    if out_root not in out.resolve().parents:raise ValueError('Historical photos must stay under ignored results/runs/')
    if out.exists():raise FileExistsError(out)
    with Path(manifest).open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
    with ZipFile(archive) as z: raw=z.read('main.ipynb')
    nb=json.loads(raw);images={}
    for r in rows:
        name=r['filename']
        if Path(name).name!=name or not name.endswith('.png'):raise ValueError('Invalid figure filename')
        if hashlib.sha256(raw).hexdigest()!=r['notebook_sha256']:raise ValueError('Notebook bytes do not match provided historical archive')
        value=nb['cells'][int(r['cell_index'])]['outputs'][int(r['output_index'])]['data']['image/png']
        png=base64.b64decode(''.join(''.join(value).split()),validate=True)
        if hashlib.sha256(png).hexdigest()!=r['sha256']:raise ValueError('Historical image hash mismatch')
        images[name]=png
    out.mkdir(parents=True,exist_ok=False)
    for name,png in images.items():(out/name).write_bytes(png)
    print(f'Restored {len(images)} exact original figures locally in {out}')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--archive',required=True);p.add_argument('--output',default='results/runs/historical_images');a=p.parse_args();restore(a.archive,a.output)
