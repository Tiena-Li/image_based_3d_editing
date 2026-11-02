"""
Pick reference images from TRELLIS pre-rendered Objaverse shards for ImageDream demos.

For each object, choose the rendered view closest to a front view (Blender -Y) at low elevation,
re-center it with ~80% object fill, and save it with a caption from metadata.csv.
"""
import ast
import csv
import io
import json
import math
import tarfile
from pathlib import Path

import click
import numpy as np
from PIL import Image

DATA_ROOT = Path("/data3_nfs_clientshare/share/trellis_datasets")
DEFAULT_SHARD = DATA_ROOT / "ObjaverseXL_sketchfab_modelscope_new/raw/part_0001/shards-000000.tar"
METADATA = DATA_ROOT / "ObjaverseXL_sketchfab/metadata.csv"


def load_metadata():
    meta = {}
    with open(METADATA, newline="") as f:
        for row in csv.DictReader(f):
            if not row["captions"]:
                continue
            captions = ast.literal_eval(row["captions"])
            meta[row["sha256"]] = (float(row["aesthetic_score"]), min(captions, key=len))
    return meta


def pick_front_frame(frames, target_elev=5.0):
    """Blender world: z up, objects usually face -y"""
    best, best_cost = None, float("inf")
    for fr in frames:
        x, y, z = np.array(fr["transform_matrix"])[:3, 3]
        r = math.sqrt(x * x + y * y + z * z)
        elev = math.degrees(math.asin(z / r))
        azim = math.degrees(math.atan2(x, -y))  # 0 at -y
        cost = abs(elev - target_elev) + abs(azim)
        if cost < best_cost:
            best, best_cost = (fr["file_path"], elev, azim), cost
    return best


def recenter(im, fill=0.8, res=512):
    bbox = im.getbbox()
    if bbox is None:
        return None
    obj = im.crop(bbox)
    side = int(max(obj.size) / fill)
    out = Image.new("RGBA", (side, side), (0, 0, 0, 0))
    out.paste(obj, ((side - obj.width) // 2, (side - obj.height) // 2))
    return out.resize((res, res), Image.LANCZOS)


@click.command()
@click.option("--shard", type=str, default=str(DEFAULT_SHARD))
@click.option("--out_dir", type=str, required=True)
@click.option("--num", type=int, default=10)
@click.option("--min_aesthetic", type=float, default=6.0)
def main(shard, out_dir, num, min_aesthetic):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = load_metadata()

    with tarfile.open(shard) as tar:
        members = {m.name: m for m in tar.getmembers() if m.isfile()}
        sha_list = sorted({name.split("/")[0] for name in members})
        candidates = [s for s in sha_list if s in meta and meta[s][0] >= min_aesthetic]
        candidates.sort(key=lambda s: -meta[s][0])

        captions = {}
        for sha in candidates:
            if len(captions) >= num:
                break
            frames = json.load(tar.extractfile(members[f"{sha}/transforms.json"]))["frames"]
            file_path, elev, azim = pick_front_frame(frames)
            im = Image.open(io.BytesIO(tar.extractfile(members[f"{sha}/{file_path}"]).read())).convert("RGBA")
            im = recenter(im)
            if im is None:
                continue
            name = f"objv_{sha[:8]}"
            im.save(out_dir / f"{name}.png")
            captions[name] = meta[sha][1]
            print(f"{name}  view={file_path} elev={elev:.1f} azim={azim:.1f}  aesthetic={meta[sha][0]:.2f}  {meta[sha][1]}")

    with open(out_dir / "objaverse_captions.json", "w") as f:
        json.dump(captions, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
