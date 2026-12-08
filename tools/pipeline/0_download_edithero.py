"""Download official EditHero pairs without modifying the assets."""

import argparse
import hashlib
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path


REVISION = "dba807e8c98f995bc0fad144da38b574d4539fb5"
REPO = "https://huggingface.co/datasets/AlayaLab/EditHero"
CASES = {
    "canopy_removal": ("A/1a3267df_s0", 5),
    "chair_armrests_add": ("A/b35ed42a_s0", 4),
    "robot_arm_replace": ("P/2052bc05_s0", 1),
    "microphone_grille_retexture": ("M/n20260912d_b0a2d8c6_s40000", 1),
    "mushroom_removal": ("R/f76addb8_s1", 3),
    "snowman_hat_removal": ("R/n20260912a_0833f81d_s10001", 3),
    "tower_roof_removal": ("R/50c96950_s0", 2),
    "lantern_cap_replace": ("P/14ac6148_s1", 6),
    "teacup_replace": ("P/n20260912b_d86a4c5b_s20006", 1),
    "toy_car_wheels_replace": ("P/c59905de_s0", 1),
    "plane_nose_replace": ("P/8e07cd51_s0", 1),
    "robot_cap_replace": ("P/ec939f74_s0", 3),
    "lantern_red_cap_replace": ("P/14ac6148_s1", 4),
    "archer_shield_replace": ("P/10081d39_s0", 1),
    "lantern_shade_replace": ("P/14ac6148_s0", 3),
    "car_leaf_replace": ("P/c59905de_s1", 6),
    "robot_ring_replace": ("P/2052bc05_s1", 1),
}
VIEWS = ("view0_cond", *(f"view{index}_heldout" for index in range(1, 4)))


def fetch(relative, cache, base):
    destination = cache / relative
    if destination.is_file():
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {relative}", flush=True)
    # Only publish a cache entry after the download succeeds.
    with tempfile.TemporaryDirectory(dir=destination.parent) as staging:
        temporary = Path(staging) / destination.name
        subprocess.run(
            ["curl", "-fL", "--retry", "2", "--connect-timeout", "15",
             "--speed-time", "60", "--speed-limit", "1024",
             "-o", str(temporary), f"{base}/resolve/{REVISION}/{relative}"],
            check=True,
        )
        temporary.replace(destination)
    return destination


def pair_members(chain, turn):
    source, target = f"turn{turn - 1:02d}", f"turn{turn:02d}"
    return {
        "states": {f"data/states/{chain}/{step}.glb": f"{step}.glb"
                   for step in (source, target)},
        "renders": {f"data/renders/{chain}/{step}/{view}.png": f"{role}_views/{view}.png"
                    for role, step in (("source", source), ("target", target)) for view in VIEWS},
        "part_masks": {f"data/part_masks/{chain}/{target}/{kind}_{view}.png":
                       f"{target}_masks/{kind}_{view}.png"
                       for kind in ("source", "target", "edit") for view in VIEWS},
    }


def extract(archive, members, folder):
    remaining = members.copy()
    with tarfile.open(archive, "r:") as bundle:
        for member in bundle:
            if member.name not in remaining:
                continue
            if not member.isfile():
                raise ValueError(f"Not a regular file: {member.name}")
            output = folder / remaining.pop(member.name)
            output.parent.mkdir(parents=True, exist_ok=True)
            with bundle.extractfile(member) as source, output.open("wb") as target:
                shutil.copyfileobj(source, target)
            if not remaining:
                return
    raise ValueError(f"Missing from {archive}: {', '.join(remaining)}")


def download_case(case, root, cache, base):
    chain, turn = CASES[case]
    family = chain.split("/", 1)[0]
    destination = root / case
    groups = pair_members(chain, turn)
    outputs = [name for members in groups.values() for name in members.values()]
    if destination.exists():
        if not all((destination / name).is_file() for name in outputs):
            raise ValueError(f"Incomplete existing directory: {destination}. Use another --out-dir.")
        print(f"Using existing files: {destination}")
        return

    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as temporary:
        folder = Path(temporary)
        chains = json.loads(fetch("data/chains.json", cache, base).read_text())
        record = next(row for row in chains if row["chain"] == chain)
        cameras = json.loads(fetch("data/cameras.json", cache, base).read_text())
        for group, members in groups.items():
            extract(fetch(f"data/{group}/{family}.tar", cache, base), members, folder)
        reference = "target_views/view0_cond.png"
        (folder / "instruction.txt").write_text(record["instructions"][turn - 1] + "\n", encoding="utf-8")
        provenance = {
            "dataset": REPO,
            "revision": REVISION,
            "chain": chain,
            "turn": turn,
            "reference_image": reference,
            "official_camera_rig": cameras[chain],
            "sha256": {name: hashlib.sha256((folder / name).read_bytes()).hexdigest() for name in outputs},
        }
        (folder / "verification.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        folder.rename(destination)
    print(f"Saved {destination}; reference: {destination / reference}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs="+", choices=sorted(CASES), required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("data/edithero"))
    parser.add_argument("--cache-dir", type=Path, default=Path("data/.edithero_archives") / REVISION)
    parser.add_argument("--mirror", action="store_true", help="Use hf-mirror.com instead of huggingface.co")
    args = parser.parse_args()
    base = REPO.replace("huggingface.co", "hf-mirror.com") if args.mirror else REPO
    try:
        for case in args.case:
            download_case(case, args.out_dir, args.cache_dir, base)
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"EditHero download failed: {error}\n")


if __name__ == "__main__":
    main()
