"""Compare saved Source/Target attn1 weights without running ImageDream."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
GROUPS = ["View 0", "View 1", "View 2", "View 3", "Reference"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", default="edithero")
    parser.add_argument("--case", default="plane_nose_replace")
    parser.add_argument("--recording", default="debug_attention_stages")
    args = parser.parse_args()
    if any(Path(name).name != name or name in (".", "..") for name in vars(args).values()):
        parser.error("Use directory names, not paths")
    base = ROOT / "results" / args.dataset / args.case / args.recording / "attention"
    pairs = []
    for source_path in sorted((base / "sampling/source/reconstruction").glob("*/*attn1.json")):
        target_path = base / "sampling/target/edit" / source_path.parent.name / source_path.name
        source, target = [json.loads(path.read_text()) for path in (source_path, target_path)]
        for key in ("kind", "view", "side", "indices", "heads", "step", "timestep", "layer", "q_shape", "k_shape"):
            if source[key] != target[key]:
                raise ValueError(f"Mismatched {key}: {source_path}")
        if source["phase"] != "reconstruction" or target["phase"] != "edit":
            raise ValueError("Expected Source reconstruction and Target editing")
        weights = [np.asarray(data["weights"], dtype=float) for data in (source, target)]
        for value in weights:
            if not np.isfinite(value).all() or (value < 0).any() or not np.allclose(value.sum(-1), 1, atol=1e-5):
                raise ValueError("Invalid normalized attention weights")
        maps = [value.reshape(source["heads"], 5, source["side"], source["side"]) for value in weights]
        pairs.append((source, maps))
    if not pairs:
        parser.error("No paired sampling attn1 JSON files found")
    heads = range(min(3, min(data["heads"] for data, _ in pairs)))
    vmax = max(float(value[:len(heads), [0, 4]].max()) for _, maps in pairs for value in maps)
    delta_max = max(float(np.abs((maps[1] - maps[0])[:len(heads), [0, 4]]).max()) for _, maps in pairs)
    delta_max = max(delta_max, np.finfo(float).eps)
    output = base / "source_target_comparison"
    output.mkdir(exist_ok=True)
    figure, axes = plt.subplots(len(pairs), len(heads), figsize=(19, 3.8 * len(pairs)), squeeze=False,
                                layout="constrained")
    summary = []
    for pair_index, (data, maps) in enumerate(pairs):
        label = f"step {data['step']} | t={data['timestep']}"
        filename = f"step_{data['step']:02d}_t{data['timestep']:04d}_{data['layer']}"
        heat, heat_axes = plt.subplots(len(heads) * 2, 3, figsize=(11, 3.1 * len(heads) * 2),
                                      squeeze=False, layout="constrained")
        for head in heads:
            for group_row, group in enumerate((0, 4)):
                row = head * 2 + group_row
                for column, title in enumerate(("Source", "Target", "Target - Source")):
                    difference = column == 2
                    value = maps[1][head, group] - maps[0][head, group] if difference else maps[column][head, group]
                    image = heat_axes[row, column].imshow(value, cmap="RdBu_r" if difference else "hot",
                                                         vmin=-delta_max if difference else 0,
                                                         vmax=delta_max if difference else vmax,
                                                         interpolation="nearest")
                    heat_axes[row, column].set_title(f"Head {head} | {GROUPS[group]} | {title}")
                    heat_axes[row, column].set_xticks([])
                    heat_axes[row, column].set_yticks([])
                    if row == 0:
                        heat.colorbar(image, ax=heat_axes[:, column].tolist(), shrink=0.45)
            source_mass, target_mass = [value[head].sum(axis=(-2, -1)) for value in maps]
            axis = axes[pair_index, head]
            positions = np.arange(5)
            axis.bar(positions - 0.18, source_mass * 100, 0.36, label="Source")
            axis.bar(positions + 0.18, target_mass * 100, 0.36, label="Target")
            axis.set_xticks(positions, GROUPS)
            axis.set_ylim(0, 100)
            axis.set_ylabel("Attention mass (%)")
            axis.set_title(f"{label} | Head {head}")
            axis.legend()
        heat.suptitle(f"{args.case} | {label}\n{data['layer']}\n"
                      f"View {data['view']}: {len(data['indices'])} queries | Shared scales across all exported steps")
        heat.savefig(output / f"{filename}_difference.png", dpi=140)
        plt.close(heat)
        masses = [value.sum(axis=(-2, -1)) for value in maps]
        summary.append(dict(step=data["step"], timestep=data["timestep"], layer=data["layer"],
                            query_view=data["view"], query_tokens=len(data["indices"]),
                            source_mass=masses[0].tolist(), target_mass=masses[1].tolist(),
                            delta_mass=(masses[1] - masses[0]).tolist()))
    figure.suptitle("Source reconstruction vs Target editing | Averaged query attention, summed over each key frame")
    figure.savefig(output / "attention_mass.png", dpi=160)
    plt.close(figure)
    (output / "summary.json").write_text(json.dumps(dict(
        groups=GROUPS, displayed_heads=list(heads), shared_attention_vmax=vmax,
        shared_difference_limit=delta_max, comparisons=summary,
        note="Actual sampling trajectories differ in both conditioning and latent state; not a fixed-latent causal comparison.",
    ), indent=2) + "\n")
    print(output)
    for data in summary:
        print(data["step"], "Reference mass percentage-point changes:",
              [round(data["delta_mass"][head][4] * 100, 3) for head in heads])


if __name__ == "__main__":
    main()
