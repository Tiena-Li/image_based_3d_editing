"""Compare GT and generated views by index; this does not align their poses."""

from pathlib import Path

import click
from PIL import Image, ImageDraw


@click.command()
@click.option("--dataset", type=click.Choice(["edithero"]), required=True)
@click.option("--case", "case_name", required=True)
@click.option("--name", default="own_render_az15_elev40", show_default=True,
              help="Experiment prefix before _w_text and _wo_text")
def main(dataset, case_name, name):
    for value in (case_name, name):
        if Path(value).name != value or value == "..":
            raise click.UsageError("Case and experiment names must not be paths.")
    root = Path("results") / dataset / case_name
    rows = [
        ("GT target", root / "1_render_views/target", "rgb"),
        ("With text", root / "2_imagedream" / f"{name}_w_text", "gen"),
        ("Empty text + suffix", root / "2_imagedream" / f"{name}_wo_text", "gen"),
    ]
    paths = [[folder / f"{prefix}_{index:03d}.png" for index in range(4)]
             for _, folder, prefix in rows]
    missing = [str(path) for row in paths for path in row if not path.is_file()]
    if missing:
        raise click.ClickException("Missing images:\n" + "\n".join(missing))

    page = Image.new("RGB", (4 * 256, 3 * 284), "white")
    draw = ImageDraw.Draw(page)
    for row, ((label, _, _), files) in enumerate(zip(rows, paths)):
        for index, path in enumerate(files):
            with Image.open(path) as image:
                image = image.convert("RGBA").resize((256, 256), Image.LANCZOS)
            position = (index * 256, row * 284)
            draw.text(position, f"{label} | {path.name}", fill="black")
            page.paste(image, (position[0], position[1] + 28), image)
    output = root / "2_imagedream" / f"{name}_comparison.png"
    page.save(output)
    click.echo(f"Saved {output}")


if __name__ == "__main__":
    main()
