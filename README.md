# Reference-guided 3D Editing

Research code for editing an existing 3D model with a reference image.

- tools/: project-specific workflow scripts.
- patches/: local compatibility changes against pinned upstream versions.
- ImageDream/, MV-Adapter/, snap_gtr/: upstream Git submodules.
- Data, checkpoints and generated outputs are not included.

## Initialize dependencies

    git submodule update --init --recursive
    git -C ImageDream apply ../patches/ImageDream.patch
    git -C MV-Adapter apply ../patches/MV-Adapter.patch
    git -C snap_gtr apply ../patches/snap_gtr.patch

Apply these patches once on a fresh checkout. They do not install dependencies
or download model weights.
