"""P2P ablation API; numbered scripts are command-line entry points."""
from importlib import import_module

_runner = import_module(__name__ + '.0_run_p2p')
load_config = _runner.load_config
run_p2p = _runner.run_p2p
