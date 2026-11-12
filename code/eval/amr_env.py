"""Path conventions of the evaluation script (environment variables)."""

import os
import sys

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(EVAL_DIR, "..", ".."))
MODEL_DIR = os.path.join(REPO, "code", "model")
_HELP = any(a in ("-h", "--help") for a in sys.argv[1:])


def _need(name, what):
    v = os.environ.get(name)
    if v:
        return v
    if _HELP:  # let --help work without any configuration
        return "$" + name
    sys.exit(f"environment variable {name} is not set: {what}")


def workspace():
    return _need(
        "AMR_WORKSPACE",
        "directory with ACDC_preprocessed_sitk/ and results/exp_main/ (see README)",
    )


def data_root():
    return os.environ.get("DATA_ROOT") or workspace()


def exp_root():
    return os.environ.get("EXP_ROOT") or os.path.join(workspace(), "results", "exp_main")


def split_dir():
    return os.environ.get("SPLIT_DIR") or os.path.join(REPO, "splits")
