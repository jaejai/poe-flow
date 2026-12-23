"""
Setup for the NVIDIA StyleGAN2-ADA code in src/ada.

Adds src/ada to sys.path so that `legacy` and `training.networks` can be imported.
The custom CUDA kernels of ADA did not build in our environment (nvcc/toolkit
mismatch), so the pure-PyTorch reference ops are used. This module turns off the
related messages and stops upfirdn2d/bias_act from retrying the build on every call.
"""

import os
import sys
import warnings

_ADA = os.path.join(os.path.dirname(__file__), "ada")
_DONE = False


def setup_ada():
    global _DONE
    if _DONE:
        return
    if _ADA not in sys.path:
        sys.path.insert(0, _ADA)

    warnings.filterwarnings("ignore", message="Failed to build CUDA kernels")
    warnings.filterwarnings("ignore", message=".*align should be passed.*")  # numpy deprecation in the ADA unpickler

    from torch_utils import custom_ops
    custom_ops.verbosity = "none"                       # no plugin setup prints

    # use the pure-PyTorch reference ops, do not retry the build
    from torch_utils.ops import upfirdn2d, bias_act
    upfirdn2d._inited = True; upfirdn2d._plugin = None
    bias_act._inited = True;  bias_act._plugin = None

    _DONE = True
