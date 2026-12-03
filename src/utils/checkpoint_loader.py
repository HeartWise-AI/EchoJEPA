# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import functools
import os
import pickle
import random
import threading
import time
from typing import Any

import torch
from torch.serialization import MAP_LOCATION

from src.utils.logging import get_logger

logger = get_logger(os.path.basename(__file__))

_loading = threading.local()


def _refuse_during_weights_only_load(jit_load):
    @functools.wraps(jit_load)
    def load(*args, **kwargs):
        if getattr(_loading, "weights_only", False):
            raise pickle.UnpicklingError("A TorchScript archive is not a checkpoint of weights: refused, not run.")
        return jit_load(*args, **kwargs)

    return load


if torch.__version__ < "2.6":
    # torch < 2.6 hands a TorchScript archive to `torch.jit.load` even with `weights_only=True`, and loading it
    # runs the archive's code (GHSA-53q9-r3pm-6pq6). torch 2.6 refuses it; so do `load_weights` and
    # `robust_checkpoint_loader`.
    torch.jit.load = _refuse_during_weights_only_load(torch.jit.load)


def load_weights(f, map_location: MAP_LOCATION = "cpu", **load_kwargs: Any) -> Any:
    """
    `torch.load(f, weights_only=True)`, with a TorchScript archive refused, not run, on every torch version.
    Pass an open file or buffer to load the bytes that were checked (e.g. hashed) before, not the path again.
    """
    previous = getattr(_loading, "weights_only", False)
    _loading.weights_only = True
    try:
        return torch.load(f, map_location=map_location, weights_only=True, **load_kwargs)
    finally:
        _loading.weights_only = previous


def robust_checkpoint_loader(
    r_path: str, map_location: MAP_LOCATION = "cpu", max_retries: int = 3, **load_kwargs: Any
) -> Any:
    """
    Loads a checkpoint from a path, retrying up to max_retries times if the checkpoint is not found.
    `load_kwargs` go to `torch.load` (e.g. `mmap=True`). The checkpoint is read with `weights_only=True`
    (the `torch.load` default only from torch 2.6), so a file holding anything but tensors and plain
    containers, such as pickled code or a TorchScript archive, is refused, not run.
    """
    load_kwargs.setdefault("weights_only", True)
    retries = 0

    while retries < max_retries:
        previous = getattr(_loading, "weights_only", False)
        _loading.weights_only = bool(load_kwargs["weights_only"])
        try:
            return torch.load(r_path, map_location=map_location, **load_kwargs)
        except pickle.UnpicklingError:
            raise
        except Exception as e:
            logger.warning(f"Encountered exception when loading checkpoint {e}")
            retries += 1
            if retries < max_retries:
                sleep_time_s = (2**retries) * random.uniform(1.0, 1.1)
                logger.warning(f"Sleeping {sleep_time_s}s and trying again, count {retries}/{max_retries}")
                time.sleep(sleep_time_s)
                continue
            else:
                raise e
        finally:
            _loading.weights_only = previous
