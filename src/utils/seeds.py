"""
Reproducibility utilities — deterministic random seeds.

Call :func:`set_global_seeds` once at the start of every experiment
run to ensure reproducible results across Python, NumPy, and PyTorch.

Usage::

    from src.utils.seeds import set_global_seeds
    set_global_seeds(42)
"""

from __future__ import annotations

import os
import random
from typing import Optional

from src.utils.logging_config import get_logger

logger = get_logger(__name__)


def set_global_seeds(seed: int = 42) -> None:
    """
    Set random seeds for all libraries used in the project.

    Parameters
    ----------
    seed : int
        The seed value.  Use the same seed across experiment runs for
        reproducibility.  Document the seed in experiment metadata.
    """
    # Python built-in
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)

    # NumPy
    try:
        import numpy as np
        np.random.seed(seed)
        logger.debug("NumPy seed set to %d", seed)
    except ImportError:
        pass

    # PyTorch
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
            # Deterministic algorithms (may reduce performance slightly)
            torch.backends.cudnn.deterministic = True
            torch.backends.cudnn.benchmark = False
        logger.debug("PyTorch seed set to %d", seed)
    except ImportError:
        pass

    logger.info("Global random seeds set to %d", seed)


def get_seed_info(seed: int = 42) -> dict:
    """
    Return a dict documenting the seed configuration for experiment records.

    Returns
    -------
    dict
        Keys: seed, python_hash_seed, numpy_available, torch_available,
        cuda_deterministic.
    """
    info: dict = {
        "seed": seed,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED", "unset"),
    }

    try:
        import numpy as np
        info["numpy_available"] = True
        info["numpy_version"] = np.__version__
    except ImportError:
        info["numpy_available"] = False

    try:
        import torch
        info["torch_available"] = True
        info["torch_version"] = torch.__version__
        info["cuda_deterministic"] = getattr(
            torch.backends.cudnn, "deterministic", None
        )
    except ImportError:
        info["torch_available"] = False

    return info
