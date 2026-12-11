"""Core modules for Decorrelated Representations with Energy-based Grouped Activations (DREGA + ANNA)."""

from kr.losses import (
    anna_loss,
    factorization_loss,
    drega_ebm_loss,
    drega_group_loss,
    drega_pred_loss,
    projection_orthogonality_loss,
)
from kr.modules import (
    BilinearEnergyHead,
    BlindSlotGroupingHead,
    FactorizedLatent,
    MaskedSlotPredictor,
    StructuredMLPClassifier,
)

__all__ = [
    "anna_loss",
    "factorization_loss",
    "drega_ebm_loss",
    "drega_group_loss",
    "drega_pred_loss",
    "projection_orthogonality_loss",
    "BilinearEnergyHead",
    "BlindSlotGroupingHead",
    "FactorizedLatent",
    "MaskedSlotPredictor",
    "StructuredMLPClassifier",
]
