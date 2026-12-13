"""Post-training for medlatents generators.

- ``dpo``: DPO/IPO/KTO trainers per model type, and SPO.
- ``preference``: preference pairs, reward models, AI-feedback scorers.
- ``rl``: DDPO, GRPO, GARDO.
- ``distillation``: consistency models, reflow.
- ``self_play``: SPIN, rejection-sampling fine-tuning.

Only the DPO and preference APIs are re-exported here; import the others from
their subpackages.

Example:
    >>> from medlatents.post_training import DiscreteDPOTrainer, PostTrainingConfig
    >>> config = PostTrainingConfig(method="dpo", beta=0.1, lr=1e-5)
    >>> trainer = DiscreteDPOTrainer(model, copy.deepcopy(model), config)
    >>> trainer.train(preference_dataset)
"""

from .configs import (
    DDPO_STANDARD,
    DPO_LARGE,
    DPO_SMALL,
    DPO_STANDARD,
    GRPO_EFFICIENT,
    SPO_STANDARD,
    PostTrainingConfig,
)
from .dpo import (
    AutoregressiveDPOTrainer,
    BaseDPOTrainer,
    D3PMDPOTrainer,
    DiffusionDPOTrainer,
    DiscreteDPOTrainer,
    DiscreteFlowDPOTrainer,
    DPOLoss,
    DPOOutput,
    FlowDPOTrainer,
    MaskGITDPOTrainer,
    SPOStepOutput,
    SPOTrainer,
    StepPreferenceModel,
)
from .preference import (
    PreferenceDataset,
    PreferencePair,
    RankedSamples,
    RewardModel,
    RewardModelTrainer,
    StepwisePreference,
    collate_preference_pairs,
    create_reward_model,
)

__all__ = [
    # Configuration
    "PostTrainingConfig",
    "DPO_SMALL",
    "DPO_STANDARD",
    "DPO_LARGE",
    "SPO_STANDARD",
    "DDPO_STANDARD",
    "GRPO_EFFICIENT",
    # Preference Data
    "PreferencePair",
    "PreferenceDataset",
    "RankedSamples",
    "StepwisePreference",
    "collate_preference_pairs",
    "RewardModel",
    "RewardModelTrainer",
    "create_reward_model",
    # DPO/SPO Trainers and Outputs
    "AutoregressiveDPOTrainer",
    "BaseDPOTrainer",
    "D3PMDPOTrainer",
    "DiffusionDPOTrainer",
    "DiscreteDPOTrainer",
    "DiscreteFlowDPOTrainer",
    "DPOLoss",
    "DPOOutput",
    "FlowDPOTrainer",
    "MaskGITDPOTrainer",
    "SPOStepOutput",
    "SPOTrainer",
    "StepPreferenceModel",
]
