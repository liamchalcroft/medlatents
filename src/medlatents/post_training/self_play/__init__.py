"""Self-play post-training.

- SPIN: DPO of real data against samples from a frozen copy of the model (Chen et al., 2024)
- RFT: fine-tune on the top-k reward samples of the model's own generations (Yuan et al., 2023)
"""

from .iterative import SPINTrainer
from .rejection import RFTTrainer

__all__ = [
    # SPIN
    "SPINTrainer",
    # RFT
    "RFTTrainer",
]
