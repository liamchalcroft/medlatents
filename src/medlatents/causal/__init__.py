"""Structural causal models over attributes, with flows as mechanisms.

A :class:`FlowSCM` models the joint distribution of a table of attributes
(subject, scanner, sequence, geometry, labels) along a causal graph. It
samples complete attribute profiles, imputes missing ones, and answers
counterfactual queries ("the same scan at 1 mm slices"), which then condition
an image model.
"""

from .codec import TabularCodec
from .diagnostics import consistency, noise_dependence, variable_scores
from .flow_scm import FlowSCM
from .graph import CausalGraph, Variable
from .refine import Refinement, fill_gaps, refine_mechanisms

__all__ = [
    "CausalGraph",
    "FlowSCM",
    "Refinement",
    "TabularCodec",
    "Variable",
    "consistency",
    "fill_gaps",
    "noise_dependence",
    "refine_mechanisms",
    "variable_scores",
]
