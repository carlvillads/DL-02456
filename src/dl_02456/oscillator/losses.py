"""Loss functions for the oscillator model(s)."""

from torch import nn


def loss_physics(model: nn.Module):
    """L_phys in terms of W(l) and b(l), based on the derivative expressions from Task 1."""
    ...


def loss_IC(model: nn.Module):
    """L_IC in terms of W(l) and b(l), based on the derivative expressions from Task 1."""
    ...
