"""Test for task 2_4 and verifying analytical gradients against numerical finite differences."""

# analytical gradient dL_dW1_ij

# finite difference approximation dL_dW1_ij = L(W1_ij + epsilon) - L(W1_ij - epsilon)/2*epsilon
epsilon = 10 ^ -5
