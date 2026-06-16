import torch


def solve(input: torch.Tensor, output: torch.Tensor, N: int):
    output.copy_(input[:N].sum().unsqueeze(0))