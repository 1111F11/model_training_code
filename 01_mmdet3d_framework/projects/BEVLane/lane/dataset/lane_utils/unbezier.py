import numpy as np
import torch
from math import factorial

def comb(n, k):
    return factorial(n) // (factorial(k) * factorial(n - k))

def unbezier(lanes, fix_point_nums=11, dim=3):
    '''
    lanes: (num_lanes, 3*controls)
    return: (num_lanes, fix_points, 3)
    '''
    if lanes.shape[-1] != dim:
        lanes = lanes.reshape(-1, lanes.shape[-1] // dim, dim)
    n_points = fix_point_nums
    n_control = lanes.shape[1]
    A = np.zeros((n_points, n_control))
    t = np.arange(n_points) / (n_points - 1)
    for i in range(n_points):
        for j in range(n_control):
            A[i, j] = comb(n_control - 1, j) * np.power(1 - t[i], n_control - 1 - j) * np.power(t[i], j)
    bezier_A = torch.tensor(A, dtype=torch.float32)
    bezier_A = bezier_A.to(lanes.device)
    lanes = torch.tensor(lanes, dtype=torch.float32)
    lanes = torch.einsum('ij,njk->nik', bezier_A, lanes)
    return lanes
