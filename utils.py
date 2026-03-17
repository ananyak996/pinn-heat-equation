import torch
import numpy as np

def analytical_solution(x, t, alpha=0.01):

    return np.sin(np.pi * x) * np.exp(-np.pi**2 * alpha * t)


def generate_training_data(n_boundary=50, n_initial=50, 
                          n_collocation=10000, device='cpu'):
    
    # Points at x=0
    x_bc_0 = torch.zeros(n_boundary, 1, device=device)  # All zeros
    # Points at x=1
    x_bc_1 = torch.ones(n_boundary, 1, device=device)   # All ones
    # Random times for both
    t_bc = torch.rand(n_boundary, 1, device=device)     # Random in [0,1]
    
    # Concatenate to get all boundary points
    x_bc = torch.cat([x_bc_0, x_bc_1], dim=0)  # Shape: (2*n_boundary, 1)
    t_bc = torch.cat([t_bc, t_bc], dim=0)      # Shape: (2*n_boundary, 1)
    u_bc = torch.zeros_like(x_bc)              # All should be 0
    
    boundary_data = {
        'x': x_bc,
        't': t_bc,
        'u': u_bc
    }
    
    # Initial Boundary Condition at t=0: u(x,0) = sin(πx)
    
    x_ic = torch.rand(n_initial, 1, device=device)  # Random x in [0,1]
    t_ic = torch.zeros(n_initial, 1, device=device) # All at t=0
    u_ic = torch.sin(torch.pi * x_ic)               # Should be sin(πx)
    
    initial_data = {
        'x': x_ic,
        't': t_ic,
        'u': u_ic
    }
    
    # Collocation points for PDE residual: Random (x,t) in [0,1]x[0,1]
    
    x_col = torch.rand(n_collocation, 1, device=device)  # Random x
    t_col = torch.rand(n_collocation, 1, device=device)  # Random t
    
    collocation_data = {
        'x': x_col,
        't': t_col
    }
    
    return boundary_data, initial_data, collocation_data