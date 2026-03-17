import torch

def compute_pde_residual(model, x, t, alpha=0.01):

    x = x.clone().detach().requires_grad_(True)
    t = t.clone().detach().requires_grad_(True)
    

    u = model(x, t)

    u_t = torch.autograd.grad(
        outputs=u,
        inputs=t,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]
    
    # Compute first derivative with respect to space
    u_x = torch.autograd.grad(
        outputs=u,
        inputs=x,
        grad_outputs=torch.ones_like(u),
        create_graph=True,
        retain_graph=True
    )[0]
    
    # Compute second derivative with respect to space
    u_xx = torch.autograd.grad(
        outputs=u_x,
        inputs=x,
        grad_outputs=torch.ones_like(u_x),
        create_graph=True,
        retain_graph=True
    )[0]
    
    # Compute PDE residual
    residual = u_t - alpha * u_xx
    
    return residual