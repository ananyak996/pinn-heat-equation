import torch
import numpy as np
import matplotlib.pyplot as plt
from model import PINN

def analytical_solution(x, t, alpha=0.01):
    return np.sin(np.pi * x) * np.exp(-np.pi**2 * alpha * t)

def evaluate():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    
    model = PINN().to(device)
    model.load_state_dict(torch.load('pinn_model.pt', map_location=device))
    model.eval()
    
    x_test = np.linspace(0, 1, 100)
    t_test = np.linspace(0, 1, 100)
    X, T = np.meshgrid(x_test, t_test)
    
    x_flat = torch.FloatTensor(X.flatten().reshape(-1, 1)).to(device)
    t_flat = torch.FloatTensor(T.flatten().reshape(-1, 1)).to(device)
    
    with torch.no_grad():
        u_pred = model(x_flat, t_flat).cpu().numpy().reshape(X.shape)
    
    u_exact = analytical_solution(X, T)
    error = np.abs(u_pred - u_exact)
    
    mean_error = np.mean(error)
    max_error = np.max(error)
    rel_error = np.mean(error / (np.abs(u_exact) + 1e-8)) * 100
    
    print("\\n" + "="*50)
    print("EVALUATION RESULTS")
    print("="*50)
    print(f"Mean Absolute Error: {mean_error:.6f}")
    print(f"Max Absolute Error:  {max_error:.6f}")
    print(f"Mean Relative Error: {rel_error:.2f}%")
    print("="*50 + "\\n")
    
    fig = plt.figure(figsize=(18, 5))
    
    ax1 = fig.add_subplot(131)
    c1 = ax1.contourf(X, T, u_pred, levels=20, cmap='hot')
    ax1.set_xlabel('x')
    ax1.set_ylabel('t')
    ax1.set_title('PINN Solution')
    plt.colorbar(c1, ax=ax1)
    
    ax2 = fig.add_subplot(132)
    c2 = ax2.contourf(X, T, u_exact, levels=20, cmap='hot')
    ax2.set_xlabel('x')
    ax2.set_ylabel('t')
    ax2.set_title('Analytical Solution')
    plt.colorbar(c2, ax=ax2)
    
    ax3 = fig.add_subplot(133)
    c3 = ax3.contourf(X, T, error, levels=20, cmap='viridis')
    ax3.set_xlabel('x')
    ax3.set_ylabel('t')
    ax3.set_title('Absolute Error')
    plt.colorbar(c3, ax=ax3)
    
    plt.tight_layout()
    plt.savefig('comparison.png', dpi=150)
    
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    times = [0.0, 0.25, 0.5, 1.0]
    
    for idx, t_val in enumerate(times):
        ax = axes[idx // 2, idx % 2]
        t_idx = int(t_val * 99)
        
        ax.plot(x_test, u_pred[t_idx, :], 'b-', linewidth=2, label='PINN')
        ax.plot(x_test, u_exact[t_idx, :], 'r--', linewidth=2, label='Exact')
        ax.set_xlabel('x')
        ax.set_ylabel('u')
        ax.set_title(f't = {t_val}')
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('snapshots.png', dpi=150)
    print("Results saved to comparison.png and snapshots.png")

if __name__ == "__main__":
    evaluate()