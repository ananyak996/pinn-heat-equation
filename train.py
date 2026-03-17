import torch
import torch.optim as optim
from model import PINN
from pde import compute_pde_residual
from utils import generate_training_data
import matplotlib.pyplot as plt

def train_pinn(model, boundary_data, initial_data, collocation_data,
               epochs=5000, lr=1e-3, alpha=0.01, device='cpu'):

    # Adam optimizer - adaptive learning rate
    # It adjusts learning rate for each parameter automatically
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Extract data and move to device
    x_bc = boundary_data['x'].to(device)
    t_bc = boundary_data['t'].to(device)
    u_bc = boundary_data['u'].to(device)
    
    x_ic = initial_data['x'].to(device)
    t_ic = initial_data['t'].to(device)
    u_ic = initial_data['u'].to(device)
    
    x_col = collocation_data['x'].to(device)
    t_col = collocation_data['t'].to(device)
    
    # Storage for training history
    history = {
        'total_loss': [],
        'bc_loss': [],
        'ic_loss': [],
        'pde_loss': []
    }
    
    # TRAINING LOOP
    for epoch in range(epochs):
        
        # Zero gradients from previous iteration
        optimizer.zero_grad()
        
        # COMPUTE BOUNDARY LOSS 
        u_bc_pred = model(x_bc, t_bc)
        
        # Mean squared error between prediction and truth
        loss_bc = torch.mean((u_bc_pred - u_bc)**2)
        
        # COMPUTE INITIAL CONDITION LOSS
        u_ic_pred = model(x_ic, t_ic)
        
        loss_ic = torch.mean((u_ic_pred - u_ic)**2)
        
        # COMPUTE PDE RESIDUAL LOSS 
        residual = compute_pde_residual(model, x_col, t_col, alpha)
        
        # Residual should be zero, so we minimize its squared magnitude
        loss_pde = torch.mean(residual**2)
        
        # TOTAL LOSS
        total_loss = loss_bc + loss_ic + loss_pde
        
        # BACKWARD PASS 
        total_loss.backward()
        
        # UPDATE WEIGHTS 
        optimizer.step()
        
        # RECORD HISTORY 
        history['total_loss'].append(total_loss.item())
        history['bc_loss'].append(loss_bc.item())
        history['ic_loss'].append(loss_ic.item())
        history['pde_loss'].append(loss_pde.item())
        
        # PRINT PROGRESS 
        if epoch % 500 == 0:
            print(f"Epoch {epoch:5d} | "
                  f"Total: {total_loss.item():.6f} | "
                  f"BC: {loss_bc.item():.6f} | "
                  f"IC: {loss_ic.item():.6f} | "
                  f"PDE: {loss_pde.item():.6f}")
    
    return history


# MAIN TRAINING SCRIPT 
if __name__ == "__main__":
    # Check if GPU is available
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    # Create the PINN model
    model = PINN(layers=[2, 32, 32, 32, 1]).to(device)
    print("Model created successfully!")
    
    # Generate training data
    print("Generating training data...")
    bc, ic, col = generate_training_data(
        n_boundary=50,
        n_initial=50,
        n_collocation=10000,
        device=device
    )
    print(f"Generated {bc['x'].shape[0]} boundary points")
    print(f"Generated {ic['x'].shape[0]} initial points")
    print(f"Generated {col['x'].shape[0]} collocation points")
    
    # Train the model
    print("\\nStarting training...")
    history = train_pinn(
        model, bc, ic, col,
        epochs=5000,
        lr=1e-3,
        alpha=0.01,
        device=device
    )
    print("Training complete!")
    
    # Plot training history
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    
    axes[0, 0].plot(history['total_loss'])
    axes[0, 0].set_title('Total Loss')
    axes[0, 0].set_yscale('log')
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].grid(True, alpha=0.3)
    
    axes[0, 1].plot(history['bc_loss'], color='orange')
    axes[0, 1].set_title('Boundary Condition Loss')
    axes[0, 1].set_yscale('log')
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].grid(True, alpha=0.3)
    
    axes[1, 0].plot(history['ic_loss'], color='green')
    axes[1, 0].set_title('Initial Condition Loss')
    axes[1, 0].set_yscale('log')
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].grid(True, alpha=0.3)
    
    axes[1, 1].plot(history['pde_loss'], color='red')
    axes[1, 1].set_title('PDE Residual Loss')
    axes[1, 1].set_yscale('log')
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('training_history.png', dpi=150)
    print("Training history plot saved!")
    
    # Save the trained model
    torch.save(model.state_dict(), 'pinn_model.pt')
    print("Model saved to pinn_model.pt")