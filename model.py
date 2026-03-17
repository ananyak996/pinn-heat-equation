import torch
import torch.nn as nn

class PINN(nn.Module):
    def __init__(self, layers=[2, 32, 32, 32, 1]):
       super(PINN, self).__init__()
        
        # Create list to store layers
       self.layers_list = nn.ModuleList()
       for i in range(len(layers) - 1):
            self.layers_list.append(
                nn.Linear(layers[i], layers[i+1])
            )

       for layer in self.layers_list:
            nn.init.xavier_normal_(layer.weight)
            nn.init.zeros_(layer.bias)
    
    def forward(self, x, t):
        inputs = torch.cat([x, t], dim=1)
        
        # Pass through layers
        out = inputs
        
        for i in range(len(self.layers_list) - 1):
            # Linear transformation
            out = self.layers_list[i](out)
            # Non-linear activation
            out = torch.tanh(out)
        
        # Last layer (no activation on output)
        out = self.layers_list[-1](out)
        
        return out