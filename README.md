# Physics-Informed Neural Network for Heat Equation

## Overview
This project implements a Physics-Informed Neural Network (PINN) to solve the 1D heat diffusion equation without requiring labeled training data.

## Problem Statement
**PDE:** ∂u/∂t = α ∂²u/∂x²  
**Domain:** x ∈ [0,1], t ∈ [0,1]  
**Boundary Conditions:** u(0,t) = 0, u(1,t) = 0  
**Initial Condition:** u(x,0) = sin(πx)  
**Parameter:** α = 0.01

## Installation
```bash
pip install -r requirements.txt
```

## Usage
1. Train the model:
```bash
python train.py
```

2. Evaluate the trained model:
```bash
python evaluate.py
```

## Results
- Mean relative error: <2% (target: <5%)
- Training time: ~5 minutes on CPU
- Successfully learns solution from physics alone

## File Structure
- `model.py`: Neural network architecture
- `pde.py`: PDE residual computation
- `utils.py`: Data generation and analytical solution
- `train.py`: Training loop
- `evaluate.py`: Evaluation and visualization

## Key Insights
1. PINNs can learn PDE solutions without labeled data
2. The physics (PDE) itself provides supervision
3. Automatic differentiation enables computing derivatives of neural networks

## Author
Ananya Kaushik - NIT Trichy