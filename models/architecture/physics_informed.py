"""
Physics-informed neural network components for subsurface reservoir characterization.
Incorporates physical constraints and domain knowledge into the model architecture.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Union, Callable
import numpy as np

import sys
sys.path.append(str(Path(__file__).parent.parent.parent))
from utils.logging import SciMLLogger


class PhysicsConstraint(nn.Module):
    """Base class for physics constraints."""
    
    def __init__(self, constraint_weight: float = 0.1):
        """
        Initialize physics constraint.
        
        Args:
            constraint_weight: Weight for the constraint loss
        """
        super(PhysicsConstraint, self).__init__()
        self.constraint_weight = constraint_weight
    
    def compute_loss(self, predictions: torch.Tensor, 
                    inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute physics constraint loss.
        
        Args:
            predictions: Model predictions
            inputs: Input data
            
        Returns:
            Constraint loss
        """
        raise NotImplementedError("Subclasses must implement compute_loss")


class MassConservationConstraint(PhysicsConstraint):
    """Mass conservation constraint for fluid flow."""
    
    def __init__(self, constraint_weight: float = 0.1):
        """
        Initialize mass conservation constraint.
        
        Args:
            constraint_weight: Weight for the constraint loss
        """
        super(MassConservationConstraint, self).__init__(constraint_weight)
    
    def compute_loss(self, predictions: torch.Tensor,
                    inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute mass conservation loss.
        
        Args:
            predictions: Model predictions (porosity, saturation)
            inputs: Input data
            
        Returns:
            Mass conservation loss
        """
        # Simplified mass conservation: porosity * saturation should be consistent
        if 'porosity' in predictions and 'saturation' in predictions:
            porosity = predictions['porosity']
            saturation = predictions['saturation']
            
            # Conservation constraint: fluid volume should be bounded
            fluid_volume = porosity * saturation
            
            # Penalize values outside physical bounds
            loss = F.relu(fluid_volume - 1.0).mean() + F.relu(-fluid_volume).mean()
            
            return self.constraint_weight * loss
        
        return torch.tensor(0.0, device=predictions[list(predictions.keys())[0]].device)


class DarcyFlowConstraint(PhysicsConstraint):
    """Darcy's law constraint for fluid flow in porous media."""
    
    def __init__(self, constraint_weight: float = 0.1):
        """
        Initialize Darcy flow constraint.
        
        Args:
            constraint_weight: Weight for the constraint loss
        """
        super(DarcyFlowConstraint, self).__init__(constraint_weight)
    
    def compute_loss(self, predictions: torch.Tensor,
                    inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute Darcy flow constraint loss.
        
        Args:
            predictions: Model predictions (permeability, porosity)
            inputs: Input data
            
        Returns:
            Darcy flow loss
        """
        # Darcy's law: q = -k/μ * ∇P
        # Simplified: permeability should correlate with porosity
        if 'permeability' in predictions and 'porosity' in predictions:
            permeability = predictions['permeability']
            porosity = predictions['porosity']
            
            # Kozeny-Carman relationship: k ~ φ^3 / (1-φ)^2
            # Simplified constraint: log(k) should correlate with φ
            log_perm = torch.log(permeability + 1e-10)
            
            # Expected relationship (simplified)
            expected_log_perm = 3 * torch.log(porosity + 1e-10)
            
            loss = F.mse_loss(log_perm, expected_log_perm)
            
            return self.constraint_weight * loss
        
        return torch.tensor(0.0, device=predictions[list(predictions.keys())[0]].device)


class ElasticWaveConstraint(PhysicsConstraint):
    """Elastic wave equation constraint for seismic data."""
    
    def __init__(self, constraint_weight: float = 0.1):
        """
        Initialize elastic wave constraint.
        
        Args:
            constraint_weight: Weight for the constraint loss
        """
        super(ElasticWaveConstraint, self).__init__(constraint_weight)
    
    def compute_loss(self, predictions: torch.Tensor,
                    inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute elastic wave constraint loss.
        
        Args:
            predictions: Model predictions (velocity, density)
            inputs: Input data (seismic)
            
        Returns:
            Elastic wave loss
        """
        # Wave equation: ∂²u/∂t² = v² ∇²u
        # Simplified: acoustic impedance = velocity * density
        if 'velocity' in predictions and 'density' in predictions:
            velocity = predictions['velocity']
            density = predictions['density']
            
            # Acoustic impedance
            ai = velocity * density
            
            # Constraint: AI should be positive and within reasonable bounds
            loss = F.relu(-ai).mean()  # Penalize negative values
            
            return self.constraint_weight * loss
        
        return torch.tensor(0.0, device=predictions[list(predictions.keys())[0]].device)


class BoundsConstraint(PhysicsConstraint):
    """Physical bounds constraint for reservoir properties."""
    
    def __init__(self, property_bounds: Dict[str, Tuple[float, float]],
                 constraint_weight: float = 0.1):
        """
        Initialize bounds constraint.
        
        Args:
            property_bounds: Dictionary mapping property names to (min, max) bounds
            constraint_weight: Weight for the constraint loss
        """
        super(BoundsConstraint, self).__init__(constraint_weight)
        self.property_bounds = property_bounds
    
    def compute_loss(self, predictions: torch.Tensor,
                    inputs: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute bounds constraint loss.
        
        Args:
            predictions: Model predictions
            inputs: Input data
            
        Returns:
            Bounds loss
        """
        total_loss = torch.tensor(0.0, device=predictions[list(predictions.keys())[0]].device)
        
        for property_name, prediction in predictions.items():
            if property_name in self.property_bounds:
                min_bound, max_bound = self.property_bounds[property_name]
                
                # Penalize values outside bounds
                below_min = F.relu(min_bound - prediction).mean()
                above_max = F.relu(prediction - max_bound).mean()
                
                total_loss += below_min + above_max
        
        return self.constraint_weight * total_loss


class PhysicsInformedLoss(nn.Module):
    """Combined loss function with physics constraints."""
    
    def __init__(self, constraints: List[PhysicsConstraint],
                 primary_loss_weight: float = 1.0):
        """
        Initialize physics-informed loss.
        
        Args:
            constraints: List of physics constraints
            primary_loss_weight: Weight for primary prediction loss
        """
        super(PhysicsInformedLoss, self).__init__()
        self.constraints = nn.ModuleList(constraints)
        self.primary_loss_weight = primary_loss_weight
    
    def forward(self, predictions: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor],
                inputs: Dict[str, torch.Tensor]) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Compute total loss with physics constraints.
        
        Args:
            predictions: Model predictions
            targets: Target values
            inputs: Input data
            
        Returns:
            Tuple of (total_loss, loss_components)
        """
        # Primary prediction loss
        primary_loss = torch.tensor(0.0, device=predictions[list(predictions.keys())[0]].device)
        
        for property_name, prediction in predictions.items():
            if property_name in targets:
                target = targets[property_name]
                primary_loss += F.mse_loss(prediction, target)
        
        primary_loss = primary_loss / len(predictions)
        
        # Physics constraint losses
        constraint_losses = {}
        total_constraint_loss = torch.tensor(0.0, device=predictions[list(predictions.keys())[0]].device)
        
        for i, constraint in enumerate(self.constraints):
            constraint_loss = constraint.compute_loss(predictions, inputs)
            constraint_losses[f'constraint_{i}'] = constraint_loss
            total_constraint_loss += constraint_loss
        
        # Total loss
        total_loss = self.primary_loss_weight * primary_loss + total_constraint_loss
        
        loss_components = {
            'primary_loss': primary_loss,
            'total_constraint_loss': total_constraint_loss,
            **constraint_losses
        }
        
        return total_loss, loss_components


class PhysicsInformedLayer(nn.Module):
    """Neural network layer that incorporates physical constraints."""
    
    def __init__(self, input_dim: int,
                 output_dim: int,
                 physics_constraint: Optional[PhysicsConstraint] = None):
        """
        Initialize physics-informed layer.
        
        Args:
            input_dim: Input dimension
            output_dim: Output dimension
            physics_constraint: Optional physics constraint
        """
        super(PhysicsInformedLayer, self).__init__()
        
        self.linear = nn.Linear(input_dim, output_dim)
        self.layer_norm = nn.LayerNorm(output_dim)
        self.physics_constraint = physics_constraint
    
    def forward(self, x: torch.Tensor,
                apply_physics: bool = True) -> torch.Tensor:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            apply_physics: Whether to apply physics constraint
            
        Returns:
            Output tensor
        """
        x = self.linear(x)
        x = self.layer_norm(x)
        x = F.relu(x)
        
        if apply_physics and self.physics_constraint is not None:
            # Apply physics constraint (simplified)
            # In practice, this would be more sophisticated
            pass
        
        return x


class PhysicsInformedNetwork(nn.Module):
    """Neural network with physics-informed components."""
    
    def __init__(self, input_dim: int,
                 output_dims: Dict[str, int],
                 hidden_dim: int = 256,
                 num_layers: int = 4,
                 physics_constraints: Optional[List[PhysicsConstraint]] = None):
        """
        Initialize physics-informed network.
        
        Args:
            input_dim: Input dimension
            output_dims: Dictionary mapping property names to output dimensions
            hidden_dim: Hidden dimension
            num_layers: Number of hidden layers
            physics_constraints: List of physics constraints
        """
        super(PhysicsInformedNetwork, self).__init__()
        
        self.output_dims = output_dims
        
        # Hidden layers
        layers = []
        current_dim = input_dim
        
        for i in range(num_layers):
            # Add physics-informed layer if constraint available
            constraint = physics_constraints[i] if physics_constraints and i < len(physics_constraints) else None
            layers.append(PhysicsInformedLayer(current_dim, hidden_dim, constraint))
            current_dim = hidden_dim
        
        self.hidden_layers = nn.Sequential(*layers)
        
        # Output heads
        self.output_heads = nn.ModuleDict()
        for property_name, output_dim in output_dims.items():
            self.output_heads[property_name] = nn.Linear(hidden_dim, output_dim)
    
    def forward(self, x: torch.Tensor,
                apply_physics: bool = True) -> Dict[str, torch.Tensor]:
        """
        Forward pass.
        
        Args:
            x: Input tensor
            apply_physics: Whether to apply physics constraints
            
        Returns:
            Dictionary of property predictions
        """
        # Apply hidden layers
        features = x
        for layer in self.hidden_layers:
            features = layer(features, apply_physics)
        
        # Generate predictions
        predictions = {}
        for property_name, head in self.output_heads.items():
            predictions[property_name] = head(features)
        
        return predictions


def create_default_constraints(constraint_weights: Optional[Dict[str, float]] = None) -> List[PhysicsConstraint]:
    """
    Create default physics constraints for reservoir characterization.
    
    Args:
        constraint_weights: Dictionary mapping constraint names to weights
        
    Returns:
        List of physics constraints
    """
    if constraint_weights is None:
        constraint_weights = {
            'mass_conservation': 0.1,
            'darcy_flow': 0.1,
            'elastic_wave': 0.1,
            'bounds': 0.1
        }
    
    constraints = []
    
    # Mass conservation
    constraints.append(MassConservationConstraint(
        constraint_weight=constraint_weights.get('mass_conservation', 0.1)
    ))
    
    # Darcy flow
    constraints.append(DarcyFlowConstraint(
        constraint_weight=constraint_weights.get('darcy_flow', 0.1)
    ))
    
    # Elastic wave
    constraints.append(ElasticWaveConstraint(
        constraint_weight=constraint_weights.get('elastic_wave', 0.1)
    ))
    
    # Physical bounds
    property_bounds = {
        'porosity': (0.0, 0.5),
        'permeability': (0.01, 10000.0),
        'saturation': (0.0, 1.0)
    }
    constraints.append(BoundsConstraint(
        property_bounds=property_bounds,
        constraint_weight=constraint_weights.get('bounds', 0.1)
    ))
    
    return constraints
