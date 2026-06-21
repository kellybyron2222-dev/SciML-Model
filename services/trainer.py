"""
Training module for SciML models.
Handles training loops, validation, and checkpointing.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from typing import Dict, List, Optional, Tuple, Callable
import numpy as np
from pathlib import Path
import json
from datetime import datetime

import sys
sys.path.append(str(Path(__file__).parent.parent))

from utils.logging import SciMLLogger
from services.ml_service import TrainingMonitor
from models.architecture.multimodal_network import MultiModalReservoirNet
from models.architecture.physics_informed import PhysicsInformedLoss, create_default_constraints


class Trainer:
    """Train SciML models with real-time monitoring."""
    
    def __init__(self, model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 learning_rate: float = 0.001,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 logger: Optional[SciMLLogger] = None):
        """
        Initialize trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            learning_rate: Learning rate
            device: Device to train on
            logger: Logger instance
        """
        self.model = model.to(device)
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.device = device
        self.logger = logger or SciMLLogger("trainer")
        
        # Optimizer
        self.optimizer = optim.Adam(self.model.parameters(), lr=learning_rate)
        
        # Learning rate scheduler
        self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            self.optimizer, mode='min', factor=0.5, patience=10, verbose=True
        )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Training state
        self.current_epoch = 0
        self.best_loss = float('inf')
        self.training_history = []
    
    def train_epoch(self) -> Dict[str, float]:
        """
        Train for one epoch.
        
        Returns:
            Dictionary of training metrics
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch in self.train_loader:
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                     for k, v in batch.items()}
            
            # Forward pass
            self.optimizer.zero_grad()
            predictions = self.model(batch)
            
            # Calculate loss
            loss = self._calculate_loss(predictions, batch)
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            # Optimizer step
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        return {
            'train_loss': avg_loss,
            'learning_rate': self.optimizer.param_groups[0]['lr']
        }
    
    def validate_epoch(self) -> Dict[str, float]:
        """
        Validate for one epoch.
        
        Returns:
            Dictionary of validation metrics
        """
        if self.val_loader is None:
            return {}
        
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch in self.val_loader:
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                         for k, v in batch.items()}
                
                # Forward pass
                predictions = self.model(batch)
                
                # Calculate loss
                loss = self._calculate_loss(predictions, batch)
                
                total_loss += loss.item()
                num_batches += 1
        
        avg_loss = total_loss / num_batches if num_batches > 0 else 0.0
        
        return {
            'val_loss': avg_loss
        }
    
    def _calculate_loss(self, predictions: Dict[str, torch.Tensor], 
                        targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Calculate loss for predictions.
        
        Args:
            predictions: Model predictions
            targets: Target values
            
        Returns:
            Loss value
        """
        total_loss = 0.0
        
        for property_name, pred in predictions.items():
            if property_name in targets:
                target = targets[property_name]
                loss = self.criterion(pred, target)
                total_loss += loss
        
        return total_loss / len(predictions)
    
    def train(self, num_epochs: int,
             monitor: Optional[TrainingMonitor] = None,
             save_dir: Optional[str] = None,
             save_frequency: int = 10) -> Dict[str, List]:
        """
        Train model for specified number of epochs.
        
        Args:
            num_epochs: Number of epochs to train
            monitor: Training monitor for real-time updates
            save_dir: Directory to save checkpoints
            save_frequency: Save checkpoint every N epochs
            
        Returns:
            Dictionary of training history
        """
        if monitor:
            monitor.start_training()
        
        self.logger.info(f"Starting training for {num_epochs} epochs on {self.device}")
        
        for epoch in range(num_epochs):
            if monitor and not monitor.is_training:
                self.logger.info("Training stopped by user")
                break
            
            if monitor and monitor.is_paused:
                self.logger.info(f"Epoch {epoch}: Training paused")
                continue
            
            self.current_epoch = epoch
            
            # Train epoch
            train_metrics = self.train_epoch()
            
            # Validate epoch
            val_metrics = self.validate_epoch()
            
            # Update learning rate scheduler
            if val_metrics.get('val_loss'):
                self.scheduler.step(val_metrics['val_loss'])
            
            # Record metrics
            epoch_metrics = {
                'epoch': epoch,
                **train_metrics,
                **val_metrics
            }
            self.training_history.append(epoch_metrics)
            
            # Update monitor
            if monitor:
                monitor.update_metrics(epoch, train_metrics['train_loss'], epoch_metrics)
            
            # Save checkpoint
            if save_dir and (epoch % save_frequency == 0 or epoch == num_epochs - 1):
                self.save_checkpoint(save_dir, epoch)
            
            # Print progress
            self.logger.info(
                f"Epoch {epoch}/{num_epochs} - "
                f"Train Loss: {train_metrics['train_loss']:.4f}, "
                f"Val Loss: {val_metrics.get('val_loss', 'N/A'):.4f}"
            )
        
        if monitor:
            monitor.stop_training()
        
        self.logger.info("Training completed")
        
        return {
            'train_loss': [m['train_loss'] for m in self.training_history],
            'val_loss': [m.get('val_loss') for m in self.training_history],
            'learning_rate': [m.get('learning_rate') for m in self.training_history]
        }
    
    def save_checkpoint(self, save_dir: str, epoch: int):
        """
        Save model checkpoint.
        
        Args:
            save_dir: Directory to save checkpoint
            epoch: Current epoch number
        """
        save_path = Path(save_dir)
        save_path.mkdir(parents=True, exist_ok=True)
        
        checkpoint = {
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'scheduler_state_dict': self.scheduler.state_dict(),
            'training_history': self.training_history,
            'best_loss': self.best_loss
        }
        
        torch.save(checkpoint, save_path / f'checkpoint_epoch_{epoch}.pt')
        
        # Save best model
        if self.training_history[-1]['train_loss'] < self.best_loss:
            self.best_loss = self.training_history[-1]['train_loss']
            torch.save(self.model.state_dict(), save_path / 'best_model.pt')
        
        self.logger.info(f"Saved checkpoint at epoch {epoch}")
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load model checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        self.training_history = checkpoint['training_history']
        self.current_epoch = checkpoint['epoch']
        self.best_loss = checkpoint['best_loss']
        
        self.logger.info(f"Loaded checkpoint from epoch {self.current_epoch}")


class PhysicsInformedTrainer(Trainer):
    """Trainer with physics-informed loss."""
    
    def __init__(self, model: nn.Module,
                 train_loader: DataLoader,
                 val_loader: Optional[DataLoader] = None,
                 learning_rate: float = 0.001,
                 device: str = 'cuda' if torch.cuda.is_available() else 'cpu',
                 physics_constraints: Optional[List] = None,
                 constraint_weight: float = 0.1,
                 logger: Optional[SciMLLogger] = None):
        """
        Initialize physics-informed trainer.
        
        Args:
            model: Model to train
            train_loader: Training data loader
            val_loader: Validation data loader
            learning_rate: Learning rate
            device: Device to train on
            physics_constraints: List of physics constraints
            constraint_weight: Weight for physics loss
            logger: Logger instance
        """
        super().__init__(model, train_loader, val_loader, learning_rate, device, logger)
        
        if physics_constraints is None:
            physics_constraints = create_default_constraints()
        
        self.physics_loss = PhysicsInformedLoss(
            constraints=physics_constraints,
            primary_loss_weight=1.0
        )
    
    def _calculate_loss(self, predictions: Dict[str, torch.Tensor], 
                        targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Calculate loss with physics constraints.
        
        Args:
            predictions: Model predictions
            targets: Target values
            
        Returns:
            Total loss (data loss + physics loss)
        """
        # Data loss
        total_loss = 0.0
        for property_name, pred in predictions.items():
            if property_name in targets:
                target = targets[property_name]
                loss = self.criterion(pred, target)
                total_loss += loss
        
        data_loss = total_loss / len(predictions)
        
        # Physics constraint loss
        physics_loss = self.physics_loss.compute_loss(predictions, targets)
        
        return data_loss + physics_loss
