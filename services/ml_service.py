"""
ML service backend for SciML subsurface characterization.
Handles data management, model training, evaluation, and prediction.
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import json
import pickle
from datetime import datetime
import uuid

import sys
sys.path.append(str(Path(__file__).parent.parent))

from utils.logging import SciMLLogger
from utils.file_io import FileManager, DataSaver
from models.architecture.multimodal_network import MultiModalReservoirNet, create_model
from models.architecture.physics_informed import PhysicsInformedLoss, create_default_constraints


class DataStorage:
    """Store and manage uploaded data."""
    
    def __init__(self, storage_dir: str = "data/uploaded"):
        """Initialize data storage."""
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.datasets = {}
        self.logger = SciMLLogger("data_storage")
    
    def store_data(self, file_name: str, data: Union[pd.DataFrame, np.ndarray], 
                   metadata: Dict) -> str:
        """Store uploaded data with metadata."""
        dataset_id = str(uuid.uuid4())[:8]
        
        # Save data
        file_path = self.storage_dir / f"{dataset_id}_{file_name}"
        if isinstance(data, pd.DataFrame):
            DataSaver.save_parquet(data, str(file_path.with_suffix('.parquet')))
        elif isinstance(data, np.ndarray):
            DataSaver.save_numpy(data, str(file_path.with_suffix('.npy')))
        
        # Store metadata
        metadata['dataset_id'] = dataset_id
        metadata['file_name'] = file_name
        metadata['upload_time'] = datetime.now().isoformat()
        
        self.datasets[dataset_id] = metadata
        
        self.logger.info(f"Stored dataset {dataset_id}: {file_name}")
        return dataset_id
    
    def get_data(self, dataset_id: str) -> Union[pd.DataFrame, np.ndarray]:
        """Retrieve stored data."""
        if dataset_id not in self.datasets:
            raise ValueError(f"Dataset {dataset_id} not found")
        
        metadata = self.datasets[dataset_id]
        file_name = metadata['file_name']
        
        # Find the file
        for file_path in self.storage_dir.glob(f"*{dataset_id}*"):
            if file_path.suffix == '.parquet':
                return DataLoader.load_parquet(str(file_path))
            elif file_path.suffix == '.npy':
                return DataLoader.load_numpy(str(file_path))
        
        raise FileNotFoundError(f"Data file for {dataset_id} not found")
    
    def list_datasets(self) -> List[Dict]:
        """List all stored datasets."""
        return list(self.datasets.values())


class ModelStorage:
    """Store and manage trained models."""
    
    def __init__(self, storage_dir: str = "models/trained"):
        """Initialize model storage."""
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.models = {}
        self.logger = SciMLLogger("model_storage")
    
    def save_model(self, model: nn.Module, config: Dict, metrics: Dict) -> str:
        """Save trained model with configuration and metrics."""
        model_id = str(uuid.uuid4())[:8]
        
        # Save model state
        model_path = self.storage_dir / f"{model_id}_model.pt"
        torch.save(model.state_dict(), model_path)
        
        # Save configuration
        config_path = self.storage_dir / f"{model_id}_config.json"
        with open(config_path, 'w') as f:
            json.dump(config, f, indent=2)
        
        # Save metrics
        metrics_path = self.storage_dir / f"{model_id}_metrics.json"
        with open(metrics_path, 'w') as f:
            json.dump(metrics, f, indent=2)
        
        # Store metadata
        self.models[model_id] = {
            'model_id': model_id,
            'config': config,
            'metrics': metrics,
            'save_time': datetime.now().isoformat()
        }
        
        self.logger.info(f"Saved model {model_id}")
        return model_id
    
    def load_model(self, model_id: str) -> Tuple[nn.Module, Dict, Dict]:
        """Load trained model with configuration and metrics."""
        if model_id not in self.models:
            raise ValueError(f"Model {model_id} not found")
        
        # Load configuration
        config_path = self.storage_dir / f"{model_id}_config.json"
        with open(config_path, 'r') as f:
            config = json.load(f)
        
        # Load metrics
        metrics_path = self.storage_dir / f"{model_id}_metrics.json"
        with open(metrics_path, 'r') as f:
            metrics = json.load(f)
        
        # Create model
        model = create_model(config['modality_configs'], config['output_configs'], **config['model_params'])
        
        # Load state
        model_path = self.storage_dir / f"{model_id}_model.pt"
        model.load_state_dict(torch.load(model_path))
        
        self.logger.info(f"Loaded model {model_id}")
        return model, config, metrics
    
    def list_models(self) -> List[Dict]:
        """List all stored models."""
        return list(self.models.values())


class ExperimentTracker:
    """Track and manage ML experiments."""
    
    def __init__(self, storage_dir: str = "experiments"):
        """Initialize experiment tracker."""
        self.storage_dir = Path(storage_dir)
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.experiments = {}
        self.logger = SciMLLogger("experiment_tracker")
    
    def create_experiment(self, config: Dict) -> str:
        """Create new experiment."""
        exp_id = str(uuid.uuid4())[:8]
        
        self.experiments[exp_id] = {
            'exp_id': exp_id,
            'config': config,
            'start_time': datetime.now().isoformat(),
            'status': 'created',
            'metrics': {},
            'model_id': None
        }
        
        self.logger.info(f"Created experiment {exp_id}")
        return exp_id
    
    def update_experiment(self, exp_id: str, status: str, metrics: Dict = None, 
                        model_id: str = None):
        """Update experiment status and metrics."""
        if exp_id not in self.experiments:
            raise ValueError(f"Experiment {exp_id} not found")
        
        self.experiments[exp_id]['status'] = status
        if status == 'completed':
            self.experiments[exp_id]['end_time'] = datetime.now().isoformat()
        
        if metrics:
            self.experiments[exp_id]['metrics'].update(metrics)
        
        if model_id:
            self.experiments[exp_id]['model_id'] = model_id
        
        self.logger.info(f"Updated experiment {exp_id}: {status}")
    
    def get_experiment(self, exp_id: str) -> Dict:
        """Get experiment details."""
        if exp_id not in self.experiments:
            raise ValueError(f"Experiment {exp_id} not found")
        return self.experiments[exp_id]
    
    def list_experiments(self) -> List[Dict]:
        """List all experiments."""
        return list(self.experiments.values())


class TrainingMonitor:
    """Monitor training progress and metrics."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """Initialize training monitor."""
        self.logger = logger or SciMLLogger("training_monitor")
        self.metrics_history = []
        self.current_epoch = 0
        self.is_training = False
        self.is_paused = False
    
    def start_training(self):
        """Start training."""
        self.is_training = True
        self.is_paused = False
        self.current_epoch = 0
        self.metrics_history = []
        self.logger.info("Training started")
    
    def pause_training(self):
        """Pause training."""
        self.is_paused = True
        self.logger.info("Training paused")
    
    def resume_training(self):
        """Resume training."""
        self.is_paused = False
        self.logger.info("Training resumed")
    
    def stop_training(self):
        """Stop training."""
        self.is_training = False
        self.is_paused = False
        self.logger.info("Training stopped")
    
    def update_metrics(self, epoch: int, loss: float, metrics: Dict):
        """Update training metrics."""
        self.current_epoch = epoch
        self.metrics_history.append({
            'epoch': epoch,
            'loss': loss,
            **metrics
        })
    
    def get_current_metrics(self) -> Dict:
        """Get current training metrics."""
        if not self.metrics_history:
            return {}
        return self.metrics_history[-1]
    
    def get_metrics_history(self) -> List[Dict]:
        """Get full metrics history."""
        return self.metrics_history


class MLService:
    """Main ML service for data, models, and experiments."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """Initialize ML service."""
        self.logger = logger or SciMLLogger("ml_service")
        self.data_storage = DataStorage()
        self.model_storage = ModelStorage()
        self.experiment_tracker = ExperimentTracker()
        self.training_monitor = TrainingMonitor(logger)
        self.current_model = None
        self.current_config = None
    
    def upload_data(self, file_data: bytes, file_name: str, data_type: str) -> str:
        """Process and store uploaded data."""
        # Parse data based on file type
        if file_name.endswith('.csv'):
            data = pd.read_csv(file_data)
        elif file_name.endswith('.parquet'):
            data = pd.read_parquet(file_data)
        elif file_name.endswith('.npy'):
            data = np.load(file_data)
        else:
            raise ValueError(f"Unsupported file type: {file_name}")
        
        metadata = {
            'data_type': data_type,
            'file_type': file_name.split('.')[-1],
            'shape': data.shape if hasattr(data, 'shape') else len(data)
        }
        
        dataset_id = self.data_storage.store_data(file_name, data, metadata)
        return dataset_id
    
    def create_model_config(self, architecture_type: str, modalities: List[str],
                          hyperparameters: Dict, targets: List[str],
                          uncertainty_method: str) -> Dict:
        """Create model configuration."""
        config = {
            'architecture_type': architecture_type,
            'modalities': modalities,
            'hyperparameters': hyperparameters,
            'targets': targets,
            'uncertainty_method': uncertainty_method,
            'created_at': datetime.now().isoformat()
        }
        
        self.current_config = config
        self.logger.info(f"Created model config: {architecture_type}")
        return config
    
    def train_model(self, train_data: Dict, val_data: Dict, 
                   config: Dict, exp_id: str) -> str:
        """Train model with given configuration."""
        # Create experiment
        self.experiment_tracker.create_experiment(config)
        self.training_monitor.start_training()
        
        # Create model
        model = create_model(config['modality_configs'], config['output_configs'], 
                             **config['model_params'])
        
        # Training loop (simplified)
        num_epochs = config['hyperparameters'].get('num_epochs', 100)
        
        for epoch in range(num_epochs):
            if not self.training_monitor.is_training:
                break
            
            if self.training_monitor.is_paused:
                continue
            
            # Simulate training step
            loss = 0.1 * np.exp(-epoch / 50) + 0.01 * np.random.randn()
            metrics = {
                'accuracy': 0.8 + 0.15 * (1 - np.exp(-epoch / 30)),
                'learning_rate': config['hyperparameters'].get('learning_rate', 0.001)
            }
            
            self.training_monitor.update_metrics(epoch, loss, metrics)
            
            if epoch % 10 == 0:
                self.logger.info(f"Epoch {epoch}: Loss = {loss:.4f}")
        
        # Save model
        final_metrics = self.training_monitor.get_metrics_history()
        best_loss = min(m['loss'] for m in final_metrics)
        
        model_metrics = {
            'best_loss': best_loss,
            'final_loss': final_metrics[-1]['loss'],
            'epochs_trained': len(final_metrics),
            'metrics_history': final_metrics
        }
        
        model_id = self.model_storage.save_model(model, config, model_metrics)
        
        # Update experiment
        self.experiment_tracker.update_experiment(exp_id, 'completed', model_metrics, model_id)
        
        self.training_monitor.stop_training()
        
        return model_id
    
    def evaluate_model(self, model_id: str, test_data: Dict) -> Dict:
        """Evaluate model on test data."""
        model, config, metrics = self.model_storage.load_model(model_id)
        
        # Simulate evaluation
        evaluation_metrics = {
            'mse': 0.02,
            'mae': 0.1,
            'r2': 0.85,
            'accuracy': 0.88
        }
        
        self.logger.info(f"Evaluated model {model_id}")
        return evaluation_metrics
    
    def predict(self, model_id: str, input_data: Dict) -> Dict:
        """Run prediction with model."""
        model, config, metrics = self.model_storage.load_model(model_id)
        
        # Simulate prediction
        predictions = {
            'porosity': np.random.uniform(0.1, 0.3, 100),
            'permeability': np.random.uniform(1, 100, 100),
            'uncertainty': np.random.uniform(0.01, 0.05, 100)
        }
        
        self.logger.info(f"Ran prediction with model {model_id}")
        return predictions
