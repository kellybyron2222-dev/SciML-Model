"""
Evaluation module for SciML models.
Handles model evaluation, comparison, and uncertainty analysis.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy import stats
import plotly.graph_objects as go
import plotly.express as px

import sys
sys.path.append(str(Path(__file__).parent.parent))

from utils.logging import SciMLLogger
from services.ml_service import ModelStorage


class ModelEvaluator:
    """Evaluate trained SciML models."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize model evaluator.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("model_evaluator")
        self.model_storage = ModelStorage()
    
    def evaluate_model(self, model: nn.Module,
                     test_data: Dict[str, torch.Tensor],
                     device: str = 'cpu') -> Dict[str, float]:
        """
        Evaluate model on test data.
        
        Args:
            model: Trained model
            test_data: Test data dictionary
            device: Device to run evaluation on
            
        Returns:
            Dictionary of evaluation metrics
        """
        model.eval()
        model = model.to(device)
        
        predictions = {}
        targets = {}
        
        with torch.no_grad():
            # Move data to device
            test_data_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                              for k, v in test_data.items()}
            
            # Get predictions
            pred = model(test_data_device)
            
            # Separate predictions and targets
            for key in pred:
                if key in test_data_device:
                    predictions[key] = pred[key].cpu().numpy()
                    targets[key] = test_data_device[key].cpu().numpy()
        
        # Calculate metrics for each property
        metrics = {}
        for property_name in predictions:
            pred = predictions[property_name]
            target = targets[property_name]
            
            # Flatten arrays
            pred_flat = pred.flatten()
            target_flat = target.flatten()
            
            # Remove NaN values
            mask = ~np.isnan(pred_flat) & ~np.isnan(target_flat)
            pred_valid = pred_flat[mask]
            target_valid = target_flat[mask]
            
            if len(pred_valid) > 0:
                metrics[f'{property_name}_mse'] = mean_squared_error(target_valid, pred_valid)
                metrics[f'{property_name}_mae'] = mean_absolute_error(target_valid, pred_valid)
                metrics[f'{property_name}_r2'] = r2_score(target_valid, pred_valid)
                metrics[f'{property_name}_rmse'] = np.sqrt(metrics[f'{property_name}_mse'])
        
        return metrics
    
    def compare_models(self, model_ids: List[str],
                      test_data: Dict[str, torch.Tensor],
                      device: str = 'cpu') -> Dict[str, Dict]:
        """
        Compare multiple models on test data.
        
        Args:
            model_ids: List of model IDs to compare
            test_data: Test data dictionary
            device: Device to run evaluation on
            
        Returns:
            Dictionary mapping model IDs to their metrics
        """
        comparison_results = {}
        
        for model_id in model_ids:
            try:
                model, config, saved_metrics = self.model_storage.load_model(model_id)
                metrics = self.evaluate_model(model, test_data, device)
                comparison_results[model_id] = {
                    'metrics': metrics,
                    'config': config,
                    'saved_metrics': saved_metrics
                }
            except Exception as e:
                self.logger.error(f"Error evaluating model {model_id}: {str(e)}")
                continue
        
        return comparison_results
    
    def calculate_uncertainty(self, predictions: np.ndarray,
                            method: str = 'std') -> np.ndarray:
        """
        Calculate uncertainty for predictions.
        
        Args:
            predictions: Prediction array (could be ensemble predictions)
            method: Uncertainty calculation method ('std', 'percentile', 'variance')
            
        Returns:
            Uncertainty array
        """
        if method == 'std':
            # Standard deviation across ensemble
            if predictions.ndim > 1:
                return np.std(predictions, axis=0)
            else:
                return np.ones_like(predictions) * 0.1  # Default uncertainty
        
        elif method == 'percentile':
            # 95% confidence interval
            if predictions.ndim > 1:
                lower = np.percentile(predictions, 2.5, axis=0)
                upper = np.percentile(predictions, 97.5, axis=0)
                return (upper - lower) / 2
            else:
                return np.ones_like(predictions) * 0.1
        
        elif method == 'variance':
            # Variance across ensemble
            if predictions.ndim > 1:
                return np.var(predictions, axis=0)
            else:
                return np.ones_like(predictions) * 0.01
        
        else:
            raise ValueError(f"Unknown uncertainty method: {method}")
    
    def plot_prediction_vs_actual(self, predictions: np.ndarray,
                                actual: np.ndarray,
                                property_name: str = 'Porosity') -> go.Figure:
        """
        Plot predictions vs actual values.
        
        Args:
            predictions: Predicted values
            actual: Actual values
            property_name: Name of property
            
        Returns:
            Plotly Figure
        """
        fig = go.Figure()
        
        # Scatter plot
        fig.add_trace(go.Scatter(
            x=actual.flatten(),
            y=predictions.flatten(),
            mode='markers',
            marker=dict(size=5, opacity=0.6),
            name='Predictions'
        ))
        
        # Perfect prediction line
        min_val = min(actual.min(), predictions.min())
        max_val = max(actual.max(), predictions.max())
        fig.add_trace(go.Scatter(
            x=[min_val, max_val],
            y=[min_val, max_val],
            mode='lines',
            line=dict(color='red', dash='dash'),
            name='Perfect Prediction'
        ))
        
        # Calculate R²
        r2 = r2_score(actual.flatten(), predictions.flatten())
        
        fig.update_layout(
            title=f'Prediction vs Actual - {property_name} (R² = {r2:.3f})',
            xaxis_title='Actual',
            yaxis_title='Predicted',
            height=500
        )
        
        return fig
    
    def plot_residuals(self, predictions: np.ndarray,
                       actual: np.ndarray,
                       property_name: str = 'Porosity') -> go.Figure:
        """
        Plot residuals.
        
        Args:
            predictions: Predicted values
            actual: Actual values
            property_name: Name of property
            
        Returns:
            Plotly Figure
        """
        residuals = predictions.flatten() - actual.flatten()
        
        fig = go.Figure()
        
        fig.add_trace(go.Histogram(
            x=residuals,
            nbinsx=30,
            name='Residuals'
        ))
        
        fig.update_layout(
            title=f'Residual Distribution - {property_name}',
            xaxis_title='Residual',
            yaxis_title='Count',
            height=400
        )
        
        return fig
    
    def plot_uncertainty(self, predictions: np.ndarray,
                        uncertainty: np.ndarray,
                        actual: np.ndarray,
                        property_name: str = 'Porosity') -> go.Figure:
        """
        Plot predictions with uncertainty bounds.
        
        Args:
            predictions: Predicted values
            uncertainty: Uncertainty values
            actual: Actual values
            property_name: Name of property
            
        Returns:
            Plotly Figure
        """
        x = np.arange(len(predictions))
        
        fig = go.Figure()
        
        # Actual values
        fig.add_trace(go.Scatter(
            x=x,
            y=actual.flatten(),
            mode='markers',
            name='Actual',
            marker=dict(size=6, color='blue')
        ))
        
        # Predictions with error bars
        fig.add_trace(go.Scatter(
            x=x,
            y=predictions.flatten(),
            error_y=dict(
                type='data',
                symmetric=True,
                array=uncertainty.flatten()
            ),
            mode='markers',
            name='Predictions ± Uncertainty',
            marker=dict(size=6, color='red')
        ))
        
        fig.update_layout(
            title=f'Predictions with Uncertainty - {property_name}',
            xaxis_title='Sample Index',
            yaxis_title='Value',
            height=500
        )
        
        return fig
    
    def generate_evaluation_report(self, metrics: Dict[str, float],
                                 property_name: str) -> str:
        """
        Generate text evaluation report.
        
        Args:
            metrics: Dictionary of metrics
            property_name: Name of property
            
        Returns:
            Formatted report string
        """
        report = f"""
Evaluation Report: {property_name}
{'=' * 50}

Performance Metrics:
- MSE:  {metrics.get(f'{property_name}_mse', 'N/A'):.4f}
- MAE:  {metrics.get(f'{property_name}_mae', 'N/A'):.4f}
- RMSE: {metrics.get(f'{property_name}_rmse', 'N/A'):.4f}
- R²:   {metrics.get(f'{property_name}_r2', 'N/A'):.4f}

{'=' * 50}
"""
        return report


class EnsembleEvaluator:
    """Evaluate ensemble of models."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize ensemble evaluator.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("ensemble_evaluator")
    
    def ensemble_predict(self, models: List[nn.Module],
                        input_data: Dict[str, torch.Tensor],
                        device: str = 'cpu') -> np.ndarray:
        """
        Get ensemble predictions from multiple models.
        
        Args:
            models: List of models
            input_data: Input data dictionary
            device: Device to run inference on
            
        Returns:
            Ensemble predictions (mean across models)
        """
        predictions_list = []
        
        for model in models:
            model.eval()
            model = model.to(device)
            
            with torch.no_grad():
                input_data_device = {k: v.to(device) if isinstance(v, torch.Tensor) else v 
                                    for k, v in input_data.items()}
                pred = model(input_data_device)
                predictions_list.append(pred)
        
        # Average predictions
        ensemble_pred = torch.mean(torch.stack(predictions_list), dim=0)
        
        return ensemble_pred.cpu().numpy()
    
    def calculate_ensemble_uncertainty(self, predictions_list: List[np.ndarray],
                                      method: str = 'std') -> np.ndarray:
        """
        Calculate ensemble uncertainty.
        
        Args:
            predictions_list: List of predictions from ensemble members
            method: Uncertainty calculation method
            
        Returns:
            Uncertainty array
        """
        stacked = np.stack(predictions_list)
        
        if method == 'std':
            return np.std(stacked, axis=0)
        elif method == 'variance':
            return np.var(stacked, axis=0)
        else:
            raise ValueError(f"Unknown method: {method}")
