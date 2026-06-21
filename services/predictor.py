"""
Prediction module for SciML models.
Handles inference, prediction generation, and result visualization.
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple, Union
from pathlib import Path
import json

import sys
sys.path.append(str(Path(__file__).parent.parent))

from utils.logging import SciMLLogger
from services.ml_service import ModelStorage
from services.evaluator import ModelEvaluator


class Predictor:
    """Run predictions with trained SciML models."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize predictor.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("predictor")
        self.model_storage = ModelStorage()
        self.evaluator = ModelEvaluator(logger)
        self.current_model = None
        self.current_model_id = None
        self.current_config = None
    
    def load_model(self, model_id: str, device: str = 'cpu') -> nn.Module:
        """
        Load trained model for prediction.
        
        Args:
            model_id: Model ID to load
            device: Device to run inference on
            
        Returns:
            Loaded model
        """
        model, config, metrics = self.model_storage.load_model(model_id)
        self.current_model = model.to(device)
        self.current_model_id = model_id
        self.current_config = config
        self.device = device
        
        self.logger.info(f"Loaded model {model_id} for prediction")
        return model
    
    def predict(self, input_data: Dict[str, torch.Tensor],
               return_uncertainty: bool = False,
               num_samples: int = 10) -> Dict[str, np.ndarray]:
        """
        Run prediction on input data.
        
        Args:
            input_data: Input data dictionary
            return_uncertainty: Whether to return uncertainty estimates
            num_samples: Number of samples for uncertainty estimation
            
        Returns:
            Dictionary of predictions
        """
        if self.current_model is None:
            raise ValueError("No model loaded. Call load_model() first.")
        
        self.current_model.eval()
        
        predictions = {}
        
        with torch.no_grad():
            # Move data to device
            input_data_device = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v 
                                for k, v in input_data.items()}
            
            if return_uncertainty:
                # Monte Carlo dropout for uncertainty
                self.current_model.train()  # Enable dropout
                predictions_list = []
                
                for _ in range(num_samples):
                    pred = self.current_model(input_data_device)
                    predictions_list.append(pred)
                
                # Calculate mean and uncertainty
                stacked = torch.stack(predictions_list)
                mean_pred = torch.mean(stacked, dim=0)
                std_pred = torch.std(stacked, dim=0)
                
                for key in mean_pred:
                    predictions[key] = mean_pred[key].cpu().numpy()
                    predictions[f'{key}_uncertainty'] = std_pred[key].cpu().numpy()
                
                self.current_model.eval()  # Disable dropout
            else:
                # Single prediction
                pred = self.current_model(input_data_device)
                
                for key in pred:
                    predictions[key] = pred[key].cpu().numpy()
        
        self.logger.info("Prediction completed")
        return predictions
    
    def predict_batch(self, input_data_list: List[Dict[str, torch.Tensor]],
                     batch_size: int = 32) -> List[Dict[str, np.ndarray]]:
        """
        Run predictions on batch of inputs.
        
        Args:
            input_data_list: List of input data dictionaries
            batch_size: Batch size for processing
            
        Returns:
            List of prediction dictionaries
        """
        results = []
        
        for i in range(0, len(input_data_list), batch_size):
            batch = input_data_list[i:i+batch_size]
            
            # Process batch
            for input_data in batch:
                pred = self.predict(input_data)
                results.append(pred)
        
        self.logger.info(f"Completed batch prediction on {len(input_data_list)} samples")
        return results
    
    def predict_from_file(self, file_path: str,
                         data_type: str = 'well_logs') -> Dict[str, np.ndarray]:
        """
        Load data from file and run prediction.
        
        Args:
            file_path: Path to data file
            data_type: Type of data
            
        Returns:
            Dictionary of predictions
        """
        # Load data based on type
        if data_type == 'well_logs':
            from data.ingestion.well_loader import WellLogLoader
            loader = WellLogLoader()
            df = loader.load_las_file(file_path)
            
            # Convert to tensor format (simplified)
            input_data = self._prepare_well_data(df)
        
        elif data_type == 'seismic':
            from data.ingestion.seismic_loader import SeismicLoader
            loader = SeismicLoader()
            data, metadata = loader.load_seismic_file(file_path)
            
            input_data = self._prepare_seismic_data(data, metadata)
        
        else:
            raise ValueError(f"Unsupported data type: {data_type}")
        
        # Run prediction
        predictions = self.predict(input_data)
        
        return predictions
    
    def _prepare_well_data(self, df: pd.DataFrame) -> Dict[str, torch.Tensor]:
        """Prepare well log data for prediction."""
        # Convert DataFrame to tensors (simplified)
        features = []
        
        for col in ['GR', 'RHOB', 'NPHI', 'DT']:
            if col in df.columns:
                features.append(df[col].values)
        
        if features:
            features_array = np.stack(features, axis=1)
            features_tensor = torch.FloatTensor(features_array).unsqueeze(0)  # Add batch dimension
        else:
            raise ValueError("No valid features found in well data")
        
        return {'well_logs': features_tensor}
    
    def _prepare_seismic_data(self, data: np.ndarray, metadata: Dict) -> Dict[str, torch.Tensor]:
        """Prepare seismic data for prediction."""
        # Convert to tensor
        data_tensor = torch.FloatTensor(data).unsqueeze(0).unsqueeze(0)  # Add batch and channel dimensions
        
        return {'seismic': data_tensor}
    
    def export_predictions(self, predictions: Dict[str, np.ndarray],
                          output_path: str,
                          format: str = 'csv') -> None:
        """
        Export predictions to file.
        
        Args:
            predictions: Dictionary of predictions
            output_path: Output file path
            format: Output format ('csv', 'parquet', 'json')
        """
        # Convert to DataFrame
        df = pd.DataFrame(predictions)
        
        if format == 'csv':
            df.to_csv(output_path, index=False)
        elif format == 'parquet':
            df.to_parquet(output_path)
        elif format == 'json':
            df.to_json(output_path)
        else:
            raise ValueError(f"Unsupported format: {format}")
        
        self.logger.info(f"Exported predictions to {output_path}")
    
    def visualize_predictions(self, predictions: Dict[str, np.ndarray],
                            actual: Optional[Dict[str, np.ndarray]] = None) -> Dict[str, object]:
        """
        Create visualizations of predictions.
        
        Args:
            predictions: Dictionary of predictions
            actual: Optional actual values for comparison
            
        Returns:
            Dictionary of Plotly figures
        """
        figures = {}
        
        for property_name, pred in predictions.items():
            if '_uncertainty' in property_name:
                continue  # Skip uncertainty arrays
            
            # Create prediction plot
            if actual and property_name in actual:
                fig = self.evaluator.plot_prediction_vs_actual(
                    pred, actual[property_name], property_name
                )
                figures[f'{property_name}_vs_actual'] = fig
            
            # Create uncertainty plot if available
            uncertainty_key = f'{property_name}_uncertainty'
            if uncertainty_key in predictions:
                fig = self.evaluator.plot_uncertainty(
                    pred, predictions[uncertainty_key],
                    actual[property_name] if actual else pred,
                    property_name
                )
                figures[f'{property_name}_uncertainty'] = fig
        
        return figures


class BatchPredictor:
    """Handle batch prediction for large datasets."""
    
    def __init__(self, model_id: str,
                 device: str = 'cpu',
                 logger: Optional[SciMLLogger] = None):
        """
        Initialize batch predictor.
        
        Args:
            model_id: Model ID to use
            device: Device to run inference on
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("batch_predictor")
        self.predictor = Predictor(logger)
        self.predictor.load_model(model_id, device)
    
    def predict_directory(self, input_dir: str,
                        output_dir: str,
                        pattern: str = "*.csv",
                        data_type: str = 'well_logs') -> Dict[str, List[str]]:
        """
        Run predictions on all files in directory.
        
        Args:
            input_dir: Input directory
            output_dir: Output directory
            pattern: File pattern to match
            data_type: Type of data
            
        Returns:
            Dictionary with prediction results
        """
        input_path = Path(input_dir)
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        results = {'processed': [], 'failed': []}
        
        for file_path in input_path.glob(pattern):
            try:
                predictions = self.predictor.predict_from_file(str(file_path), data_type)
                
                # Export predictions
                output_file = output_path / f"{file_path.stem}_predictions.csv"
                self.predictor.export_predictions(predictions, str(output_file))
                
                results['processed'].append(str(file_path))
                self.logger.info(f"Processed {file_path.name}")
                
            except Exception as e:
                self.logger.error(f"Error processing {file_path}: {str(e)}")
                results['failed'].append(str(file_path))
        
        return results
