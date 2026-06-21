"""
Logging utilities for the SciML subsurface characterization project.
Provides structured logging with different levels and output destinations.
"""

import logging
import sys
from pathlib import Path
from typing import Optional
from datetime import datetime
import json


class SciMLLogger:
    """Custom logger for SciML subsurface project."""
    
    def __init__(self, name: str = "sciml_subsurface", 
                 log_dir: Optional[str] = None,
                 level: int = logging.INFO):
        """
        Initialize logger.
        
        Args:
            name: Logger name
            log_dir: Directory for log files (None for no file logging)
            level: Logging level
        """
        self.logger = logging.getLogger(name)
        self.logger.setLevel(level)
        self.logger.handlers.clear()
        
        # Console handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setLevel(level)
        console_formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            datefmt='%Y-%m-%d %H:%M:%S'
        )
        console_handler.setFormatter(console_formatter)
        self.logger.addHandler(console_handler)
        
        # File handler if log directory specified
        if log_dir:
            log_path = Path(log_dir)
            log_path.mkdir(parents=True, exist_ok=True)
            
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            log_file = log_path / f"{name}_{timestamp}.log"
            
            file_handler = logging.FileHandler(log_file)
            file_handler.setLevel(level)
            file_formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(filename)s:%(lineno)d - %(message)s',
                datefmt='%Y-%m-%d %H:%M:%S'
            )
            file_handler.setFormatter(file_formatter)
            self.logger.addHandler(file_handler)
    
    def debug(self, message: str) -> None:
        """Log debug message."""
        self.logger.debug(message)
    
    def info(self, message: str) -> None:
        """Log info message."""
        self.logger.info(message)
    
    def warning(self, message: str) -> None:
        """Log warning message."""
        self.logger.warning(message)
    
    def error(self, message: str) -> None:
        """Log error message."""
        self.logger.error(message)
    
    def critical(self, message: str) -> None:
        """Log critical message."""
        self.logger.critical(message)


class DataPipelineLogger:
    """Logger specifically for data pipeline operations."""
    
    def __init__(self, base_logger: SciMLLogger):
        """
        Initialize data pipeline logger.
        
        Args:
            base_logger: Base SciML logger
        """
        self.logger = base_logger
        self.pipeline_stats = {
            'start_time': None,
            'end_time': None,
            'data_sources': {},
            'records_processed': 0,
            'errors': []
        }
    
    def start_pipeline(self, pipeline_name: str) -> None:
        """
        Log pipeline start.
        
        Args:
            pipeline_name: Name of the pipeline
        """
        self.pipeline_stats['start_time'] = datetime.now()
        self.logger.info(f"Starting pipeline: {pipeline_name}")
    
    def end_pipeline(self, pipeline_name: str) -> None:
        """
        Log pipeline end and summary.
        
        Args:
            pipeline_name: Name of the pipeline
        """
        self.pipeline_stats['end_time'] = datetime.now()
        duration = (self.pipeline_stats['end_time'] - 
                   self.pipeline_stats['start_time']).total_seconds()
        
        self.logger.info(f"Completed pipeline: {pipeline_name}")
        self.logger.info(f"Duration: {duration:.2f} seconds")
        self.logger.info(f"Records processed: {self.pipeline_stats['records_processed']}")
        
        if self.pipeline_stats['errors']:
            self.logger.warning(f"Errors encountered: {len(self.pipeline_stats['errors'])}")
    
    def log_data_source(self, source_name: str, 
                       records: int, 
                       status: str = "success") -> None:
        """
        Log data source processing.
        
        Args:
            source_name: Name of data source
            records: Number of records processed
            status: Processing status
        """
        self.pipeline_stats['data_sources'][source_name] = {
            'records': records,
            'status': status
        }
        self.pipeline_stats['records_processed'] += records
        self.logger.info(f"Data source {source_name}: {records} records - {status}")
    
    def log_error(self, error: Exception, context: str = "") -> None:
        """
        Log error with context.
        
        Args:
            error: Exception object
            context: Additional context
        """
        error_info = {
            'type': type(error).__name__,
            'message': str(error),
            'context': context,
            'timestamp': datetime.now().isoformat()
        }
        self.pipeline_stats['errors'].append(error_info)
        self.logger.error(f"Error in {context}: {type(error).__name__} - {str(error)}")
    
    def get_summary(self) -> dict:
        """
        Get pipeline summary statistics.
        
        Returns:
            Dictionary of pipeline statistics
        """
        return self.pipeline_stats.copy()


class ModelTrainingLogger:
    """Logger for model training operations."""
    
    def __init__(self, base_logger: SciMLLogger):
        """
        Initialize model training logger.
        
        Args:
            base_logger: Base SciML logger
        """
        self.logger = base_logger
        self.training_stats = {
            'epoch': 0,
            'train_loss': [],
            'val_loss': [],
            'metrics': {},
            'best_epoch': 0,
            'best_val_loss': float('inf')
        }
    
    def log_epoch(self, epoch: int, train_loss: float, 
                 val_loss: float, metrics: dict) -> None:
        """
        Log epoch training statistics.
        
        Args:
            epoch: Epoch number
            train_loss: Training loss
            val_loss: Validation loss
            metrics: Dictionary of metrics
        """
        self.training_stats['epoch'] = epoch
        self.training_stats['train_loss'].append(train_loss)
        self.training_stats['val_loss'].append(val_loss)
        self.training_stats['metrics'] = metrics
        
        if val_loss < self.training_stats['best_val_loss']:
            self.training_stats['best_val_loss'] = val_loss
            self.training_stats['best_epoch'] = epoch
        
        self.logger.info(
            f"Epoch {epoch}: Train Loss={train_loss:.6f}, "
            f"Val Loss={val_loss:.6f}, "
            f"Metrics={metrics}"
        )
    
    def log_model_save(self, model_path: str, epoch: int) -> None:
        """
        Log model save operation.
        
        Args:
            model_path: Path where model was saved
            epoch: Epoch number
        """
        self.logger.info(f"Model saved to {model_path} at epoch {epoch}")
    
    def get_training_summary(self) -> dict:
        """
        Get training summary statistics.
        
        Returns:
            Dictionary of training statistics
        """
        return self.training_stats.copy()


class PerformanceLogger:
    """Logger for performance metrics and timing."""
    
    def __init__(self, base_logger: SciMLLogger):
        """
        Initialize performance logger.
        
        Args:
            base_logger: Base SciML logger
        """
        self.logger = base_logger
        self.timings = {}
        self.current_operation = None
        self.start_time = None
    
    def start_operation(self, operation_name: str) -> None:
        """
        Start timing an operation.
        
        Args:
            operation_name: Name of operation
        """
        self.current_operation = operation_name
        self.start_time = datetime.now()
        self.logger.debug(f"Starting operation: {operation_name}")
    
    def end_operation(self) -> float:
        """
        End timing current operation.
        
        Returns:
            Duration in seconds
        """
        if self.current_operation is None or self.start_time is None:
            self.logger.warning("No operation in progress")
            return 0.0
        
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        
        self.timings[self.current_operation] = {
            'duration': duration,
            'start_time': self.start_time.isoformat(),
            'end_time': end_time.isoformat()
        }
        
        self.logger.info(f"Operation {self.current_operation} completed in {duration:.2f}s")
        
        self.current_operation = None
        self.start_time = None
        
        return duration
    
    def get_timings_summary(self) -> dict:
        """
        Get summary of all timed operations.
        
        Returns:
            Dictionary of operation timings
        """
        return self.timings.copy()


def setup_logger(name: str = "sciml_subsurface",
                log_dir: Optional[str] = None,
                level: int = logging.INFO) -> SciMLLogger:
    """
    Setup and return a configured logger.
    
    Args:
        name: Logger name
        log_dir: Directory for log files
        level: Logging level
        
    Returns:
        Configured SciMLLogger instance
    """
    return SciMLLogger(name=name, log_dir=log_dir, level=level)


def get_logger(name: str = "sciml_subsurface") -> SciMLLogger:
    """
    Get existing logger or create new one.
    
    Args:
        name: Logger name
        
    Returns:
        SciMLLogger instance
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        return setup_logger(name)
    return logger
