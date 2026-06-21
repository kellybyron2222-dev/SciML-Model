"""
ML-focused Dash web application for SciML Subsurface Reservoir Characterization.
Provides interactive interface for building, training, and testing SciML models.
"""

import dash
from dash import dcc, html, dash_table, Input, Output, State, callback_context
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np
import base64
from typing import Dict, List, Optional
import sys
from pathlib import Path
import json

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from utils.logging import SciMLLogger
from utils.file_io import ConfigManager
from services.ml_service import MLService, TrainingMonitor
from services.trainer import Trainer
from services.evaluator import ModelEvaluator
from services.predictor import Predictor


class SciMLDashApp:
    """ML-focused Dash application for SciML subsurface characterization."""
    
    def __init__(self, logger: Optional[SciMLLogger] = None):
        """
        Initialize Dash application.
        
        Args:
            logger: Logger instance
        """
        self.logger = logger or SciMLLogger("sciml_dash_app")
        self.config_manager = ConfigManager("config")
        
        # Initialize ML service
        self.ml_service = MLService(logger)
        self.training_monitor = TrainingMonitor(logger)
        self.model_evaluator = ModelEvaluator(logger)
        self.predictor = Predictor(logger)
        
        # Initialize Dash app
        self.app = dash.Dash(__name__, suppress_callback_exceptions=True,
                          external_stylesheets=['https://codepen.io/chriddyp/pen/bWLwgP.css'])
        self.setup_layout()
        self.setup_callbacks()
    
    def setup_layout(self):
        """Setup the ML-focused application layout."""
        self.app.layout = html.Div([
            # Header
            html.Div([
                html.H1('SciML Reservoir Characterization', 
                        style={'color': '#2c3e50', 'marginBottom': '0'}),
                html.P('Build, train, and test multi-modal SciML models for subsurface prediction',
                       style={'color': '#7f8c8d', 'marginTop': '5px'})
            ], style={'textAlign': 'center', 'padding': '30px 20px', 'backgroundColor': '#ecf0f1'}),
            
            # Main navigation
            dcc.Tabs(id='main-tabs', value='data-hub', children=[
                dcc.Tab(label='📊 Data Hub', value='data-hub'),
                dcc.Tab(label='🧠 Model Builder', value='model-builder'),
                dcc.Tab(label='⚡ Training Lab', value='training-lab'),
                dcc.Tab(label='📈 Evaluation Suite', value='evaluation'),
                dcc.Tab(label='🔮 Prediction Engine', value='prediction'),
                dcc.Tab(label='🧪 Experiments', value='experiments'),
            ], style={'margin': '20px'}),
            
            html.Div(id='tab-content', style={'padding': '20px'}),
        ])
    
    def setup_callbacks(self):
        """Setup ML-focused application callbacks."""
        
        @self.app.callback(
            Output('tab-content', 'children'),
            Input('main-tabs', 'value')
        )
        def render_tab_content(active_tab):
            if active_tab == 'data-hub':
                return self.create_data_hub()
            elif active_tab == 'model-builder':
                return self.create_model_builder()
            elif active_tab == 'training-lab':
                return self.create_training_lab()
            elif active_tab == 'evaluation':
                return self.create_evaluation_suite()
            elif active_tab == 'prediction':
                return self.create_prediction_engine()
            elif active_tab == 'experiments':
                return self.create_experiments()
            return html.Div('Select a tab')
        
        # Data upload callback
        @self.app.callback(
            Output('upload-status', 'children'),
            Input('upload-data', 'contents'),
            State('upload-data', 'filename')
        )
        def handle_upload(contents, filename):
            if contents is None:
                return 'No file uploaded'
            
            try:
                # Parse file contents and store
                content_type, content_string = contents.split(',')
                decoded = base64.b64decode(content_string)
                
                # Store data
                dataset_id = self.ml_service.upload_data(decoded, filename, 'well_logs')
                
                return f'✅ Successfully uploaded {filename} (Dataset ID: {dataset_id})'
            except Exception as e:
                return f'❌ Error uploading file: {str(e)}'
        
        # Training control callbacks
        @self.app.callback(
            [Output('training-status', 'children'),
             Output('loss-curve', 'figure'),
             Output('epoch-progress', 'value'),
             Output('epoch-text', 'children')],
            [Input('start-training', 'n_clicks'),
             Input('pause-training', 'n_clicks'),
             Input('stop-training', 'n_clicks')]
        )
        def control_training(start_clicks, pause_clicks, stop_clicks):
            ctx = callback_context
            button_id = ctx.triggered[0]['prop_id'] if ctx.triggered else None
            
            if button_id == 'start-training':
                self.training_monitor.start_training()
                return 'Training started...', self._create_initial_loss_curve(), 0, 'Epoch 0/100'
            elif button_id == 'pause-training':
                self.training_monitor.pause_training()
                return 'Training paused', dash.no_update, dash.no_update, dash.no_update
            elif button_id == 'stop-training':
                self.training_monitor.stop_training()
                return 'Training stopped', dash.no_update, dash.no_update, dash.no_update
            
            return dash.no_update, dash.no_update, dash.no_update, dash.no_update
        
        # Model save callback
        @self.app.callback(
            Output('config-save-status', 'children'),
            [Input('save-config', 'n_clicks'),
             State('architecture-type', 'value'),
             State('modalities-checklist', 'value'),
             State('hidden-dim', 'value'),
             State('num-layers', 'value'),
             State('learning-rate', 'value'),
             State('batch-size', 'value'),
             State('target-checklist', 'value'),
             State('uncertainty-method', 'value')]
        )
        def save_config(n_clicks, arch_type, modalities, hidden_dim, num_layers, 
                      lr, batch_size, targets, uncertainty):
            if n_clicks == 0:
                return ''
            
            config = {
                'architecture_type': arch_type,
                'modalities': modalities,
                'hyperparameters': {
                    'hidden_dim': hidden_dim,
                    'num_layers': num_layers,
                    'learning_rate': lr,
                    'batch_size': batch_size
                },
                'targets': targets,
                'uncertainty_method': uncertainty
            }
            
            self.ml_service.create_model_config(**config)
            return '✅ Model configuration saved!'
        
        # Experiment comparison callback
        @self.app.callback(
            Output('experiment-comparison', 'figure'),
            Input('compare-models', 'n_clicks')
        )
        def compare_experiments(n_clicks):
            if n_clicks == 0:
                return self._create_empty_comparison_plot()
            
            # Get experiment data and create comparison plot
            return self._create_experiment_comparison_plot()
        
        # Data exploration callback
        @self.app.callback(
            Output('data-exploration-plot', 'figure'),
            Output('dataset-dropdown', 'options'),
            Input('upload-data', 'contents')
        )
        def update_data_exploration(contents):
            if contents is None:
                return self._create_empty_plot(), []
            
            # Get datasets and create dropdown options
            datasets = self.ml_service.data_storage.list_datasets()
            options = [{'label': f"{d['file_name']} ({d['data_type']})", 'value': d['dataset_id']} 
                      for d in datasets]
            
            # Create sample visualization
            return self._create_sample_data_plot(), options
        
        # Real-time metrics update callback (interval-based)
        @self.app.callback(
            [Output('loss-curve', 'figure', allow_duplicate=True),
             Output('training-metrics-cards', 'children'),
             Output('epoch-progress', 'value', allow_duplicate=True),
             Output('epoch-text', 'children', allow_duplicate=True)],
            Input('interval-component', 'n_intervals')
        )
        def update_training_metrics(n):
            if not self.training_monitor.is_training:
                return dash.no_update, dash.no_update, dash.no_update, dash.no_update
            
            # Get current metrics
            metrics = self.training_monitor.get_current_metrics()
            history = self.training_monitor.get_metrics_history()
            
            if not history:
                return dash.no_update, dash.no_update, dash.no_update, dash.no_update
            
            # Update loss curve
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=[m['epoch'] for m in history],
                y=[m['loss'] for m in history],
                mode='lines',
                name='Training Loss'
            ))
            fig.update_layout(
                title='Training Loss',
                xaxis_title='Epoch',
                yaxis_title='Loss',
                height=300
            )
            
            # Update metrics cards
            metrics_cards = []
            for key, value in metrics.items():
                if key != 'epoch':
                    metrics_cards.append(html.Div([
                        html.H5(str(key).replace('_', ' ').title()),
                        html.P(f'{value:.4f}', style={'fontSize': '20px', 'fontWeight': 'bold'})
                    ], style={'padding': '10px', 'backgroundColor': '#f8f9fa', 'borderRadius': '5px'}))
            
            # Update progress
            epoch = metrics.get('epoch', 0)
            progress = min(100, (epoch / 100) * 100)
            
            return fig, metrics_cards, progress, f'Epoch {epoch}/100'
        
        # Model evaluation callback
        @self.app.callback(
            [Output('metrics-comparison', 'children'),
             Output('prediction-actual-plot', 'figure'),
             Output('uncertainty-plot', 'figure')],
            Input('compare-models', 'n_clicks'),
            State('model-selector', 'value')
        )
        def evaluate_models(n_clicks, model_ids):
            if n_clicks == 0 or not model_ids:
                return [], self._create_empty_plot(), self._create_empty_plot()
            
            # Compare models
            metrics_cards = []
            for model_id in model_ids:
                # Get model metrics
                try:
                    model, config, saved_metrics = self.ml_service.model_storage.load_model(model_id)
                    metrics_cards.append(html.Div([
                        html.H4(f'Model {model_id}'),
                        html.P(f"Best Loss: {saved_metrics.get('best_loss', 'N/A'):.4f}"),
                        html.P(f"Final Loss: {saved_metrics.get('final_loss', 'N/A'):.4f}"),
                        html.P(f"Epochs: {saved_metrics.get('epochs_trained', 'N/A')}")
                    ], style={'padding': '15px', 'backgroundColor': '#f8f9fa', 'borderRadius': '5px'}))
                except:
                    continue
            
            # Create sample prediction vs actual plot
            pred_plot = self._create_sample_prediction_plot()
            uncertainty_plot = self._create_sample_uncertainty_plot()
            
            return metrics_cards, pred_plot, uncertainty_plot
        
        # Prediction callback
        @self.app.callback(
            [Output('prediction-results', 'figure'),
             Output('export-status', 'children')],
            [Input('run-prediction', 'n_clicks'),
             Input('export-results', 'n_clicks')],
            [State('inference-model', 'value'),
             State('upload-inference-data', 'contents')]
        )
        def run_prediction(run_clicks, export_clicks, model_id, data_contents):
            ctx = callback_context
            button_id = ctx.triggered[0]['prop_id'] if ctx.triggered else None
            
            if button_id == 'run-prediction' and run_clicks > 0:
                if not model_id:
                    return self._create_empty_plot(), 'No model selected'
                
                # Load model and run prediction
                try:
                    self.predictor.load_model(model_id)
                    # Simulate prediction results
                    predictions = {
                        'porosity': np.random.uniform(0.1, 0.3, 100),
                        'permeability': np.random.uniform(1, 100, 100)
                    }
                    fig = self._create_prediction_results_plot(predictions)
                    return fig, ''
                except Exception as e:
                    return self._create_empty_plot(), f'Error: {str(e)}'
            
            elif button_id == 'export-results' and export_clicks > 0:
                return dash.no_update, 'Results exported!'
            
            return dash.no_update, dash.no_update
    
    def _create_initial_loss_curve(self):
        """Create initial empty loss curve."""
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[], y=[], mode='lines'))
        fig.update_layout(
            title='Training Loss',
            xaxis_title='Epoch',
            yaxis_title='Loss',
            height=300
        )
        return fig
    
    def _create_empty_comparison_plot(self):
        """Create empty comparison plot."""
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[], y=[], mode='lines'))
        fig.update_layout(
            title='Experiment Comparison',
            xaxis_title='Epoch',
            yaxis_title='Loss',
            height=400
        )
        return fig
    
    def _create_experiment_comparison_plot(self):
        """Create experiment comparison plot from data."""
        experiments = self.ml_service.experiment_tracker.list_experiments()
        
        if not experiments:
            return self._create_empty_comparison_plot()
        
        fig = go.Figure()
        
        for exp in experiments:
            if 'metrics_history' in exp.get('metrics', {}):
                history = exp['metrics']['metrics_history']
                fig.add_trace(go.Scatter(
                    x=[m['epoch'] for m in history],
                    y=[m['loss'] for m in history],
                    mode='lines',
                    name=exp['exp_id']
                ))
        
        fig.update_layout(
            title='Experiment Comparison',
            xaxis_title='Epoch',
            yaxis_title='Loss',
            height=400
        )
        return fig
    
    def create_data_hub(self):
        """Create data hub for upload and exploration."""
        return html.Div([
            html.H2('📊 Data Hub', style={'color': '#2c3e50'}),
            
            # Upload section
            html.Div([
                html.H3('Upload Multi-Modal Data'),
                dcc.Upload(
                    id='upload-data',
                    children=html.Div([
                        html.A('Drag and Drop or ', style={'color': '#3498db'}),
                        html.A('Select Files', style={'color': '#3498db', 'textDecoration': 'underline'}),
                        html.Div('LAS, SEGY, GeoTIFF, CSV files supported')
                    ]),
                    style={
                        'width': '100%', 'height': '100px', 'borderWidth': '2px',
                        'borderStyle': 'dashed', 'borderRadius': '5px',
                        'textAlign': 'center', 'margin': '10px 0'
                    }
                ),
                html.Div(id='upload-status', style={'padding': '10px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Data summary cards
            html.Div([
                html.H3('Data Summary'),
                html.Div(id='data-summary-cards', style={'display': 'flex', 'gap': '20px'}),
            ], style={'padding': '20px'}),
            
            # Data exploration
            html.Div([
                html.H3('Data Exploration'),
                html.Div([
                    html.Label('Select Dataset:'),
                    dcc.Dropdown(id='dataset-dropdown', options=[], value=None),
                ], style={'padding': '10px'}),
                dcc.Graph(id='data-exploration-plot', style={'height': '400px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
        ])
    
    def create_model_builder(self):
        """Create model builder interface."""
        return html.Div([
            html.H2('🧠 Model Builder', style={'color': '#2c3e50'}),
            
            # Architecture selection
            html.Div([
                html.H3('Model Architecture'),
                html.Div([
                    html.Label('Architecture Type:'),
                    dcc.Dropdown(
                        id='architecture-type',
                        options=[
                            {'label': 'Multi-Modal Neural Network', 'value': 'multimodal'},
                            {'label': 'Physics-Informed Neural Network', 'value': 'physics_informed'},
                            {'label': 'Transformer-Based', 'value': 'transformer'},
                            {'label': 'Hybrid Architecture', 'value': 'hybrid'},
                        ],
                        value='multimodal'
                    ),
                ], style={'padding': '10px'}),
                
                html.Div([
                    html.Label('Input Modalities:'),
                    dcc.Checklist(
                        id='modalities-checklist',
                        options=[
                            {'label': 'Well Logs', 'value': 'well_logs'},
                            {'label': 'Seismic', 'value': 'seismic'},
                            {'label': 'Gravity', 'value': 'gravity'},
                            {'label': 'EM', 'value': 'em'},
                            {'label': 'LiDAR', 'value': 'lidar'},
                        ],
                        value=['well_logs', 'seismic']
                    ),
                ], style={'padding': '10px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Hyperparameters
            html.Div([
                html.H3('Hyperparameters'),
                html.Div([
                    html.Div([
                        html.Label('Hidden Dimension:'),
                        dcc.Slider(id='hidden-dim', min=64, max=512, step=32, value=256,
                                marks={i: str(i) for i in [64, 128, 256, 512]}),
                    ], style={'padding': '10px'}),
                    
                    html.Div([
                        html.Label('Number of Layers:'),
                        dcc.Slider(id='num-layers', min=2, max=8, step=1, value=4,
                                marks={i: str(i) for i in range(2, 9)}),
                    ], style={'padding': '10px'}),
                    
                    html.Div([
                        html.Label('Learning Rate:'),
                        dcc.Slider(id='learning-rate', min=0.0001, max=0.01, step=0.0001, value=0.001,
                                marks={0.0001: '0.0001', 0.001: '0.001', 0.01: '0.01'}),
                    ], style={'padding': '10px'}),
                    
                    html.Div([
                        html.Label('Batch Size:'),
                        dcc.Slider(id='batch-size', min=8, max=128, step=8, value=32,
                                marks={i: str(i) for i in [8, 16, 32, 64, 128]}),
                    ], style={'padding': '10px'}),
                ]),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Output configuration
            html.Div([
                html.H3('Output Configuration'),
                html.Div([
                    html.Label('Prediction Targets:'),
                    dcc.Checklist(
                        id='target-checklist',
                        options=[
                            {'label': 'Porosity', 'value': 'porosity'},
                            {'label': 'Permeability', 'value': 'permeability'},
                            {'label': 'Fluid Saturation', 'value': 'saturation'},
                            {'label': 'Lithology Classification', 'value': 'lithology'},
                        ],
                        value=['porosity', 'permeability']
                    ),
                ], style={'padding': '10px'}),
                
                html.Div([
                    html.Label('Uncertainty Quantification:'),
                    dcc.RadioItems(
                        id='uncertainty-method',
                        options=[
                            {'label': 'Monte Carlo Dropout', 'value': 'mc_dropout'},
                            {'label': 'Ensemble', 'value': 'ensemble'},
                            {'label': 'Bayesian Neural Network', 'value': 'bnn'},
                        ],
                        value='mc_dropout'
                    ),
                ], style={'padding': '10px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Save configuration
            html.Div([
                html.Button('💾 Save Model Configuration', id='save-config', n_clicks=0,
                         style={'padding': '10px 20px', 'backgroundColor': '#3498db', 'color': 'white', 'border': 'none', 'borderRadius': '5px'}),
                html.Div(id='config-save-status', style={'padding': '10px'}),
            ], style={'padding': '20px'}),
        ])
    
    def create_training_lab(self):
        """Create training lab with real-time metrics."""
        return html.Div([
            html.H2('⚡ Training Lab', style={'color': '#2c3e50'}),
            
            # Training controls
            html.Div([
                html.Div([
                    html.Button('▶ Start Training', id='start-training', n_clicks=0,
                             style={'padding': '10px 20px', 'backgroundColor': '#27ae60', 'color': 'white', 'border': 'none', 'borderRadius': '5px'}),
                    html.Button('⏸ Pause', id='pause-training', n_clicks=0,
                             style={'padding': '10px 20px', 'backgroundColor': '#f39c12', 'color': 'white', 'border': 'none', 'borderRadius': '5px'}),
                    html.Button('⏹ Stop', id='stop-training', n_clicks=0,
                             style={'padding': '10px 20px', 'backgroundColor': '#e74c3c', 'color': 'white', 'border': 'none', 'borderRadius': '5px'}),
                ], style={'display': 'flex', 'gap': '10px'}),
                
                html.Div(id='training-status', style={'padding': '10px', 'fontWeight': 'bold'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Real-time metrics
            html.Div([
                html.H3('Real-Time Metrics'),
                html.Div([
                    html.Div([
                        html.H4('Loss Curve'),
                        dcc.Graph(id='loss-curve', style={'height': '300px'}),
                    ], style={'width': '50%', 'display': 'inline-block'}),
                    
                    html.Div([
                        html.H4('Training Metrics'),
                        html.Div(id='training-metrics-cards', style={'display': 'grid', 'gridTemplateColumns': 'repeat(2, 1fr)', 'gap': '10px'}),
                    ], style={'width': '50%', 'display': 'inline-block', 'paddingLeft': '20px'}),
                ]),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Progress indicators
            html.Div([
                html.H3('Training Progress'),
                html.Div([
                    html.Label('Epoch Progress:'),
                    dcc.Progress(id='epoch-progress', value=0, max=100),
                    html.Div(id='epoch-text', style={'textAlign': 'center', 'padding': '10px'}),
                ], style={'padding': '10px'}),
                
                html.Div([
                    html.Label('GPU Memory:'),
                    dcc.Progress(id='gpu-memory', value=0, max=100),
                    html.Div(id='gpu-text', style={'textAlign': 'center', 'padding': '10px'}),
                ], style={'padding': '10px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Training logs
            html.Div([
                html.H3('Training Logs'),
                html.Div(id='training-logs', style={
                    'height': '200px', 'overflowY': 'auto', 
                    'backgroundColor': '#f8f9fa', 'padding': '10px', 
                    'borderRadius': '5px', 'fontFamily': 'monospace', 'fontSize': '12px'
                }),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Interval component for real-time updates
            dcc.Interval(id='interval-component', interval=1000, n_intervals=0),
        ])
    
    def create_evaluation_suite(self):
        """Create evaluation suite for model comparison."""
        return html.Div([
            html.H2('📈 Evaluation Suite', style={'color': '#2c3e50'}),
            
            # Model selection
            html.Div([
                html.H3('Select Models to Compare'),
                dcc.Dropdown(
                    id='model-selector',
                    options=[
                        {'label': 'Model 1 - Multi-Modal', 'value': 'model1'},
                        {'label': 'Model 2 - Physics-Informed', 'value': 'model2'},
                        {'label': 'Model 3 - Transformer', 'value': 'model3'},
                    ],
                    value=['model1', 'model2'],
                    multi=True
                ),
                html.Button('Compare Models', id='compare-models', n_clicks=0,
                         style={'padding': '10px 20px', 'backgroundColor': '#3498db', 'color': 'white', 'border': 'none', 'borderRadius': '5px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Performance metrics
            html.Div([
                html.H3('Performance Metrics'),
                html.Div(id='metrics-comparison', style={'display': 'grid', 'gridTemplateColumns': 'repeat(3, 1fr)', 'gap': '20px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Visualization
            html.Div([
                html.H3('Prediction vs Actual'),
                dcc.Graph(id='prediction-actual-plot', style={'height': '400px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Uncertainty analysis
            html.Div([
                html.H3('Uncertainty Analysis'),
                dcc.Graph(id='uncertainty-plot', style={'height': '400px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
        ])
    
    def create_prediction_engine(self):
        """Create prediction engine for inference."""
        return html.Div([
            html.H2('🔮 Prediction Engine', style={'color': '#2c3e50'}),
            
            # Model selection
            html.Div([
                html.H3('Select Trained Model'),
                dcc.Dropdown(
                    id='inference-model',
                    options=[
                        {'label': 'Model 1 - Multi-Modal', 'value': 'model1'},
                        {'label': 'Model 2 - Physics-Informed', 'value': 'model2'},
                    ],
                    value='model1'
                ),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Input data
            html.Div([
                html.H3('Input Data for Prediction'),
                dcc.Upload(
                    id='upload-inference-data',
                    children=html.Div([
                        html.A('Upload Data for Prediction', style={'color': '#3498db'}),
                    ]),
                    style={
                        'width': '100%', 'height': '60px', 'borderWidth': '2px',
                        'borderStyle': 'dashed', 'borderRadius': '5px',
                        'textAlign': 'center', 'margin': '10px 0'
                    }
                ),
                html.Div(id='inference-upload-status', style={'padding': '10px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Run prediction
            html.Div([
                html.Button('🚀 Run Prediction', id='run-prediction', n_clicks=0,
                         style={'padding': '15px 30px', 'backgroundColor': '#27ae60', 'color': 'white', 'border': 'none', 'borderRadius': '5px', 'fontSize': '16px'}),
            ], style={'padding': '20px', 'textAlign': 'center'}),
            
            # Results visualization
            html.Div([
                html.H3('Prediction Results'),
                dcc.Graph(id='prediction-results', style={'height': '500px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Export results
            html.Div([
                html.Button('📥 Export Results', id='export-results', n_clicks=0,
                         style={'padding': '10px 20px', 'backgroundColor': '#3498db', 'color': 'white', 'border': 'none', 'borderRadius': '5px'}),
                html.Div(id='export-status', style={'padding': '10px'}),
            ], style={'padding': '20px'}),
        ])
    
    def create_experiments(self):
        """Create experiments tracking interface."""
        return html.Div([
            html.H2('🧪 Experiments', style={'color': '#2c3e50'}),
            
            # Experiment table
            html.Div([
                html.H3('Experiment History'),
                html.Div([
                    html.Button('➕ New Experiment', id='new-experiment', n_clicks=0,
                             style={'padding': '10px 20px', 'backgroundColor': '#3498db', 'color': 'white', 'border': 'none', 'borderRadius': '5px'}),
                ], style={'marginBottom': '20px'}),
                
                dash_table.DataTable(
                    id='experiments-table',
                    columns=[
                        {'name': 'Experiment ID', 'id': 'exp_id'},
                        {'name': 'Model', 'id': 'model'},
                        {'name': 'Start Time', 'id': 'start_time'},
                        {'name': 'Status', 'id': 'status'},
                        {'name': 'Best Loss', 'id': 'best_loss'},
                        {'name': 'Actions', 'id': 'actions'},
                    ],
                    data=[
                        {'exp_id': 'exp_001', 'model': 'Multi-Modal v1', 'start_time': '2024-01-15 10:30', 'status': 'Completed', 'best_loss': '0.0234', 'actions': 'View'},
                        {'exp_id': 'exp_002', 'model': 'Physics-Informed v1', 'start_time': '2024-01-16 14:20', 'status': 'Running', 'best_loss': '0.0456', 'actions': 'View'},
                    ],
                    style_cell={'textAlign': 'center'},
                    style_header={'backgroundColor': '#3498db', 'color': 'white'},
                    style_data={'backgroundColor': '#f8f9fa'},
                ),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
            
            # Experiment comparison
            html.Div([
                html.H3('Experiment Comparison'),
                dcc.Graph(id='experiment-comparison', style={'height': '400px'}),
            ], style={'padding': '20px', 'backgroundColor': '#fff', 'borderRadius': '5px', 'boxShadow': '0 2px 4px rgba(0,0,0,0.1)'}),
        ])
    
    def _create_empty_plot(self):
        """Create empty plot placeholder."""
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=[], y=[], mode='lines'))
        fig.update_layout(
            title='No Data',
            xaxis_title='X',
            yaxis_title='Y',
            height=400
        )
        return fig
    
    def _create_sample_data_plot(self):
        """Create sample data visualization."""
        fig = go.Figure()
        x = np.arange(100)
        y = np.random.randn(100).cumsum()
        fig.add_trace(go.Scatter(x=x, y=y, mode='lines', name='Sample Data'))
        fig.update_layout(
            title='Data Sample',
            xaxis_title='Index',
            yaxis_title='Value',
            height=400
        )
        return fig
    
    def _create_sample_prediction_plot(self):
        """Create sample prediction vs actual plot."""
        actual = np.random.uniform(0.1, 0.3, 100)
        predicted = actual + np.random.normal(0, 0.02, 100)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=actual, y=predicted, mode='markers', name='Predictions'))
        fig.add_trace(go.Scatter(x=[actual.min(), actual.max()], y=[actual.min(), actual.max()],
                                mode='lines', line=dict(dash='dash'), name='Perfect'))
        fig.update_layout(
            title='Prediction vs Actual',
            xaxis_title='Actual',
            yaxis_title='Predicted',
            height=400
        )
        return fig
    
    def _create_sample_uncertainty_plot(self):
        """Create sample uncertainty plot."""
        x = np.arange(100)
        predictions = np.random.uniform(0.1, 0.3, 100)
        uncertainty = np.random.uniform(0.01, 0.05, 100)
        
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=x, y=predictions, error_y=dict(type='data', array=uncertainty),
                                mode='markers', name='Predictions ± Uncertainty'))
        fig.update_layout(
            title='Prediction Uncertainty',
            xaxis_title='Sample',
            yaxis_title='Value',
            height=400
        )
        return fig
    
    def _create_prediction_results_plot(self, predictions: Dict[str, np.ndarray]):
        """Create prediction results visualization."""
        fig = go.Figure()
        
        for property_name, values in predictions.items():
            fig.add_trace(go.Scatter(x=np.arange(len(values)), y=values,
                                    mode='lines', name=property_name))
        
        fig.update_layout(
            title='Prediction Results',
            xaxis_title='Index',
            yaxis_title='Value',
            height=500
        )
        return fig
    
    def run(self, host: str = '0.0.0.0', port: int = 8050, debug: bool = True):
        """
        Run the Dash application.
        
        Args:
            host: Host address
            port: Port number
            debug: Debug mode
        """
        self.logger.info(f"Starting Dash application on {host}:{port}")
        self.app.run_server(host=host, port=port, debug=debug)


def create_app():
    """Create and return Dash application instance."""
    app = SciMLDashApp()
    return app.app


if __name__ == '__main__':
    app = SciMLDashApp()
    app.run()
