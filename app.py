"""
Main application entry point for SciML Subsurface Reservoir Characterization.
Provides Flask API and Dash web interface for the application.
"""

from flask import Flask, jsonify, request
from flask_cors import CORS
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from utils.logging import SciMLLogger
from utils.file_io import ConfigManager
from data.ingestion.well_loader import WellLogLoader, WellLogDatabase
from data.ingestion.geology_loader import GeologyMapLoader, RegionalGeologyDatabase

# Initialize Flask app
app = Flask(__name__)
CORS(app)

# Initialize logger
logger = SciMLLogger("sciml_app", log_dir="logs")

# Initialize configuration
config_manager = ConfigManager("config")

# Global data containers
well_database = None
geology_database = None


@app.route('/')
def home():
    """Home endpoint."""
    return jsonify({
        'name': 'SciML Subsurface Reservoir Characterization',
        'version': '0.1.0',
        'status': 'running',
        'description': 'Multi-modal SciML model for reservoir characterization using Western Canada data'
    })


@app.route('/api/health')
def health():
    """Health check endpoint."""
    return jsonify({'status': 'healthy'})


@app.route('/api/config')
def get_config():
    """Get application configuration."""
    try:
        data_sources = config_manager.load_config('data_sources')
        return jsonify(data_sources)
    except Exception as e:
        logger.error(f"Error loading config: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/wells/load', methods=['POST'])
def load_wells():
    """
    Load well log data from directory.
    
    Expected JSON payload:
    {
        "directory": "path/to/las/files",
        "region": "alberta",
        "pattern": "*.las"
    }
    """
    try:
        data = request.json
        directory = data.get('directory')
        region = data.get('region', 'alberta')
        pattern = data.get('pattern', '*.las')
        
        if not directory:
            return jsonify({'error': 'directory is required'}), 400
        
        loader = WellLogLoader(logger)
        well_data = loader.load_well_directory(directory, pattern=pattern)
        well_data = loader.filter_wells_by_region(well_data, region)
        
        # Save processed data
        processed_dir = f"data/processed/wells/{region}"
        loader.save_well_data(well_data, processed_dir, format="parquet")
        
        # Update global database
        global well_database
        well_database = WellLogDatabase(processed_dir, logger)
        
        return jsonify({
            'status': 'success',
            'wells_loaded': len(well_data),
            'region': region,
            'output_directory': processed_dir
        })
        
    except Exception as e:
        logger.error(f"Error loading wells: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/wells/list')
def list_wells():
    """Get list of available wells."""
    try:
        if well_database is None:
            return jsonify({'error': 'Well database not initialized'}), 400
        
        wells = well_database.get_well_list()
        stats = well_database.get_statistics()
        
        return jsonify({
            'wells': wells,
            'statistics': stats
        })
        
    except Exception as e:
        logger.error(f"Error listing wells: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/wells/<well_name>')
def get_well(well_name):
    """Get well data by name."""
    try:
        if well_database is None:
            return jsonify({'error': 'Well database not initialized'}), 400
        
        well_data = well_database.load_well(well_name)
        
        # Convert to dict for JSON response
        well_dict = well_data.to_dict(orient='records')
        
        return jsonify({
            'well_name': well_name,
            'data': well_dict,
            'columns': list(well_data.columns)
        })
        
    except Exception as e:
        logger.error(f"Error getting well {well_name}: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/wells/filter', methods=['POST'])
def filter_wells():
    """
    Filter wells by required curves.
    
    Expected JSON payload:
    {
        "required_curves": ["GR", "RHOB", "NPHI"]
    }
    """
    try:
        if well_database is None:
            return jsonify({'error': 'Well database not initialized'}), 400
        
        data = request.json
        required_curves = data.get('required_curves', ['GR', 'RHOB', 'NPHI'])
        
        valid_wells = well_database.filter_by_curves(required_curves)
        
        return jsonify({
            'valid_wells': valid_wells,
            'count': len(valid_wells),
            'required_curves': required_curves
        })
        
    except Exception as e:
        logger.error(f"Error filtering wells: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/geology/load', methods=['POST'])
def load_geology():
    """
    Load geological map data.
    
    Expected JSON payload:
    {
        "region": "athabasca",
        "service": "gsc_wms"
    }
    """
    try:
        data = request.json
        region = data.get('region', 'athabasca')
        service = data.get('service', 'gsc_wms')
        
        loader = GeologyMapLoader(logger)
        geology_db = load_regional_geology(region, service, logger=logger)
        
        # Update global database
        global geology_database
        geology_database = geology_db
        
        return jsonify({
            'status': 'success',
            'region': region,
            'service': service
        })
        
    except Exception as e:
        logger.error(f"Error loading geology: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/geology/regions')
def list_geology_regions():
    """Get list of available geological regions."""
    try:
        if geology_database is None:
            return jsonify({'error': 'Geology database not initialized'}), 400
        
        regions = geology_database.get_available_regions()
        
        return jsonify({
            'regions': regions
        })
        
    except Exception as e:
        logger.error(f"Error listing geology regions: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/geology/<region>')
def get_geology(region):
    """Get geological data for a region."""
    try:
        if geology_database is None:
            return jsonify({'error': 'Geology database not initialized'}), 400
        
        gdf = geology_database.load_region_geology(region)
        
        # Convert to GeoJSON
        geojson = gdf.to_json()
        
        return jsonify({
            'region': region,
            'geojson': geojson,
            'feature_count': len(gdf)
        })
        
    except Exception as e:
        logger.error(f"Error getting geology for {region}: {str(e)}")
        return jsonify({'error': str(e)}), 500


@app.route('/api/regions')
def get_regions():
    """Get available regions."""
    try:
        from utils.coordinates import RegionalBounds
        
        regions = {
            'western_canada': RegionalBounds.WESTERN_CANADA,
            'alberta': RegionalBounds.ALBERTA,
            'british_columbia': RegionalBounds.BRITISH_COLUMBIA,
            'saskatchewan': RegionalBounds.SASKATCHEWAN,
            'athabasca': RegionalBounds.ATHABASCA,
            'peace_river': RegionalBounds.PEACE_RIVER,
            'montney': RegionalBounds.MONTNEY,
        }
        
        # Convert bounds to dict format
        regions_dict = {}
        for name, bounds in regions.items():
            regions_dict[name] = {
                'lat_min': bounds[0],
                'lat_max': bounds[1],
                'lon_min': bounds[2],
                'lon_max': bounds[3]
            }
        
        return jsonify(regions_dict)
        
    except Exception as e:
        logger.error(f"Error getting regions: {str(e)}")
        return jsonify({'error': str(e)}), 500


def create_dash_app():
    """
    Create Dash application for web interface.
    This is a placeholder for the full Dash application.
    """
    try:
        import dash
        from dash import dcc, html
        import plotly.graph_objects as go
        
        dash_app = dash.Dash(__name__, server=app, url_base_pathname='/dashboard/')
        
        dash_app.layout = html.Div([
            html.H1('SciML Subsurface Reservoir Characterization'),
            html.Div([
                html.H2('Regional View'),
                dcc.Dropdown(
                    id='region-dropdown',
                    options=[
                        {'label': 'Athabasca', 'value': 'athabasca'},
                        {'label': 'Peace River', 'value': 'peace_river'},
                        {'label': 'Montney', 'value': 'montney'},
                    ],
                    value='athabasca'
                ),
                dcc.Graph(id='regional-map')
            ]),
            html.Div([
                html.H2('Well Log Viewer'),
                dcc.Dropdown(id='well-dropdown'),
                dcc.Graph(id='well-log-plot')
            ])
        ])
        
        return dash_app
        
    except ImportError:
        logger.warning("Dash not installed, skipping web interface")
        return None


def main():
    """Main entry point."""
    logger.info("Starting SciML Subsurface Reservoir Characterization application")
    
    # Create necessary directories
    Path("logs").mkdir(exist_ok=True)
    Path("data/raw").mkdir(parents=True, exist_ok=True)
    Path("data/processed").mkdir(parents=True, exist_ok=True)
    Path("data/cache").mkdir(parents=True, exist_ok=True)
    
    # Try to create Dash app
    dash_app = create_dash_app()
    
    # Run Flask app
    port = 5000
    debug = True
    
    logger.info(f"Starting Flask server on port {port}")
    app.run(host='0.0.0.0', port=port, debug=debug)


if __name__ == '__main__':
    main()
