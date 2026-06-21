# SciML Subsurface Reservoir Characterization

Multi-modal Scientific Machine Learning (SciML) model for subsurface reservoir characterization and prediction using publicly available Western Canadian data.

## Overview

This project focuses on onshore Western Canada reservoir characterization by integrating multiple data modalities including well logs, seismic, gravity, electromagnetic (EM), lidar topographic data, and geological maps. The system provides a multi-modal SciML model for reservoir property prediction (porosity, permeability, saturation) with physics-informed constraints and uncertainty quantification.

**Note**: This tool is not a data processing engine for raw seismic data. It focuses on post-processing analysis, calibration, and multi-modal data integration using processed datasets.

## Scope

- **Geographic Focus**: Onshore Western Canada (Alberta, British Columbia, Saskatchewan)
- **Priority Regions**: Athabasca Oil Sands, Peace River, Montney Formation
- **Data Modalities**: Well logs, processed seismic, gravity, EM, lidar, geological maps
- **Output**: Reservoir property predictions with uncertainty quantification

## Project Structure

```
sciml-subsurface/
├── data/
│   ├── ingestion/          # Data loading modules
│   │   ├── well_loader.py
│   │   ├── seismic_loader.py
│   │   ├── gravity_loader.py
│   │   ├── em_loader.py
│   │   ├── lidar_loader.py
│   │   └── geology_loader.py
│   ├── preprocessing/      # Data calibration and normalization
│   │   ├── calibration.py
│   │   ├── normalization.py
│   │   ├── spatial_alignment.py
│   │   └── feature_engineering.py
│   └── validation/         # Data quality checks
│       ├── quality_checks.py
│       └── metadata_manager.py
├── models/
│   ├── architecture/       # Neural network architectures
│   │   ├── multimodal_network.py
│   │   ├── physics_informed.py
│   │   └── attention_mechanisms.py
│   ├── training/          # Training utilities
│   │   ├── loss_functions.py
│   │   ├── optimizer.py
│   │   └── validation.py
│   └── prediction/        # Inference and post-processing
│       ├── inference.py
│       ├── uncertainty.py
│       └── postprocessing.py
├── visualization/
│   ├── regional_view/     # Google Earth-like regional visualization
│   │   ├── terrain_3d.py
│   │   ├── layer_manager.py
│   │   └── geology_overlay.py
│   ├── subsurface_2d/     # 2D cross-sections
│   │   ├── cross_sections.py
│   │   ├── well_visualization.py
│   │   └── seismic_overlay.py
│   └── subsurface_3d/     # 3D volumetric rendering
│       ├── volumetric_render.py
│       ├── iso_surfaces.py
│       └── interactive_slicing.py
├── api/                   # API endpoints
│   ├── data_api.py
│   ├── model_api.py
│   └── visualization_api.py
├── config/                # Configuration files
│   ├── data_sources.yaml
│   ├── model_config.yaml
│   └── visualization_config.yaml
├── utils/                 # Utility modules
│   ├── coordinates.py
│   ├── file_io.py
│   └── logging.py
├── tests/                 # Unit tests
├── app.py                 # Main application entry point
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone <repository-url>
cd sciml-subsurface
```

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Create necessary directories:
```bash
mkdir -p data/raw data/processed data/cache logs
```

## Data Sources

### Well Logs
- **Alberta Energy Regulator (AER)**: Processed well logs in LAS format
- **BC Oil and Gas Commission (BCOGC)**: Processed well logs for British Columbia

### Seismic Data
- **Geological Survey of Canada (GSC)**: Processed seismic surveys
- **Alberta Geological Survey**: Regional seismic datasets

### Gravity Data
- **Canada Gravimetric Database**: National gravity anomaly data
- **GSC Gravity Maps**: Regional gravity maps

### Electromagnetic Data
- **GSC Airborne EM Surveys**: Airborne electromagnetic survey data
- **Provincial EM Datasets**: Provincial electromagnetic surveys

### LiDAR Data
- **OpenTopography**: Global LiDAR data portal
- **Provincial LiDAR Inventories**: Provincial LiDAR collections

### Geological Maps
- **Geological Survey of Canada**: National geological maps via WMS/WFS
- **Alberta Geological Survey**: Alberta geological maps
- **BC Geological Survey**: British Columbia geological maps
- **Saskatchewan Geological Survey**: Saskatchewan geological maps

## Usage

### Starting the Application

```bash
python app.py
```

The application will start on `http://localhost:5000`

### API Endpoints

#### Health Check
```
GET /api/health
```

#### Configuration
```
GET /api/config
```

#### Well Data
```
POST /api/wells/load
{
    "directory": "path/to/las/files",
    "region": "alberta",
    "pattern": "*.las"
}

GET /api/wells/list

GET /api/wells/<well_name>

POST /api/wells/filter
{
    "required_curves": ["GR", "RHOB", "NPHI"]
}
```

#### Geology Data
```
POST /api/geology/load
{
    "region": "athabasca",
    "service": "gsc_wms"
}

GET /api/geology/regions

GET /api/geology/<region>
```

#### Regions
```
GET /api/regions
```

### Python API

#### Loading Well Logs

```python
from data.ingestion.well_loader import WellLogLoader, load_aer_well_data
from utils.logging import SciMLLogger

logger = SciMLLogger()
well_db = load_aer_well_data("data/raw/wells", region="alberta", logger=logger)

# List available wells
wells = well_db.get_well_list()

# Load specific well
well_data = well_db.load_well("well_name")

# Filter wells by required curves
valid_wells = well_db.filter_by_curves(["GR", "RHOB", "NPHI"])
```

#### Loading Geological Maps

```python
from data.ingestion.geology_loader import GeologyMapLoader, load_regional_geology

loader = GeologyMapLoader(logger)
geo_db = load_regional_geology(region="athabasca", service="gsc_wms", logger=logger)

# Load geological data for region
gdf = geo_db.load_region_geology("athabasca")
```

#### Coordinate Transformations

```python
from utils.coordinates import CoordinateTransformer, RegionalBounds

# Transform coordinates
transformer = CoordinateTransformer(source_crs="EPSG:4326", target_crs="EPSG:3978")
x, y = transformer.transform(-115.0, 55.5)

# Get regional bounds
bounds = RegionalBounds.get_bounds("athabasca")
```

## Configuration

Configuration files are located in the `config/` directory:

- `data_sources.yaml`: Data source URLs and parameters
- `model_config.yaml`: Model architecture and training parameters
- `visualization_config.yaml`: Visualization settings and color schemes

## Key Features

### Multi-Modal Data Integration
- Well logs (processed LAS files)
- Seismic attributes
- Gravity anomalies
- EM conductivity
- LiDAR topography
- Geological maps

### SciML Model
- Multi-modal neural network with attention mechanisms
- Physics-informed constraints (mass conservation, fluid flow, elastic wave equation)
- Uncertainty quantification via Monte Carlo dropout
- Reservoir property prediction (porosity, permeability, saturation)

### Visualization
- **Regional View**: Google Earth-like 3D terrain with geological overlays
- **2D Subsurface**: Cross-sections, well log visualization, seismic overlays
- **3D Subsurface**: Volumetric rendering, iso-surfaces, interactive slicing

### Data Processing
- Well log calibration and normalization
- Seismic attribute extraction
- Data blending and fusion
- Spatial alignment and coordinate transformation
- Feature engineering for ML

## Technology Stack

- **Deep Learning**: PyTorch
- **Geospatial**: xarray, geopandas, rasterio, pyproj
- **Well Logs**: lasio, welly
- **Seismic**: obspy, segyio
- **Visualization**: Plotly, Dash, PyVista, Folium
- **Web Framework**: Flask
- **Data APIs**: requests, owslib

## Development Status

### Completed
- Project structure and configuration
- Utility modules (coordinates, file I/O, logging)
- Well log data loader
- Geological map loader
- Basic Flask API with endpoints
- Application entry point

### In Progress
- Seismic data loader
- Gravity data loader
- EM data loader
- LiDAR data loader
- Data preprocessing modules
- SciML model architecture

### Planned
- Multi-modal neural network implementation
- Physics-informed constraints
- Training pipeline
- Visualization modules
- Dash web interface
- Testing suite

## Contributing

This project is in early development. Contributions are welcome in the form of:
- Additional data loaders
- Model architecture improvements
- Visualization enhancements
- Bug fixes and documentation

## License

[Specify your license here]

## Acknowledgments

- Geological Survey of Canada (GSC)
- Alberta Energy Regulator (AER)
- Alberta Geological Survey
- BC Oil and Gas Commission
- BC Geological Survey
- OpenTopography

## Contact

[Your contact information]
