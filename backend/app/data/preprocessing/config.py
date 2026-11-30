"""ROADGUARD Preprocessing Configuration.

Contains dataset schema definitions, valid ranges, categorical sets, and configuration models.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple


@dataclass(frozen=True)
class DatasetSchemaConfig:
    """Schema constraints and configuration for a dataset."""
    name: str
    expected_columns: List[str]
    numerical_ranges: Dict[str, Tuple[Optional[float], Optional[float]]] = field(default_factory=dict)
    allowed_categories: Dict[str, Set[str]] = field(default_factory=dict)
    datetime_columns: List[str] = field(default_factory=list)
    id_columns: List[str] = field(default_factory=list)
    record_id_column: str = "record_id"


# Configuration for dataset_traffic_accident_prediction1.csv
ACCIDENT_PREDICTION_SCHEMA = DatasetSchemaConfig(
    name="dataset_traffic_accident_prediction1",
    expected_columns=[
        "Weather",
        "Road_Type",
        "Time_of_Day",
        "Traffic_Density",
        "Speed_Limit",
        "Number_of_Vehicles",
        "Driver_Alcohol",
        "Accident_Severity",
        "Road_Condition",
        "Vehicle_Type",
        "Driver_Age",
        "Driver_Experience",
        "Road_Light_Condition",
        "Accident",
    ],
    numerical_ranges={
        "Traffic_Density": (0.0, 3.0),         # Categorical density indicator [0, 1, 2]
        "Speed_Limit": (10.0, 250.0),          # km/h or mph bounds observed [30..213]
        "Number_of_Vehicles": (1.0, 50.0),     # Vehicles involved
        "Driver_Alcohol": (0.0, 1.0),          # Binary flag 0 or 1
        "Driver_Age": (16.0, 100.0),           # Legal driving age to reasonable upper bound
        "Driver_Experience": (0.0, 80.0),      # Driver experience in years
        "Accident": (0.0, 1.0),                # Binary target
    },
    allowed_categories={
        "Weather": {"Clear", "Rainy", "Foggy", "Stormy", "Snowy"},
        "Road_Type": {"City Road", "Rural Road", "Highway", "Mountain Road"},
        "Time_of_Day": {"Morning", "Afternoon", "Evening", "Night"},
        "Accident_Severity": {"Low", "Moderate", "High"},
        "Road_Condition": {"Dry", "Wet", "Icy", "Under Construction"},
        "Vehicle_Type": {"Car", "Truck", "Bus", "Motorcycle"},
        "Road_Light_Condition": {"Daylight", "Artificial Light", "No Light"},
    },
)

# Configuration for Sensor Traffic Networks (METR-LA, PEMS-BAY)
SENSOR_DATA_SCHEMA = DatasetSchemaConfig(
    name="sensor_traffic_network",
    expected_columns=["timestamp"],  # Transformed from 'Unnamed: 0'
    numerical_ranges={
        "speed": (0.0, 120.0),  # Highway sensor speed in mph (typically 0-100)
    },
    datetime_columns=["timestamp"],
    id_columns=["timestamp"],
)

# Reference Indian Cities and States standard coordinates / canonical names
INDIAN_CITIES_COORDINATES: Dict[str, Tuple[float, float]] = {
    "Agra": (27.1767, 78.0081),
    "Ahmedabad": (23.0225, 72.5714),
    "Allahabad (Prayagraj)": (25.4358, 81.8463),
    "Amritsar": (31.6340, 74.8723),
    "Asansol Durgapur": (23.6889, 86.9661),
    "Aurangabad": (19.8762, 75.3433),
    "Bengaluru": (12.9716, 77.5946),
    "Bhopal": (23.2599, 77.4126),
    "Chandigarh": (30.7333, 76.7794),
    "Chennai": (13.0827, 80.2707),
    "Coimbatore": (11.0168, 76.9558),
    "Delhi": (28.7041, 77.1025),
    "Dhanbad": (23.7957, 86.4304),
    "Faridabad": (28.4089, 77.3178),
    "Ghaziabad": (28.6692, 77.4538),
    "Gwalior": (26.2183, 78.1828),
    "Hyderabad": (17.3850, 78.4867),
    "Indore": (22.7196, 75.8577),
    "Jabalpur": (23.1815, 79.9864),
    "Jaipur": (26.9124, 75.7873),
    "Jamshedpur": (22.8046, 86.2029),
    "Jodhpur": (26.2389, 73.0243),
    "Kannur": (11.8745, 75.3704),
    "Kanpur": (26.4499, 80.3319),
    "Kochi": (9.9312, 76.2673),
    "Kolkata": (22.5726, 88.3639),
    "Kollam": (8.8932, 76.6141),
    "Kota": (25.2138, 75.8648),
    "Kozhikode": (11.2588, 75.7804),
    "Khozikode": (11.2588, 75.7804),
    "Lucknow": (26.8467, 80.9462),
    "Ludhiana": (30.9010, 75.8573),
    "Madurai": (9.9252, 78.1198),
    "Malappuram": (11.0510, 76.0711),
    "Mallapuram": (11.0510, 76.0711),
    "Meerut": (28.9845, 77.7064),
    "Mumbai": (19.0760, 72.8777),
    "Nagpur": (21.1458, 79.0882),
    "Nashik": (19.9975, 73.7898),
    "Patna": (25.5941, 85.1376),
    "Pune": (18.5204, 73.8567),
    "Raipur": (21.2514, 81.6296),
    "Rajkot": (22.3039, 70.8022),
    "Ranchi": (23.3441, 85.3096),
    "Srinagar": (34.0837, 74.7973),
    "Surat": (21.1702, 72.8311),
    "Thiruvanthapuram": (8.5241, 76.9366),
    "Thiruvananthapuram": (8.5241, 76.9366),
    "Thrissur": (10.5276, 76.2144),
    "Tiruchirapalli": (10.7905, 78.7047),
    "Tiruchirappalli": (10.7905, 78.7047),
    "Vadodra": (22.3072, 73.1812),
    "Vadodara": (22.3072, 73.1812),
    "Varanasi": (25.3176, 82.9739),
    "Vijaywada city": (16.5062, 80.6480),
    "Vijayawada City": (16.5062, 80.6480),
    "Vizaq": (17.6868, 83.2185),
    "Vishakhapatnam": (17.6868, 83.2185),
}

# Standard paths
PROJECT_ROOT = Path(__file__).resolve().parents[4]
RAW_DATA_DIR = PROJECT_ROOT / "datasets" / "raw"
PROCESSED_DATA_DIR = PROJECT_ROOT / "datasets" / "processed"
REPORTS_DIR = PROJECT_ROOT / "datasets" / "reports"
