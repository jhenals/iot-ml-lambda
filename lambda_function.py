import json
import os
import boto3
from influxdb_client import InfluxDBClient, Point
from influxdb_client.client.write_api import SYNCHRONOUS
import time
from weather_ml import run_cloud_ml_model  # Import your helper

# --- Initialization ---
INFLUXDB_URL = os.environ.get('INFLUXDB_URL')
INFLUXDB_TOKEN = os.environ.get('INFLUXDB_TOKEN')
INFLUXDB_ORG = os.environ.get('INFLUXDB_ORG')
INFLUXDB_BUCKET = os.environ.get('INFLUXDB_BUCKET')
INFLUXDB_MEASUREMENT = os.environ.get('INFLUXDB_MEASUREMENT')

client = None
write_api = None
cloudwatch = boto3.client("cloudwatch")


def get_write_api():
    global client, write_api
    if write_api is None:
        client = InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG)
        write_api = client.write_api(write_options=SYNCHRONOUS)
    return write_api

def safe_float(value, default=0.0):
    try:
        if value is None:
            return default
        return float(value)
    except Exception:
        return default

def safe_str(value, default=""):
    if value is None:
        return default
    return str(value)

def normalize_noise_condition(value):
    """
    Handles:
    "62"
    ["Noticeable / Still Comfortable"]
    None
    """
    if isinstance(value, list):
        return safe_str(value[0]) if value else ""
    return safe_str(value)

def flatten_ditto_payload(event):
    """
    Converts Ditto-style telemetry payload into the old flat structure.

    Input:
    {
      "thingId": "smartpark:GSP-EG5120-02",
      "attributes": {...},
      "features": {
        "sensors": {
          "properties": {...},
          "desiredProperties": {...}
        },
        "motion": {
          "properties": {...}
        },
        "gateway": {
          "properties": {...}
        }
      }
    }

    Output:
    {
      "thingId": "...",
      "device_id": "...",
      "temperature": ...,
      "sampling_rate_s": ...,
      ...
    }
    """

    # If AWS IoT Rule or another service wraps the MQTT payload as a string
    if isinstance(event, str):
        event = json.loads(event)

    # If the event comes from API Gateway style body
    if isinstance(event, dict) and isinstance(event.get("body"), str):
        try:
            event = json.loads(event["body"])
        except Exception:
            pass

    # If the event is already flat, keep compatibility
    if "features" not in event:
        return event

    attributes = event.get("attributes", {}) or {}
    features = event.get("features", {}) or {}

    sensors = features.get("sensors", {}) or {}
    motion = features.get("motion", {}) or {}
    gateway = features.get("gateway", {}) or {}

    sensor_properties = sensors.get("properties", {}) or {}
    desired_properties = sensors.get("desiredProperties", {}) or {}
    motion_properties = motion.get("properties", {}) or {}
    gateway_properties = gateway.get("properties", {}) or {}

    flat = {}

    # Thing identity
    flat["thingId"] = event.get("thingId", "")
    flat["device_id"] = attributes.get("device_id", "")

    # Attributes / static data
    flat["latitude"] = attributes.get("latitude")
    flat["longitude"] = attributes.get("longitude")
    flat["GPS_status"] = attributes.get("GPS_status", "")

    # Environmental sensors
    flat.update(sensor_properties)

    # Desired/applied control values
    # In your current payload, sampling_rate_s is here.
    flat["sampling_rate_s"] = desired_properties.get(
        "sampling_rate_s",
        sensor_properties.get("sampling_rate_s", 0)
    )
    flat["alert_active"] = desired_properties.get("alert_active", False)
    flat["alert_threshold_temp"] = desired_properties.get("alert_threshold_temp", 0)

    # Motion
    flat.update(motion_properties)

    # Gateway diagnostics
    flat.update(gateway_properties)

    return flat

def flatten_ditto_payload_dyn(event):
    """
    Dynamically flattens the Ditto structure to ensure any newly added 
    fields (like cloud predictions) are automatically included.
    """
    if isinstance(event, str):
        event = json.loads(event)
    
    if isinstance(event, dict) and isinstance(event.get("body"), str):
        try:
            event = json.loads(event["body"])
        except Exception:
            pass

    # If the event is already flat, return it
    if "features" not in event:
        return event

    flat = {}

    # 1. Capture top-level identities and attributes
    flat["thingId"] = event.get("thingId", "")
    attributes = event.get("attributes", {}) or {}
    flat.update(attributes)

    # 2. Dynamically extract all properties from features
    # This automatically picks up weather_prediction, prediction_confidence, etc.
    features = event.get("features", {}) or {}
    for feature_name, feature_data in features.items():
        # Add 'properties' if they exist
        if isinstance(feature_data, dict) and "properties" in feature_data:
            flat.update(feature_data["properties"])
        
        # Add 'desiredProperties' (specifically for sensors)
        if feature_name == "sensors" and "desiredProperties" in feature_data:
            flat.update(feature_data["desiredProperties"])

    return flat

def get_cloudwatch_client():
    region = os.environ.get('AWS_REGION', 'us-east-1')
    return boto3.client('cloudwatch', region_name=region)


def publish_metrics(data):
    """
    Publish selected fields to CloudWatch custom metrics.
    """

    device_id = safe_str(data.get("device_id", "unknown"))

    metrics = [
        {
            "MetricName": "Temperature",
            "Value": safe_float(data.get("temperature")),
            "Unit": "None",
            "Dimensions": [{"Name": "DeviceId", "Value": device_id}]
        },
        {
            "MetricName": "Humidity",
            "Value": safe_float(data.get("humidity")),
            "Unit": "Percent",
            "Dimensions": [{"Name": "DeviceId", "Value": device_id}]
        },
        {
            "MetricName": "Pressure",
            "Value": safe_float(data.get("pressure")),
            "Unit": "None",
            "Dimensions": [{"Name": "DeviceId", "Value": device_id}]
        },
        {
            "MetricName": "CPUTemperature",
            "Value": safe_float(data.get("EG5120_CPU_Temprature")),
            "Unit": "None",
            "Dimensions": [{"Name": "DeviceId", "Value": device_id}]
        },
        {
            "MetricName": "FreeRAM",
            "Value": safe_float(data.get("EG5120_RAM_free_mb")),
            "Unit": "Megabytes",
            "Dimensions": [{"Name": "DeviceId", "Value": device_id}]
        },
        {
            "MetricName": "PredictionConfidence",
            "Value": safe_float(data.get("prediction_confidence")),
            "Unit": "None",
            "Dimensions": [{"Name": "DeviceId", "Value": device_id}]
        },
        {
            "MetricName": "SamplingRate",
            "Value": safe_float(data.get("sampling_rate_s")),
            "Unit": "Seconds",
            "Dimensions": [{"Name": "DeviceId", "Value": device_id}]
        }
    ]

    cloudwatch.put_metric_data(
        Namespace="IoT/Sensors",
        MetricData=metrics
    )



def lambda_handler(event, context):

    print("Received raw event:")
    print(json.dumps(event, indent=2))

    # 1. Safely access the nested path where the edge prediction resides
    # Path: features -> sensors -> properties -> weather_prediction
    
    sensors_props = event.get("features", {}).get("sensors", {}).get("properties", {})
    edge_prediction = sensors_props.get("weather_prediction")

    # 2. UPDATED OFFLOADING MECHANISM
    # Only run cloud inference if the edge hasn't provided a prediction
    if not edge_prediction:
        print("Edge prediction missing. Running cloud inference...")
        try:
            start_time = time.perf_counter()
            pred, conf = run_cloud_ml_model(event)
            end_time = time.perf_counter()

            # Update the original event object so the downstream logic sees it
            sensors_props["weather_prediction"] = pred
            sensors_props["prediction_confidence"] = conf
            sensors_props["prediction_time"] = round(end_time - start_time, 4)
        except Exception as e:
            print(f"Cloud ML inference error: {e}")
    else:
        print(f"Edge prediction detected ({edge_prediction}). Skipping Cloud ML.")

    # 3. Proceed to flatten and write to databases
    data = flatten_ditto_payload_dyn(event)

    print("Flattened telemetry data:")
    print(json.dumps(data, indent=2))


    # Publish to CloudWatch
    try:
        publish_metrics(data)
        print("CloudWatch metrics published")
    except Exception as e:
        print(f"CloudWatch error: {e}")


    # Handle noise field (can be array or string)
    noise_condition = normalize_noise_condition(data.get("noise_condition", ""))

    point = Point(INFLUXDB_MEASUREMENT).tag("device_id", safe_str(data.get("device_id", "unknown")))

    # Dynamically add all other fields
    for key, value in data.items():
        # Skip the identity/tag fields we already added
        if key in ["thingId", "device_id"]:
            continue
    
        # InfluxDB fields need a specific type (float, int, str, etc.)
        # We can use your safe functions to determine how to store the data
        if isinstance(value, (int, float)):
            point.field(key, float(value))
        else:
            point.field(key, safe_str(value))

    try:
        api = get_write_api()
        api.write(
            bucket=INFLUXDB_BUCKET,
            org=INFLUXDB_ORG,
            record=point
        )        
        print("Data written successfully to InfluxDB")
        
        return {
            "statusCode": 200,
            "body": json.dumps({
                "message": "Success",
                "device_id": data.get("device_id"),
                "thingId": data.get("thingId"),
                "sampling_rate_s": data.get("sampling_rate_s")
            })
        }


    except Exception as e:
        print(f"InfluxDB error: {e}")

        return {
            "statusCode": 500,
            "body": json.dumps({
                "message": "InfluxDB write failed",
                "error": str(e)
            })
        }