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

def get_write_api():
    global client, write_api
    if write_api is None:
        client = InfluxDBClient(url=INFLUXDB_URL, token=INFLUXDB_TOKEN, org=INFLUXDB_ORG)
        write_api = client.write_api(write_options=SYNCHRONOUS)
    return write_api

def get_cloudwatch_client():
    region = os.environ.get('AWS_REGION', 'us-east-1')
    return boto3.client('cloudwatch', region_name=region)

def publish_metrics(event):
    """Publish sensor data as CloudWatch custom metrics"""
    device_id = str(event.get("device_id", 101))
    cloudwatch = get_cloudwatch_client()
    
    metrics = [
        {
            'MetricName': 'Temperature',
            'Value': float(event.get("temperature", 0)),
            'Unit': 'None',
            'Dimensions': [{'Name': 'DeviceId', 'Value': device_id}]
        },
        {
            'MetricName': 'Humidity',
            'Value': float(event.get("humidity", 0)),
            'Unit': 'Percent',
            'Dimensions': [{'Name': 'DeviceId', 'Value': device_id}]
        },
        {
            'MetricName': 'Pressure',
            'Value': float(event.get("pressure", 0)),
            'Unit': 'None',
            'Dimensions': [{'Name': 'DeviceId', 'Value': device_id}]
        },
        {
            'MetricName': 'CPUTemperature',
            'Value': float(event.get("EG5120_CPU_Temprature", 0)),
            'Unit': 'None',
            'Dimensions': [{'Name': 'DeviceId', 'Value': device_id}]
        },
        {
            'MetricName': 'FreeRAM',
            'Value': float(event.get("EG5120_RAM_free_mb", 0)),
            'Unit': 'Megabytes',
            'Dimensions': [{'Name': 'DeviceId', 'Value': device_id}]
        },
        {
            'MetricName': 'PredictionConfidence',
            'Value': float(event.get("prediction_confidence", 0)),
            'Unit': 'None',
            'Dimensions': [{'Name': 'DeviceId', 'Value': device_id}]
        }
    ]
    
    cloudwatch.put_metric_data(
        Namespace='IoT/Sensors',
        MetricData=metrics
    )


def lambda_handler(event, context):
    cloudwatch = boto3.client('cloudwatch')

    print("Received event:", event)

    # --- OFFLOADING MECHANISM ---
    # Only run cloud inference if the edge hasn't already provided a prediction
    if not event.get("weather_prediction"):
        print("Edge prediction missing. Running cloud inference...")
        try:
            start_time = time.perf_counter()
            pred, conf = run_cloud_ml_model(event)
            end_time = time.perf_counter()

            event["weather_prediction"] = pred
            event["prediction_confidence"] = conf
            event["prediction_time"] = round(end_time - start_time, 4) # Tracking cloud inference time
        except Exception as e:
            print(f"Cloud ML inference error: {e}")
    else:
        print("Edge prediction detected. Skipping Cloud ML.")
    # ----------------------------

    # Publish to CloudWatch
    try:
        publish_metrics(event)
    except Exception as e:
        print(f"CloudWatch error: {e}")
    

    # Handle noise field (can be array or string)
    noise_value = event.get("noise", "")
    if isinstance(noise_value, list):
        noise_value = noise_value[0] if noise_value else ""
    
    point = (
        Point(INFLUXDB_MEASUREMENT)
        # Tags (for indexing/filtering)
        .field("device_id", str(event.get("device_id", 101)))
        .field("GPS_status", str(event.get("GPS_status", "")))
        .field("EG5120_CPU_status", str(event.get("EG5120_CPU_status", "")))
        .field("weather_prediction", str(event.get("weather_prediction", "")))
        .field("noise", float(event.get("noise",0)))
        .field("noise_condition", str(noise_value))
        # Location fields
        .field("latitude", float(event.get("latitude", 0)))
        .field("longitude", float(event.get("longitude", 0)))
        
        # Device health fields
        .field("EG5120_CPU_Temprature", float(event.get("EG5120_CPU_Temprature", 0)))
        .field("EG5120_Storage_total", str(event.get("EG5120_Storage_total", "")))
        .field("EG5120_Storage_free", str(event.get("EG5120_Storage_free", "")))
        .field("EG5120_RAM_total_mb", float(event.get("EG5120_RAM_total_mb", 0)))
        .field("EG5120_RAM_free_mb", float(event.get("EG5120_RAM_free_mb", 0)))
        
        # Environmental sensor fields
        .field("temperature", float(event.get("temperature", 0)))
        .field("humidity", float(event.get("humidity", 0)))
        .field("light", float(event.get("light", 0)))
        .field("pressure", float(event.get("pressure", 0)))
        .field("tof", float(event.get("tof", 0)))
        .field("angle", float(event.get("angle", 0)))
        
        # Accelerometer fields
        .field("accX", float(event.get("accX", 0)))
        .field("accY", float(event.get("accY", 0)))
        .field("accZ", float(event.get("accZ", 0)))
        
        # Vibration fields
        .field("vibrAccX", float(event.get("vibrAccX", 0)))
        .field("vibrAccY", float(event.get("vibrAccY", 0)))
        .field("vibrAccZ", float(event.get("vibrAccZ", 0)))
        
        # ML prediction fields
        .field("prediction_confidence", float(event.get("prediction_confidence", 0)))
        .field("prediction_time", float(event.get("prediction_time", 0)))
    )
    
    try:
        api = get_write_api()
        api.write(bucket=INFLUXDB_BUCKET, org=INFLUXDB_ORG, record=point)
        print("Data written successfully to InfluxDB")
        return {'statusCode': 200, 'body': json.dumps('Success')}
    except Exception as e:
        print(f"InfluxDB error: {e}")
        return {'statusCode': 500, 'body': json.dumps(f'Error: {str(e)}')}
