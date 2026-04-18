import json
import boto3
import joblib
import pandas as pd
import os
import io

s3 = boto3.client('s3')

MODEL_BUCKET = "cloud-project-mlds"
MODEL_KEY = "mushroom_pipeline/runs/1748045690/randomforest_model.pkl"
LOCAL_MODEL_PATH = "/tmp/model.joblib"

def load_model():
    if not os.path.exists(LOCAL_MODEL_PATH):
        s3.download_file(MODEL_BUCKET, MODEL_KEY, LOCAL_MODEL_PATH)
    return joblib.load(LOCAL_MODEL_PATH)

def handler(event, context):
    # Extract file info
    record = event['Records'][0]
    input_bucket = record['s3']['bucket']['name']
    input_key = record['s3']['object']['key']
    
    print(f"Triggered by s3://{input_bucket}/{input_key}")
    
    input_path = "/tmp/input.csv"
    output_path = "/tmp/predictions.json"
    
    # Download input CSV from S3
    s3.download_file(input_bucket, input_key, input_path)
    df = pd.read_csv(input_path)
    
    # Load model and run predictions
    model = load_model()
    preds = model.predict(df)
    
    # Save output
    with open(output_path, "w") as f:
        json.dump(preds.tolist(), f)
    
    # Upload predictions to S3
    base = os.path.basename(input_key).split('.')[0]
    output_key = f"mushroom_pipeline/predictions/{base}_pred.json"
    s3.upload_file(output_path, input_bucket, output_key)
    
    return {
        'statusCode': 200,
        'body': f"Predictions saved to {output_key}"
    }
