import logging
import os
import boto3
import joblib
import pandas as pd
from io import StringIO
from botocore.exceptions import BotoCoreError, NoCredentialsError, ClientError
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

def load_data(aws_config) -> pd.DataFrame:
    logging.info("Loading preprocessed mushroom dataset from S3...")
    try:
        session = boto3.Session(
            aws_access_key_id=aws_config["access_key_id"],
            aws_secret_access_key=aws_config["secret_access_key"],
            region_name=aws_config["region"]
        )
        s3 = session.client('s3')
        key = f"{aws_config['prefix']}/cleaned_data.csv"
        obj = s3.get_object(Bucket=aws_config["bucket"], Key=key)
        data = obj['Body'].read().decode('utf-8')
        df = pd.read_csv(StringIO(data))
        logging.info("Dataset loaded successfully. Shape: %s", df.shape)
        return df
    except Exception as e:
        logging.error("Failed to load dataset from S3: %s", str(e))
        raise

def split_data(df, config):
    logging.info("Splitting data into train and test...")
    X = df.drop(config["target_column"], axis=1)
    y = df[config["target_column"]]
    return train_test_split(X, y, test_size=config["test_size"], random_state=config["random_state"])

def train_model(X_train, y_train, model_type: str, config):
    logging.info(f"Training model of type: {model_type}...")
    if model_type == "xgboost":
        model = XGBClassifier(**config["xgb"])
    elif model_type == "randomforest":
        model = RandomForestClassifier(**config["rf"])
    else:
        raise ValueError(f"Unsupported model type: {model_type}")
    
    model.fit(X_train, y_train)
    return model

def save_model_to_s3(model, aws_config, model_filename="model.pkl"):
    logging.info("Saving model to S3...")
    try:
        joblib.dump(model, model_filename)
        s3 = boto3.client(
            "s3", 
            aws_access_key_id=aws_config["access_key_id"], 
            aws_secret_access_key=aws_config["secret_access_key"], 
            region_name=aws_config["region"]
        )
        key = f"{aws_config['prefix']}/{model_filename}"
        s3.upload_file(model_filename, aws_config["bucket"], key)
        logging.info(f"Model uploaded to s3://{aws_config['bucket']}/{key}")
    except (BotoCoreError, NoCredentialsError, ClientError) as e:
        logging.error(f"S3 upload failed: {e}")
    finally:
        if os.path.exists(model_filename):
            os.remove(model_filename)