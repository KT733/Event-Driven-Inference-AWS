import boto3
from pathlib import Path

def create_s3_client(aws_config):
    return boto3.client(
        "s3",
        aws_access_key_id=aws_config["access_key_id"],
        aws_secret_access_key=aws_config["secret_access_key"],
        region_name=aws_config["region"]
    )

def upload_file_to_s3(local_path: Path, bucket: str, key: str, s3_client):
    try:
        s3_client.upload_file(str(local_path), bucket, key)
        print(f"✅ Uploaded {local_path} to s3://{bucket}/{key}")
    except Exception as e:
        print(f"❌ Upload failed for {local_path}: {e}")

