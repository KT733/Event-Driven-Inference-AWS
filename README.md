# Mushroom Batch Prediction – Event-Driven Inference with AWS Lambda & Docker

This project implements an end-to-end **event-driven batch prediction pipeline** using **AWS Lambda, S3, and Docker**.

When a CSV file is uploaded to the S3 bucket, a Lambda function is automatically triggered. It runs inside a Docker container, loads a trained ML model, performs predictions, and writes the results back to S3 in JSON format.

---

## Prerequisites

Before deploying or testing the project, make sure you have the following:

-  AWS CLI configured with appropriate credentials
-  Docker installed with `buildx` enabled
-  An Amazon ECR repository created for Lambda image hosting
-  An IAM role with the following permissions:
  - `s3:GetObject`, `s3:PutObject`
  - `logs:CreateLogGroup`, `logs:CreateLogStream`, `logs:PutLogEvents`
  - (Optional) `lambda:InvokeFunction` for manual testing

---

## Lambda Workflow

1. User uploads a CSV file to:  
   `s3://cloud-project-mlds/input/`

2. Lambda is triggered on the `ObjectCreated` event

3. Function logic:
   - Downloads the file from S3
   - Loads the pre-trained ML model (`joblib`)
   - Applies predictions using `scikit-learn`
   - Writes the output as a `.json` to:
     `s3://cloud-project-mlds/mushroom_pipeline/predictions/`

---

## Docker-Based Lambda Deployment

This project uses a custom Docker image based on the AWS Lambda Python 3.12 runtime.

### Build the Docker Image

```bash
docker buildx build --platform linux/amd64 -t mushroom-batch-predict:latest --load .
```

### Tag & Push to ECR

```bash
docker tag mushroom-batch-predict:latest 569943416158.dkr.ecr.us-east-1.amazonaws.com/mushroom-batch-predict:latest:latest

docker push 569943416158.dkr.ecr.us-east-1.amazonaws.com/mushroom-batch-predict:latest:latest
```

### Deploy Lambda Function

Go to AWS Lambda Console

Click Create Function → Choose Container image

Enter your ECR image URI

Set the function handler to:

```bash
lambda_batch_predict.handler
```

Under Configuration → Triggers, add an S3 trigger:

Bucket: cloud-project-mlds

Event type: All object create events

Prefix: input/

(Leave Suffix blank or .csv)

Confirm that the function role has write permissions for mushroom_pipeline/predictions/ to avoid recursion.
