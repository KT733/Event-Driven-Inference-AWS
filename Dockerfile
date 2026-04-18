# Use Lambda base image with Python 3.12 for compatibility
FROM --platform=linux/amd64 public.ecr.aws/lambda/python:3.12

WORKDIR /var/task

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy training and Lambda code
COPY src/ ./src/
COPY pipeline.py .
COPY config.yaml .

COPY src/lambda_batch_predict.py .

# Train the model at build time
RUN python3 pipeline.py

# Set entry point for Lambda
CMD ["lambda_batch_predict.handler"]
