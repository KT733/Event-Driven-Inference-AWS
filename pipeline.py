import argparse
import datetime
import logging.config
from pathlib import Path
import yaml

import src.clean_data as cd
import src.eda as eda
import src.upload_cleaned_data as s3u
import src.train_model as tm
import src.score_model as sm
import src.evaluate_performance as ep

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("mushroom_pipeline")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run full mushroom ML pipeline")
    parser.add_argument(
        "--config", default="config.yaml", help="Path to configuration file"
    )
    args = parser.parse_args()

    # Load configuration file
    with open(args.config, "r") as f:
        try:
            config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            logger.error("Error loading configuration file: %s", e)
            raise
        else:
            logger.info("Configuration loaded from %s", args.config)

    run_config = config.get("run_config", {})

    # Set up output directory for saving artifacts
    now = int(datetime.datetime.now().timestamp())
    artifacts = Path(run_config.get("output", "runs")) / str(now)
    artifacts.mkdir(parents=True, exist_ok=True)

    # Save config for traceability
    with (artifacts / "config.yaml").open("w") as f:
        yaml.dump(config, f)

    # === Step 1: Clean Data ===
    logger.info("Cleaning data...")
    df_cleaned = cd.load_and_clean_data()
    cd.save_cleaned_data(df_cleaned, path=artifacts / "cleaned_data.csv")

    # === Step 2: Run EDA ===
    logger.info("Running EDA...")
    eda.run_eda(df_cleaned, output_dir=artifacts / "eda")

    # === Step 3: Upload artifacts to S3 ===
    logger.info("Uploading artifacts to S3...")
    s3u.upload_file_to_s3(
        artifacts / "cleaned_data.csv",
        config["aws"]["bucket"],
        f"{config['aws']['prefix']}/cleaned_data.csv",
        s3u.create_s3_client(config["aws"])
    )

    for eda_plot in (artifacts / "eda").rglob("*.png"):
        s3u.upload_file_to_s3(
            eda_plot,
            config["aws"]["bucket"],
            f"{config['aws']['prefix']}/eda/{eda_plot.name}",
            s3u.create_s3_client(config["aws"])
        )

    # === Step 4: Train and Save Models ===
    logger.info("Starting model training...")
    train_config = config["train_config"]
    score_config = config["score_model"]
    model_types = config["train_config"]["model_types"]
    aws_config = config["aws"]

    x_train, x_test, y_train, y_test = tm.split_data(df_cleaned, train_config)

    for model_type in model_types:
        logger.info(f"Training {model_type.upper()} model...")
        model = tm.train_model(x_train, y_train, model_type=model_type, config=train_config)

        model_filename = f"{model_type}_model.pkl"
        local_model_path = artifacts / model_filename

        tm.save_model_to_s3(model, aws_config, model_filename=str(local_model_path))

        # === Step 5: Score model ===
        logger.info(f"Scoring {model_type.upper()} model...")
        scores = sm.score_model(x_test, y_test, model, config=score_config)  

        scores_filename = artifacts / f"{model_type}_scores.csv"
        sm.save_scores(scores, scores_filename)

        # === Step 6: Evaluate metrics ===
        logger.info(f"Evaluating {model_type.upper()} model...")
        metrics = ep.evaluate_performance(scores, config["evaluate_performance"])

        metrics_filename = artifacts / f"{model_type}_metrics.yaml"
        ep.save_metrics(metrics, metrics_filename)
logger.info("Pipeline complete...")