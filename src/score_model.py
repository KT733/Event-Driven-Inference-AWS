from typing import Dict, Any, Tuple
from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
def score_model(x_test, y_test, model, 
               config: Dict[str, Any]) -> pd.DataFrame:
    """Generate predictions and probabilities for the test data.

    Args:
        test_data (Tuple[pd.DataFrame, pd.Series]): Test data (x_test, y_test)
        model (RandomForestClassifier): Trained model to use for predictions
        config (Dict[str, Any]): Configuration dictionary containing:
            - probability_column: Name for the probability column
            - label_column: Name for the true label column

    Returns:
        pd.DataFrame: DataFrame containing true labels and predictions

    Raises:
        ValueError: If configuration is invalid or data is malformed
        RuntimeError: If scoring fails
    """
    # Validate configuration
    required_config = ['probability_column', 'label_column']
    missing_config = [key for key in required_config if key not in config]
    if missing_config:
        raise ValueError(f'Missing required configuration keys: {missing_config}')
    try:
        # Generate predictions and probabilities
        y_pred = model.predict(x_test)
        y_pred_proba = model.predict_proba(x_test)[:, 1]  # Probability of positive class
        # Create results DataFrame
        results = pd.DataFrame({
            config['label_column']: y_test,
            'y_pred': y_pred,
            config['probability_column']: y_pred_proba
        })
        return results
    except Exception as e:
        raise RuntimeError(f'Model scoring failed: {str(e)}') from e 
def save_scores(scores: pd.DataFrame, path: Path) -> None:
    """Save model scores to a CSV file.

    Args:
        scores (pd.DataFrame): DataFrame containing the scores
        path (Path): Path where the scores should be saved

    Raises:
        RuntimeError: If saving scores fails
    """
    try:
        # Create parent directory if it doesn't exist
        path.parent.mkdir(parents=True, exist_ok=True)
        # Save scores to CSV
        scores.to_csv(path, index=False)
    except Exception as e:
        raise RuntimeError(f'Failed to save scores to {path}: {str(e)}') from e 