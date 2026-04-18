from typing import Dict, Any
from pathlib import Path
import pandas as pd
import yaml
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

def evaluate_performance(scores: pd.DataFrame, config: Dict[str, Any]) -> Dict[str, Any]:
    """Calculate various performance metrics for the model.

    Args:
        scores (pd.DataFrame): DataFrame containing true labels and predictions
        config (Dict[str, Any]): Configuration dictionary containing:
            - metrics: List of metrics to calculate
            - output_format: Formatting options for specific metrics

    Returns:
        Dict[str, Any]: Dictionary containing calculated metrics

    Raises:
        ValueError: If configuration is invalid or required columns are missing
        RuntimeError: If metric calculation fails
    """
    # Validate configuration
    required_config = ['metrics']
    missing_config = [key for key in required_config if key not in config]
    if missing_config:
        raise ValueError(f'Missing required configuration keys: {missing_config}')

    # Validate required columns in scores DataFrame
    required_columns = ['y_true', 'y_pred', 'y_pred_proba']
    missing_columns = [col for col in required_columns if col not in scores.columns]
    if missing_columns:
        raise ValueError(f'Missing required columns in scores DataFrame: {missing_columns}')

    try:
        metrics = {}
        for metric in config['metrics']:
            if metric == 'auc':
                metrics['auc'] = float(roc_auc_score(
                    scores['y_true'], scores['y_pred_proba']
                ))
            elif metric == 'accuracy':
                metrics['accuracy'] = float(accuracy_score(
                    scores['y_true'], scores['y_pred']
                ))
            elif metric == 'confusion_matrix':
                cm = confusion_matrix(scores['y_true'], scores['y_pred'])
                if 'output_format' in config and 'confusion_matrix' in config['output_format']:
                    fmt = config['output_format']['confusion_matrix']
                    metrics['confusion_matrix'] = {
                        'matrix': cm.tolist(),
                        'index': fmt.get('index', ['Actual negative', 'Actual positive']),
                        'columns': fmt.get('columns', ['Predicted negative', 'Predicted positive'])
                    }
                else:
                    metrics['confusion_matrix'] = cm.tolist()
            elif metric == 'classification_report':
                report = classification_report(
                    scores['y_true'], scores['y_pred'], output_dict=True
                )
                metrics['classification_report'] = report
            else:
                raise ValueError(f'Unknown metric requested: {metric}')
        return metrics
    except Exception as e:
        raise RuntimeError(f'Failed to calculate metrics: {str(e)}') from e


def save_metrics(metrics: Dict[str, Any], path: Path) -> None:
    """Save performance metrics to a YAML file.

    Args:
        metrics (Dict[str, Any]): Dictionary containing the metrics
        path (Path): Path where the metrics should be saved

    Raises:
        RuntimeError: If saving metrics fails
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'w') as f:
            yaml.dump(metrics, f, default_flow_style=False)
    except Exception as e:
        raise RuntimeError(f'Failed to save metrics to {path}: {str(e)}') from e
