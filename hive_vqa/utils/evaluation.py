from tqdm import tqdm
import numpy as np

from scipy.stats import spearmanr, pearsonr, kendalltau
from scipy.optimize import curve_fit
from sklearn.metrics import mean_squared_error


def model(x, beta_1, beta_2, beta_3, beta_4):
    """Logistic function for reducing outliers in the model predictions.
    This function is suggested by the Video Quality Experts Group (VQEG).
    Ref: Tutorial: Objective perceptual assessment of video quality:
    Full reference television.

    Args:
        x (float): the model prediction score x_i. E.g. a vmaf score.
        beta_1 (float): Regression parameter 1 -> max(y_i).
        beta_2 (float): Regression parameter 2 -> min(y_i).
        beta_3 (float): Regression parameter 3 -> mean(x).
        beta_4 (_type_): Regression parameter 4 -> 1.0.

    Returns:
        float: regressed value.
    """
    return beta_2 + (beta_1 - beta_2) / (1 + np.exp(-(x - beta_3) / np.abs(beta_4)))


def get_fitted_data(x, y):
    """Calculate regression parameters and return fitted VQA
     model scores.

    Args:
        x (np.ndarray): VQA model scores for each video sequence. 
            Shape -> (N_vqa_models, N_video_sequences).
        y (np.ndarray): Subjective DMOS scores for each video sequence.
            Shape -> (N_video_sequences,).

    Returns:
        np.ndarray: Fitted VQA model scores.
    """
    beta_1 = max(y)
    beta_2 = min(y)
    beta_3 = np.mean(x)
    beta_4 = 1.

    initial_guess = [beta_1, beta_2, beta_3, beta_4]

    params, covariance = curve_fit(model, x, y, p0=initial_guess, maxfev=20000)

    # Extract fitted parameters a and b
    beta_1, beta_2, beta_3, beta_4 = params

    # Calculate fitted data (y-fitted) using the optimized parameters
    return model(x, beta_1, beta_2, beta_3, beta_4)


def calculate_metrics(y_pred, y_true):
    y_pred_fitted = get_fitted_data(y_pred, y_true)

    srocc, _ = spearmanr(y_pred, y_true)
    krocc, _ = kendalltau(y_pred, y_true)

    plcc, _ = pearsonr(y_pred_fitted, y_true)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred_fitted))
    
    return {
        "srocc": srocc,
        "plcc": plcc,
        "krocc": krocc,
        "rmse": rmse
    }


def update_best_metrics(best_metrics, current_metrics):
    """
    Updates the best_metrics dict and returns True if SROCC improved.
    """
    is_best = False
    current_srocc = current_metrics.get('srocc', -1.0)
    best_srocc = best_metrics.get('srocc', -1.0)

    # Check if this is the best SROCC we've seen
    if current_srocc > best_srocc:
        is_best = True
        # Update all best values for logging/reference
        for key, value in current_metrics.items():
            best_metrics[key] = value
            
    return best_metrics, is_best


def print_metrics(metrics):
    for key, value in metrics.items():
        # Using :.3f rounds the float to 3 decimal places
        tqdm.write(f"{key}: {value:.3f}")