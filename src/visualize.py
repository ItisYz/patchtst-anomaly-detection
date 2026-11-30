import matplotlib.pyplot as plt
import numpy as np

def plot_ts_anomaly(series_norm, errors, anomaly_pred_idx, save_path=None):
    plt.figure(figsize=(16, 6))
    plt.subplot(2,1,1)
    plt.plot(series_norm, label="Normalized Time Series")
    plt.scatter(anomaly_pred_idx, series_norm[anomaly_pred_idx], c="red", s=20, label="Detected Anomaly")
    plt.title("Time Series & Anomaly Points")
    plt.legend()
    plt.grid(alpha=0.3)

    plt.subplot(2,1,2)
    plt.plot(errors, label="Reconstruction Error")
    plt.title("Reconstruction Error")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300)
    plt.show()
