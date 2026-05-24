# Wearable Health Anomaly Detection using LSTM Autoencoders

A deep learning-based anomaly detection system for wearable physiological data. This project leverages LSTM Autoencoders to learn healthy resting heart rate (RHR) patterns and detect anomalous physiological behavior through reconstruction error analysis.

## Overview

Wearable devices continuously generate physiological signals that can provide insights into an individual's health status. This project focuses on personalized anomaly detection by modeling temporal patterns in resting heart rate data and identifying sustained deviations from learned healthy behavior.

The pipeline includes robust preprocessing, sequence modeling, anomaly scoring, and adaptive statistical thresholding to detect abnormal physiological trends in longitudinal time-series data.

## Features

- Time-series anomaly detection using LSTM Autoencoders
- Resting Heart Rate (RHR) extraction and preprocessing
- Missing value handling and interpolation
- Robust median and MAD-based normalization
- Sliding-window sequence generation
- Reconstruction-error based anomaly scoring
- Adaptive thresholding using μ + kσ
- Temporal smoothing and alarm generation
- Personalized physiological monitoring

## Tech Stack

- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Matplotlib
- Scikit-learn

## Methodology

1. Preprocess wearable sensor data and extract resting heart rate measurements.
2. Apply robust normalization to reduce the impact of outliers.
3. Generate fixed-length temporal sequences using sliding windows.
4. Train an LSTM Autoencoder on healthy baseline data.
5. Reconstruct input sequences and compute reconstruction errors.
6. Smooth anomaly scores over time.
7. Detect anomalies using adaptive statistical thresholding.

## Model Architecture

- Encoder: Stacked LSTM layers with dropout regularization
- Bottleneck: Dense latent representation layer
- Decoder: RepeatVector followed by stacked LSTM layers
- Output Layer: TimeDistributed Dense layer
- Loss Function: Huber Loss
- Optimizer: Adam

## Anomaly Detection Strategy

The model learns normal physiological behavior from baseline data. During monitoring, deviations from learned patterns result in higher reconstruction errors.

Adaptive thresholds are computed as:

Threshold = μ + kσ

where:

- μ = Mean healthy reconstruction error
- σ = Standard deviation of healthy reconstruction error
- k = Sensitivity factor

Sustained threshold violations are flagged as potential anomalies.

## Future Improvements

- Multivariate physiological signal modeling
- Integration of activity and motion data
- Real-time anomaly monitoring
- Interactive dashboard deployment
- Explainable anomaly detection techniques

## Author

**Aishwary Vansh**
