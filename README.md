# IoT Network Intrusion Detection Pipeline

This repository contains a lightweight intrusion detection system (IDS) pipeline for IoT network traffic, using binary classification for anomaly detection and multi-class classification for attack type prediction.

## Contents

- `ids_pipeline.py` - Main training pipeline:
  - Loads and cleans the IoT Network Intrusion Dataset
  - Removes identifier columns
  - Prepares binary and multi-class labels
  - Selects the top 20 features using a Random Forest
  - Trains a binary Random Forest model for anomaly detection
  - Trains an XGBoost model for multi-class attack classification
  - Saves trained models and scalers to `models/`
  - Writes result plots to `outputs/`

- `kfold_test.py` - Cross-validation evaluation script:
  - Runs 5-fold stratified cross validation for the binary and multi-class stages
  - Reports accuracy and weighted F1 scores for each fold

- `test_accuracy.py` - Model validation and exploratory accuracy script:
  - Tests Random Forest and XGBoost model performance on a train/test split
  - Uses a predefined subset of features for faster testing

- `IoT Network Intrusion Dataset.csv` - Dataset used by the scripts.
- `models/` - Directory for serialized model and scaler artifacts.
- `outputs/` - Directory for output plots and evaluation artifacts.

## Requirements

- Python 3.8+ (recommended)
- `pandas`
- `numpy`
- `scikit-learn`
- `xgboost`
- `matplotlib`
- `seaborn`
- `joblib`

Install requirements with pip:

```bash
pip install pandas numpy scikit-learn xgboost matplotlib seaborn joblib
```

## Usage

1. Place the dataset in the repository root or update the path in the scripts.

2. Run the main pipeline:

```bash
python ids_pipeline.py
```

3. Run cross-validation evaluation:

```bash
python kfold_test.py
```

4. Run the simpler accuracy test script:

```bash
python test_accuracy.py
```

## Output

- `models/stage1_rf_binary.joblib` - Trained binary Random Forest model
- `models/stage2_xgb_multi.joblib` - Trained multi-class XGBoost model
- `models/scaler_binary.joblib` - Scaler for binary stage features
- `models/scaler_multi.joblib` - Scaler for multi-class stage features
- `outputs/feature_importance.png` - Top 20 feature importance plot
- `outputs/stage1_results.png` - Binary classification results
- `outputs/stage2_results.png` - Multi-class classification results

## Notes

- The scripts currently use an absolute dataset path defined in the source files. Update `DATASET_PATH` if your dataset is stored elsewhere.
- `ids_pipeline.py` trains the full workflow and saves artifacts for later inference.
- `kfold_test.py` is useful for understanding model stability and generalization.

## License

This repository does not include an explicit license file. Add one if you plan to share or publish the code.
