import mlflow

# Set experiment name
mlflow.set_experiment("SupplySense-AI")

# Start an MLflow run
with mlflow.start_run():

    # Log model parameters
    mlflow.log_param("model_type", "RandomForestRegressor")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", 15)

    # Log evaluation metrics
    mlflow.log_metric("MAE", 10.8863)
    mlflow.log_metric("RMSE", 16.2990)

    print("MLflow tracking completed successfully!")
    print("Experiment: SupplySense-AI")