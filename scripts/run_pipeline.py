import os
from dotenv import load_dotenv
from src.pipelines.training_pipeline import training_pipeline

load_dotenv()

if __name__ == "__main__":
    # Set MLflow tracking URI
    os.environ["MLFLOW_TRACKING_URI"] = os.getenv(
        "MLFLOW_TRACKING_URI",
        "http://localhost:5000"
    )
    
    print("Starting Prefect training pipeline...")
    run_id = training_pipeline()
    print(f"\n✅ Pipeline completed successfully!")
    print(f"MLflow Run ID: {run_id}")
    print(f"\nNext steps:")
    print(f"1. View experiment in MLflow UI: http://localhost:5000")
    print(f"2. Promote model to Production stage")
    print(f"3. Start inference API: docker-compose up -d inference-api")