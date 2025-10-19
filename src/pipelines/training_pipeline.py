from prefect import flow, task
import pandas as pd
import mlflow
import os
from dotenv import load_dotenv
import logging
from src.data.make_dataset import make_dataset
from src.features.build_features import build_features, train_test_split_data
from src.models.train_model import train_model, evaluate_model, log_model

log_format= '%(asctime)s - %(levelname)s - %(name)s - %(message)s'
logging.basicConfig(format=log_format, level=logging.INFO)

load_dotenv()

@task(name= "Load dataset", retries=2)
def load_dataset_task()-> pd.DataFrame:
    dataset= 'SBAnational.csv'
    file_path= 'data/raw/'

    return make_dataset(dataset=dataset, target_path=file_path)

@task(name= 'Preprocess Data')
def preprocess_data_task(df: pd.DataFrame):
    return build_features(df)

@task(name= 'Split Data')
def split_dataset_task(df: pd.DataFrame):
    train, test= train_test_split_data(df)
    return train, test

@task(name='Train Model')
def train_model_task(train: pd.DataFrame):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    return train_model(train)

@task(name='Evaluate model')
def evaluate_model_task(model, test: pd.DataFrame):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    accuracy, metrics= evaluate_model(test, model)
    return metrics

@task(name='Log model to mlflow')
def log_model_task(model, metrics: dict):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000"))
    model_name= os.getenv("MODEL_NAME", 'sba_classifier')
    return log_model(model, metrics, model_name)

@flow(name= 'SBA Training Pipeline', log_prints= True)
def training_pipeline():
    logging.info("Starting Classification Pipeline")

    df= load_dataset_task()

    clean_df= preprocess_data_task(df)

    train, test= split_dataset_task(clean_df)

    model= train_model_task(train)

    metrics= evaluate_model_task(model, test)

    run_id= log_model_task(model, metrics)

    logging.info(f'Pipeline completed, MLFLOW run id: {run_id}')
    logging.info(f'Model metrics: {metrics}')

    return run_id





