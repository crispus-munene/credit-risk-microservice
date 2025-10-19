import pandas as pd
from xgboost import XGBClassifier
from sklearn.compose import ColumnTransformer
from category_encoders import TargetEncoder
from sklearn.pipeline import Pipeline
import logging
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_recall_fscore_support, roc_auc_score, roc_curve, confusion_matrix, accuracy_score
import mlflow
from typing import Tuple
from mlflow import MlflowClient

log_format= '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
logging.basicConfig(format=log_format, level=logging.INFO)

def train_model(train: pd.DataFrame)-> Pipeline:
    logging.info('Training Model')

    X_train= train.loc[:, train.columns != 'charged_off']
    y_train= train['charged_off']

    categorical_columns= X_train.select_dtypes('object').columns.tolist()

    preprocessor= ColumnTransformer(transformers=[
        ('cat', TargetEncoder(cols=categorical_columns), categorical_columns)
    ], remainder='passthrough')

    params= {
        "subsample":0.8,
        "scale_pos_weight":1, 
        "reg_lambda":1.0, 
        "reg_alpha":0.1, 
        "n_estimators":600, 
        "min_child_weight":3, 
        "max_depth":7, 
        "learning_rate":0.1, 
        "gamma":0, 
        "colsample_bytree":1.0
    }

    model= Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('model', XGBClassifier(**params))
    ])
    model.fit(X_train, y_train)
    logging.info('Model trained')

    return model

def evaluate_model(test: pd.DataFrame, model: Pipeline)-> Tuple:
    X_test= test.loc[:, test.columns != 'charged_off']
    y_test= test['charged_off']

    logging.info('Evaluating Model')

    y_pred= model.predict(X_test)
    accuracy= accuracy_score(y_test, y_pred)

    precision, recall, f1, _= precision_recall_fscore_support(
        y_test, y_pred, average='weighted'
    )

    metrics= {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1
    }
    logging.info(f'Model metrics: {metrics}')

    return accuracy, metrics

def log_model(model: Pipeline, metrics: dict, model_name= "sba_classifier")-> str:
    logging.info("Logging model to mlflow:")
    mlflow.set_experiment('sba-credit-risk-experiment')

    with mlflow.start_run() as run:
        for metric_name, metric_value in metrics.items():
            mlflow.log_metric(metric_name, metric_value)

        mlflow.sklearn.log_model(model, "model", registered_model_name=model_name)

        logging.info(f'Model registered with run_id: {run.info.run_id}')

        return run.info.run_id