import mlflow
import pandas as pd
import numpy as np
from typing import Union, List
import logging

log_format= '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
logging.basicConfig(format=log_format, level=logging.INFO)

def load_model(model_name: str= "sba_classifier", stage: str='Production'):
    logging.info(f'Loading model {model_name} from stage {stage}')
    model_uri= f'models:/{model_name}/{stage}'
    model= mlflow.sklearn.load_model(model_uri)
    logging.info('Model loaded successfully')
    return model

def predict(model, features: Union[pd.DataFrame, dict, List[dict]])-> np.array:
    if isinstance(features, dict):
        features= pd.DataFrame([features])
    elif isinstance(features, list):
        features= pd.DataFrame(features)

    predictions= model.predict(features)
    return predictions

def predict_proba(
    model,
    features: Union[pd.DataFrame, dict, List[dict]]
) -> np.ndarray:
    """Get prediction probabilities."""
    if isinstance(features, dict):
        features = pd.DataFrame([features])
    elif isinstance(features, list):
        features = pd.DataFrame(features)
    
    probabilities = model.predict_proba(features)
    return probabilities