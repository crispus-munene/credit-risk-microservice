from mlflow.client import MlflowClient
import mlflow
from mlflow.pyfunc import PyFuncModel
from pprint import pprint
import os
from dotenv import load_dotenv

load_dotenv()

class MlflowHandler:

    def __init__(self):
        mlflow_uri= os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
        self.client= MlflowClient(tracking_uri=mlflow_uri)
        mlflow.set_tracking_uri(mlflow_uri)


    def check_mlflow_health(self):
        try:
            experiments= self.client.search_experiments()
            for exp in experiments:
                pprint(dict(exp), indent=4)
                return 'Service is running and returning experiments'
        except Exception as e:
            return 'Error calling mlflow'

    def load_production_model(self)-> PyFuncModel:
        model_name= os.getenv("MODEL_NAME", 'sba_classifier')
        model= mlflow.sklearn.load_model(model_uri= f'models:/{model_name}/Production')

        return model