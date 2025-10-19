import pandas as pd
import kaggle
import os
import logging

log_format= "%(asctime)s -%(name)s - %(levelname)s - %(message)s"
logging.basicConfig(format=log_format, level=logging.INFO)

def make_dataset(dataset: str, target_path: str='./')-> pd.DataFrame:
    api= kaggle.api
    if os.path.exists(os.path.join(target_path, dataset)):
        logging.info('Dataset found, reading to csv...')
        df= pd.read_csv(os.path.join(target_path, dataset))
    else:
        logging.info('Dataset not found, downloading...')
        api.dataset_download_files(dataset="mirbektoktogaraev/should-this-loan-be-approved-or-denied", path=target_path, quiet=False, unzip=True)
        logging.info('Dataset downloaded, reading to csv...')
        df= pd.read_csv(os.path.join(target_path, dataset))

    logging.info(f'Dataset loaded, Dataset shape: {df.shape}')

    return df
