import logging
import os
import json
from glob import glob

import dill
import pandas as pd

path = os.environ.get('PROJECT_PATH', '.')


def load_model():
    model_files = glob(f'{path}/data/models/*.pkl')
    if not model_files:
        raise FileNotFoundError('No model files found')
    latest_model = max(model_files, key=os.path.getctime)
    logging.info(f'Loading model: {latest_model}')
    with open(latest_model, 'rb') as file:
        model = dill.load(file)
    return model


def load_test_data():
    test_files = glob(f'{path}/data/test/*.json')
    data_list = []
    for file_path in test_files:
        with open(file_path, 'r') as f:
            data_list.append(json.load(f))
    df = pd.DataFrame(data_list)
    logging.info(f'Loaded {len(df)} test samples')
    return df


def save_predictions(predictions_df):
    os.makedirs(f'{path}/data/predictions', exist_ok=True)
    output_path = f'{path}/data/predictions/predictions.csv'
    predictions_df.to_csv(output_path, index=False)
    logging.info(f'Predictions saved to {output_path}')


def predict():
    model = load_model()
    test_data = load_test_data()
    predictions = model.predict(test_data)
    predictions_df = pd.DataFrame({
        'id': test_data['id'],
        'prediction': predictions
    })
    save_predictions(predictions_df)


if __name__ == '__main__':
    predict()
