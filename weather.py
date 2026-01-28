import numpy as np
import pandas as pd


def load_data(path):
    df = pd.read_csv(path)
    return df


def preprocess_data(df):

    data = df.iloc[:, 1:].values  # city data
    days = np.arange(1, data.shape[0] + 1)
    return days, data


def predict_next_day(days, data, next_day=11):

    predictions = []

    for city in range(data.shape[1]):
        coeff = np.polyfit(days, data[:, city], 1)
        prediction = np.polyval(coeff, next_day)
        predictions.append(prediction)

    return np.array(predictions)


def calculate_statistics(data):

    mean = np.mean(data, axis=0)
    std = np.std(data, axis=0)
    return mean, std
