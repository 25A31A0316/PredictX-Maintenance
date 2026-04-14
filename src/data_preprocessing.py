import pandas as pd
from sklearn.model_selection import train_test_split

def load_and_split_data():
    data = pd.read_csv('../data/machine_data.csv')

    X = data[['temperature', 'vibration', 'pressure']]
    y = data['status']

    return train_test_split(X, y, test_size=0.2, random_state=42)
