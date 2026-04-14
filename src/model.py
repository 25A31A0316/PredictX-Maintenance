from sklearn.ensemble import RandomForestClassifier
from data_preprocessing import load_and_split_data
import joblib

def train_model():
    X_train, X_test, y_train, y_test = load_and_split_data()

    model = RandomForestClassifier(n_estimators=100)
    model.fit(X_train, y_train)

    accuracy = model.score(X_test, y_test)
    print(f"Model Accuracy: {accuracy * 100:.2f}%")

    joblib.dump(model, 'model.pkl')
    print("Model saved as model.pkl")

if __name__ == "__main__":
    train_model()
