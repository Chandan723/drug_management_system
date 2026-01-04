import pandas as pd
import numpy as np
import xgboost as xgb
import shap
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import pickle
import os

class MedicineRecommender:
    def __init__(self):
        self.model = xgb.XGBClassifier(
            objective='multi:softprob',
            eval_metric='mlogloss',
            use_label_encoder=False,
            random_state=42
        )
        self.label_encoder = LabelEncoder()
        self.feature_names = None
        self.explainer = None
        
    def load_data(self, filepath):
        """Loads and preprocesses the symptom-disease data."""
        df = pd.read_csv(filepath)
        
        # Separate features and target
        X = df.drop(['Disease'], axis=1)
        y = df['Disease']
        
        self.feature_names = X.columns.tolist()
        
        # Encode target
        y_encoded = self.label_encoder.fit_transform(y)
        
        return X, y_encoded
        
    def train(self, X, y):
        """Trains the XGBoost model and initializes SHAP explainer."""
        print("Training XGBoost Model...")
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        self.model.fit(X_train, y_train)
        
        score = self.model.score(X_test, y_test)
        print(f"Model Training Complete. Test Accuracy: {score:.4f}")
        
        # Initialize SHAP explainer
        # TreeExplainer is efficient for tree-based models
        self.explainer = shap.TreeExplainer(self.model)
        
        return score
        
    def predict(self, input_data):
        """
        Predicts disease/medicine based on input features.
        input_data: pandas DataFrame or numpy array matching feature structure
        """
        prediction_idx = self.model.predict(input_data)
        prediction_label = self.label_encoder.inverse_transform(prediction_idx)
        return prediction_label
    
    def explain(self, input_data):
        """
        Returns SHAP values for the input to explain the prediction.
        """
        if self.explainer is None:
            raise ValueError("Model has not been trained yet.")
            
        shap_values = self.explainer.shap_values(input_data)
        return shap_values

    def save_model(self, path='src/models/xgboost_model.pkl'):
        """Saves the trained model and artifacts."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump({
                'model': self.model,
                'label_encoder': self.label_encoder,
                'feature_names': self.feature_names
            }, f)
        print(f"Model saved to {path}")

    def load_model(self, path='src/models/xgboost_model.pkl'):
        """Loads a trained model."""
        with open(path, 'rb') as f:
            artifacts = pickle.load(f)
            self.model = artifacts['model']
            self.label_encoder = artifacts['label_encoder']
            self.feature_names = artifacts['feature_names']
            self.explainer = shap.TreeExplainer(self.model)
        print("Model loaded successfully.")

if __name__ == "__main__":
    # Test run
    recommender = MedicineRecommender()
    data_path = r'C:\Users\mahat\.gemini\antigravity\scratch\drug_management_system\data\raw\symptom_disease.csv'
    if os.path.exists(data_path):
        X, y = recommender.load_data(data_path)
        recommender.train(X, y)
        recommender.save_model()
    else:
        print("Data file not found. Run data_generator.py first.")
