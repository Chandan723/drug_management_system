from src.models.recommender_model import MedicineRecommender
from src.models.interaction_model import DDIModelTrainer
import os

def test_recommender():
    print("\n--- Testing Medicine Recommender (XGBoost) ---")
    recommender = MedicineRecommender()
    data_path = r'C:\Users\mahat\.gemini\antigravity\scratch\drug_management_system\data\raw\symptom_disease.csv'
    
    if os.path.exists(data_path):
        X, y = recommender.load_data(data_path)
        acc = recommender.train(X, y)
        recommender.save_model()
        
        # Test Prediction and Explanation
        sample_input = X.iloc[[0]]
        prediction = recommender.predict(sample_input)
        print(f"Prediction for sample: {prediction}")
        
        explanation = recommender.explain(sample_input)
        print("SHAP explanation generated successfully.")
    else:
        print("Symptom data not found.")

def test_interaction_model():
    print("\n--- Testing Interaction Prediction (GNN) ---")
    trainer = DDIModelTrainer()
    nodes_path = r'C:\Users\mahat\.gemini\antigravity\scratch\drug_management_system\data\raw\drug_nodes.csv'
    edges_path = r'C:\Users\mahat\.gemini\antigravity\scratch\drug_management_system\data\raw\ddi_edges.csv'
    
    if os.path.exists(nodes_path) and os.path.exists(edges_path):
        data = trainer.load_data(nodes_path, edges_path)
        trainer.train(data, epochs=5) # Short training for test
        
        # Test Prediction
        prob = trainer.predict_interaction(data, 0, 1)
        print(f"Interaction probability between Drug 0 and Drug 1: {prob:.4f}")
    else:
        print("Graph data not found.")

if __name__ == "__main__":
    test_recommender()
    test_interaction_model()
