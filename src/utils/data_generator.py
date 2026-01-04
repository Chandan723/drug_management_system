import pandas as pd
import numpy as np
import networkx as nx
import os
import random

def generate_symptom_disease_data(num_samples=1000, num_symptoms=50):
    """
    Generates a synthetic dataset mimicking the Kaggle 250k medicines dataset structure.
    """
    print("Generating Symptom-Disease Data...")
    
    # Define some dummy diseases and associated common symptoms
    diseases = ['Flu', 'Migraine', 'Gastritis', 'Hypertension', 'Allergy']
    base_symptoms = {
        'Flu': ['Fever', 'Cough', 'Fatigue', 'Headache'],
        'Migraine': ['Headache', 'Nausea', 'Sensitivity_to_Light'],
        'Gastritis': ['Stomach_Pain', 'Nausea', 'Vomiting'],
        'Hypertension': ['Headache', 'Dizziness', 'Chest_Pain'],
        'Allergy': ['Sneezing', 'Rash', 'Itching', 'Watery_Eyes']
    }
    
    all_symptoms = sorted(list(set([s for syms in base_symptoms.values() for s in syms])))
    # Add random symptoms to reach num_symptoms count
    for i in range(len(all_symptoms), num_symptoms):
        all_symptoms.append(f'Symptom_{i}')
        
    data = []
    
    for _ in range(num_samples):
        disease = random.choice(diseases)
        row = {'Disease': disease, 'Age': random.randint(18, 90), 'Blood_Pressure': random.randint(90, 160)}
        
        # Set symptoms
        sample_symptoms = base_symptoms[disease]
        
        # Add some noise (random other symptoms)
        noise_symptoms = random.sample(all_symptoms, k=random.randint(0, 3))
        current_symptoms = set(sample_symptoms + noise_symptoms)
        
        for sym in all_symptoms:
            row[sym] = 1 if sym in current_symptoms else 0
            
        data.append(row)
        
    df = pd.DataFrame(data)
    output_path = r'C:\Users\mahat\.gemini\antigravity\scratch\drug_management_system\data\raw\symptom_disease.csv'
    df.to_csv(output_path, index=False)
    print(f"Saved {num_samples} records to {output_path}")

def generate_ddi_graph(num_drugs=100, num_interactions=300):
    """
    Generates a synthetic Drug-Drug Interaction graph.
    """
    print("Generating Drug-Drug Interaction Graph...")
    
    drugs = [f'Drug_{i}' for i in range(num_drugs)]
    
    # Generate random interactions
    interactions = []
    for _ in range(num_interactions):
        d1, d2 = random.sample(drugs, 2)
        interactions.append({'Drug_A': d1, 'Drug_B': d2, 'Interaction_Type': 'Adverse'})
        
    df_edges = pd.DataFrame(interactions)
    output_edges = r'C:\Users\mahat\.gemini\antigravity\scratch\drug_management_system\data\raw\ddi_edges.csv'
    df_edges.to_csv(output_edges, index=False)
    
    # Generate node features (simulating chemical descriptors)
    features = []
    for d in drugs:
        feat = {'Drug_ID': d}
        for i in range(10): # 10 dummy chemical features
            feat[f'Chem_Feat_{i}'] = np.random.random()
        features.append(feat)
        
    df_nodes = pd.DataFrame(features)
    output_nodes = r'C:\Users\mahat\.gemini\antigravity\scratch\drug_management_system\data\raw\drug_nodes.csv'
    df_nodes.to_csv(output_nodes, index=False)
    
    print(f"Saved DDI graph data to {output_edges} and {output_nodes}")

if __name__ == "__main__":
    generate_symptom_disease_data()
    generate_ddi_graph()
