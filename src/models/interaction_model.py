import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

class DDI_GNN(torch.nn.Module):
    def __init__(self, num_features, hidden_channels=64):
        super(DDI_GNN, self).__init__()
        self.conv1 = SAGEConv(num_features, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.classifier = torch.nn.Linear(hidden_channels * 2, 1) # Binomial classification (Interaction vs No Interaction)

    def forward(self, x, edge_index, edge_label_index):
        # x: Node feature matrix
        # edge_index: Graph connectivity
        # edge_label_index: Edges to classify (src, dst)
        
        # 1. Compute node embeddings
        x = self.conv1(x, edge_index)
        x = x.relu()
        x = F.dropout(x, p=0.5, training=self.training)
        x = self.conv2(x, edge_index)
        
        # 2. Get embeddings for source and destination nodes of the edges to predict
        src_nodes = edge_label_index[0]
        dst_nodes = edge_label_index[1]
        
        x_src = x[src_nodes]
        x_dst = x[dst_nodes]
        
        # 3. Concatenate and classify
        x_edge = torch.cat([x_src, x_dst], dim=-1)
        out = self.classifier(x_edge)
        
        return torch.sigmoid(out)

class DDIModelTrainer:
    def __init__(self):
        self.model = None
        self.optimizer = None
        self.nodes_df = None
        self.edges_df = None
        
    def load_data(self, nodes_path, edges_path):
        self.nodes_df = pd.read_csv(nodes_path)
        self.edges_df = pd.read_csv(edges_path)
        
        # Process Features
        feature_cols = [c for c in self.nodes_df.columns if 'Chem_Feat' in c]
        x = torch.tensor(self.nodes_df[feature_cols].values, dtype=torch.float)
        
        # Process Edges
        # Map Drug IDs to Node Indices (0 to N-1)
        drug_id_map = {id: i for i, id in enumerate(self.nodes_df['Drug_ID'])}
        
        src = [drug_id_map[d] for d in self.edges_df['Drug_A']]
        dst = [drug_id_map[d] for d in self.edges_df['Drug_B']]
        edge_index = torch.tensor([src, dst], dtype=torch.long)
        
        # Create Data Object
        data = Data(x=x, edge_index=edge_index)
        return data

    def train(self, data, epochs=100):
        print("Training GNN Model...")
        num_features = data.x.shape[1]
        self.model = DDI_GNN(num_features)
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.01)
        criterion = torch.nn.BCELoss()
        
        # Positive edges (existing interactions)
        pos_edge_index = data.edge_index
        
        # Negative edges (random non-existent edges) for training balance
        # Simplified: Just assume random pairs are likely non-interacting
        # In prod: use structured negative sampling
        
        for epoch in range(epochs):
            self.model.train()
            self.optimizer.zero_grad()
            
            # Predict on positive edges
            out = self.model(data.x, data.edge_index, pos_edge_index)
            # Dummy target: all 1s for existing edges
            target = torch.ones(out.shape[0], 1)
            
            loss = criterion(out, target)
            loss.backward()
            self.optimizer.step()
            
            if epoch % 10 == 0:
                print(f"Epoch {epoch}, Loss: {loss.item():.4f}")
                
        print("GNN Training Complete.")

    def predict_interaction(self, data, drug_idx_a, drug_idx_b):
        """Predicts probability of interaction between two drug indices."""
        self.model.eval()
        with torch.no_grad():
            edge_label_index = torch.tensor([[drug_idx_a], [drug_idx_b]], dtype=torch.long)
            prob = self.model(data.x, data.edge_index, edge_label_index)
        return prob.item()

if __name__ == "__main__":
    trainer = DDIModelTrainer()
    nodes_path = r'C:\Users\mahat\.gemini\antigravity\scratch\drug_management_system\data\raw\drug_nodes.csv'
    edges_path = r'C:\Users\mahat\.gemini\antigravity\scratch\drug_management_system\data\raw\ddi_edges.csv'
    
    if os.path.exists(nodes_path):
        data = trainer.load_data(nodes_path, edges_path)
        trainer.train(data, epochs=20)
    else:
        print("Data files not found.")
