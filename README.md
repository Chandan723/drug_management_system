# AI-Driven Drug Management System

An intelligent system designed to optimize drug inventory management and interaction checking using Machine Learning and Graph Neural Networks.

## 🚀 Features

- **Drug Recommendation**: XGBoost-based model to recommend suitable drugs based on patient diagnosis.
- **Interaction Checking**: Graph Neural Network (GNN) model to detect potential adverse drug interactions.
- **Pharmacy Lookup**: Utility to find pharmacies near the patient.
- **Data Generation**: Synthetic dataset generation for training and testing.

## 🛠️ Tech Stack

- **Language**: Python 3.9+
- **ML Frameworks**: PyTorch, XGBoost, Scikit-learn
- **Data Processing**: Pandas, NumPy
- **Graph Processing**: PyTorch Geometric

## 📦 Installation

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/YOUR_USERNAME/drug_management_system.git
    cd drug_management_system
    ```

2.  **Install dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

## 🏃‍♂️ Usage

1.  **Generate Data (Optional):**
    ```bash
    python src/utils/data_generator.py
    ```

2.  **Run the Application:**
    ```bash
    python src/app.py
    ```
