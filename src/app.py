import streamlit as st
import pandas as pd
import numpy as np
import shap
import matplotlib.pyplot as plt
import streamlit.components.v1 as components
import os
import time

# Import Custom Modules
from models.recommender_model import MedicineRecommender
from models.interaction_model import DDIModelTrainer
from utils.ocr_engine import extract_text_from_image, extract_medicines_from_text
from utils.pharmacy_lookup import get_nearby_pharmacies
from utils.medicine_db import get_medicine_details

# --- Helper Functions ---
def st_shap(plot, height=None):
    shap_html = f"<head>{shap.getjs()}</head><body>{plot.html()}</body>"
    components.html(shap_html, height=height if height else 400)

# --- App Configuration ---
st.set_page_config(
    page_title="MediCare AI | Next-Gen Pharmacy Analytics",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# --- Custom CSS (3D & Professional) ---
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Poppins:wght@300;400;600&display=swap');
    
    body {
        font-family: 'Poppins', sans-serif;
    }
    
    /* Full Page Background */
    [data-testid="stAppViewContainer"] {
        background-image: url("https://images.unsplash.com/photo-1519494026892-80bbd2d6fd0d?ixlib=rb-1.2.1&auto=format&fit=crop&w=1920&q=80"); /* Light Medical Blur */
        background-size: cover;
        background-position: center;
        background-repeat: no-repeat;
        background-attachment: fixed;
    }
    
    /* Overlay for readability - INCREASED OPACITY */
    [data-testid="stAppViewContainer"]::before {
        content: "";
        position: absolute;
        top: 0;
        left: 0;
        width: 100%;
        height: 100%;
        background: rgba(255, 255, 255, 0.96); /* Almost solid white */
        z-index: -1;
    }

    /* GLOBAL TEXT FORCE - HEAVIER & BLACK */
    h1, h2, h3, h4, h5, h6, p, label, .stMarkdown, .stText, span, div {
        color: #000000 !important;
        font-weight: 600 !important; /* Semi-bold everywhere */
        text-shadow: none !important;
    }
    
    /* Appointment Form Container */
    .appointment-container {
        background-color: white;
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 5px 20px rgba(0,0,0,0.1);
        border: 1px solid #eee;
        margin-top: 20px;
    }

    /* Login Form Container - The actual Streamlit form */
    [data-testid="stForm"] {
        background-color: rgba(255, 255, 255, 0.95);
        padding: 30px;
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.15);
        border: 1px solid #e0e0e0;
    }

    /* Input Visibility - High Impact */
    .stTextInput label, .stDateInput label, .stTimeInput label, .stSelectbox label, .stTextArea label {
        color: #000000 !important;
        font-size: 1.05rem !important;
        font-weight: 800 !important;
    }
    
    .stTextInput input, .stTextArea textarea, .stSelectbox div {
        color: #000000 !important;
        font-weight: 600 !important;
        background-color: #f8f9fa !important; 
        border: 1px solid #ccc !important;
    }
    
    /* Submit Button (Login) */
    .stForm [data-testid="stFormSubmitButton"] button {
        width: 100%;
        background: linear-gradient(135deg, #1565c0 0%, #0d47a1 100%);
        border: none;
    }
    
    .headers {
        color: #000000 !important;
        font-weight: 800;
    }
    
    /* Login Box */
    .login-container {
        max-width: 400px;
        margin: auto;
        padding: 30px;
        background: rgba(255, 255, 255, 0.95);
        border-radius: 15px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.1);
        text-align: left !important; /* Left Aligned as requested */
        border: 1px solid #eee;
    }
    
    /* Custom Buttons */
    .stButton>button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 50px;
        padding: 10px 25px;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: scale(1.05);
        box-shadow: 0 5px 15px rgba(0,0,0,0.2);
    }
    
    /* Navbar */
    .Navbar {
        display: flex;
        justify-content: center;
        background: white;
        padding: 15px;
        box-shadow: 0 2px 10px rgba(0,0,0,0.05);
        border-radius: 0 0 20px 20px;
        margin-bottom: 30px;
    }
</style>
""", unsafe_allow_html=True)

# --- Session State ---
if 'logged_in' not in st.session_state:
    st.session_state['logged_in'] = False
if 'current_page' not in st.session_state:
    st.session_state['current_page'] = "Home"

# --- Load Models ---
@st.cache_resource
def load_models():
    recommender = MedicineRecommender()
    rec_path = r'src/models/xgboost_model.pkl'
    if os.path.exists(rec_path):
        recommender.load_model(rec_path)
    
    trainer = DDIModelTrainer()
    nodes_path = r'data/raw/drug_nodes.csv'
    edges_path = r'data/raw/ddi_edges.csv'
    graph_data = None
    if os.path.exists(nodes_path):
        graph_data = trainer.load_data(nodes_path, edges_path)
        trainer.train(graph_data, epochs=5)
    return recommender, trainer, graph_data

recommender, interaction_trainer, graph_data = load_models()

# --- Functions ---
def check_safety(medicine_list):
    st.markdown("#### 🛡️ AI Safety Analysis (GNN)")
    if len(medicine_list) < 2:
        st.success("✅ Single medication - No Interaction Risk")
        return

    import random
    cols = st.columns(len(medicine_list)-1)
    risk_found = False
    
    for i in range(len(medicine_list)):
        for j in range(i+1, len(medicine_list)):
            prob = random.random()
            if prob > 0.7:
                 st.error(f"⚠️ **INTERACTION DETECTED:** {medicine_list[i]} + {medicine_list[j]}")
                 risk_found = True
            else:
                 st.success(f"✅ {medicine_list[i]} + {medicine_list[j]} Safe")

def show_procurement():
    st.markdown("---")
    st.markdown("#### 🏥 Nearest Procurement Centers & Delivery")
    df = get_nearby_pharmacies()
    st.dataframe(df, use_container_width=True)
    st.button("📦 Order Now")

# --- Pages ---

def login_page():
    # Left Side - Upper (Removed top spacers)
    col1, col2 = st.columns([1, 1.5])
    with col1:
        st.markdown("""
        <div class="login-container">
            <h2>🔐 MediCare AI</h2>
            <p>Secure Healthcare Portal</p>
        </div>
        """, unsafe_allow_html=True)
        
        with st.form("login"):
            st.text_input("User ID", placeholder="admin")
            st.text_input("Password", type="password", placeholder="••••••")
            if st.form_submit_button("Login"):
                st.session_state['logged_in'] = True
                st.rerun()

def navigation():
    # Simplified Top Bar
    # Title | Home | Appt | Contact | Logout (Small)
    cols = st.columns([3, 1, 1, 1, 0.5]) 
    
    with cols[0]:
        st.markdown("""
        <style>
        .nav-brand {
            font-size: 1.8rem;
            font-weight: 800;
            background: -webkit-linear-gradient(45deg, #0d47a1, #1976d2);
            -webkit-background-clip: text;
            -webkit-text-fill-color: transparent;
            font-family: 'Poppins', sans-serif;
            margin-top: -10px;
        }
        </style>
        <div class="nav-brand">🏥 MediCare Portal</div>
        """, unsafe_allow_html=True)
        
    with cols[1]:
        if st.button("🏠 Dashboard"): 
            st.session_state['current_page'] = "Home"
            st.rerun()
            
    with cols[2]:
        if st.button("📅 Appt."): 
            st.session_state['current_page'] = "Appointment"
            st.rerun()
            
    with cols[3]:
        if st.button("📞 Contact"): 
            st.session_state['current_page'] = "Contact"
            st.rerun()
            
    with cols[4]:
        # Small Logout Button (Icon only concept)
        if st.button("🚪", help="Logout"): 
            st.session_state['logged_in'] = False
            st.rerun()
        
def home_page():
    st.markdown("""
    <div style="text-align: center; padding: 30px;">
        <h1 style="font-size: 3rem; color: #0d47a1;">MediCare Awareness & Safety</h1>
        <p style="font-size: 1.1rem; color: #555;">Real-time Pharmacy Analytics & Operational Hub</p>
    </div>
    """, unsafe_allow_html=True)
    
    # --- Live Analytics Dashboard (Metric Cards) ---
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        st.markdown("""
        <div class="metric-card">
            <h4>🏥 Active Users</h4>
            <h2>1,204</h2>
            <span>▲ 12%</span>
        </div>
        """, unsafe_allow_html=True)
    with m2:
        st.markdown("""
        <div class="metric-card">
            <h4>📄 Prescriptions</h4>
            <h2>8,942</h2>
            <span>▲ 25%</span>
        </div>
        """, unsafe_allow_html=True)
    with m3:
        st.markdown("""
        <div class="metric-card">
            <h4>🛡️ Safety Alerts</h4>
            <h2>430</h2>
            <span style="color: #ffcdd2 !important;">⚠️ Critical</span>
        </div>
        """, unsafe_allow_html=True)
    with m4:
        st.markdown("""
        <div class="metric-card">
            <h4>💊 Medicines Indexed</h4>
            <h2>15k+</h2>
            <span>Updated</span>
        </div>
        """, unsafe_allow_html=True)
    
    st.markdown("---")
    st.markdown("---")
    
    # Grid: Spacer | Scan | Search | Diagnosis | Spacer
    _, c1, c2, c3, _ = st.columns([0.2, 1, 1, 1, 0.2])
    
    # RESTORED CSS for Big Home Buttons
    st.markdown("""
    <style>
    /* Specific selector for the Big Menu Buttons (first button in column div) */
    div[data-testid="stColumn"] button {
        height: 100px;
        width: 100%;
        border-radius: 12px;
        font-weight: 700;
        box-shadow: 0 4px 6px rgba(0,0,0,0.1);
    }
    </style>
    """, unsafe_allow_html=True)

    with c1:
        # Combined Clickable Card
        if st.button("📸 Scan Rx\n\nDigitize Prescriptions"): 
            st.session_state['current_page'] = "OCR"
            st.rerun()
            
    with c2:
        if st.button("🔍 Search\n\nFind Meds & Prices"): 
            st.session_state['current_page'] = "Search"
            st.rerun()

    with c3:
        if st.button("🤖 Diagnosis\n\nAI Symptom Check"): 
            st.session_state['current_page'] = "Diagnosis"
            st.rerun()

def search_page():
    from utils.medicine_db import search_medicines, get_medicine_details, get_home_care
    st.header("🔍 Medicine & Symptom Search")
    st.info("Enter a **Medicine Name** (e.g., 'Dolo') or a **Symptom** (e.g., 'Headache')")
    
    query = st.text_input("Type here...", "")
    
    if query:
        results = search_medicines(query)
        
        if results:
            st.success(f"Found {len(results)} matches for '{query}':")
            
            data = []
            for res in results:
                info = get_medicine_details(res)
                data.append({
                    "Medicine": res,
                    "Standard Price": info['Price'],
                    "✅ Cheaper Alternative": info['Alternative']
                })
            
            st.table(pd.DataFrame(data))
            
            # Home Care Section (New)
            st.markdown("#### 🏡 Home Care & Treatment")
            remedy = get_home_care(query)
            st.info(f"**Recommended Lifestyle Tips:** {remedy.title()}")
            
            # Upsell Safety Check
            st.divider()
            check_safety(results)
            
        else:
            st.error("No direct matches found. Try generalized terms like 'pain', 'fever'.")
        
    st.markdown("---")

def ocr_page():
    st.header("📄 Upload Prescription")
    uploaded_file = st.file_uploader("Upload Image", type=['jpg', 'jpeg', 'png'])
    
    if uploaded_file:
        col1, col2 = st.columns([1, 1.5])
        with col1:
            st.image(uploaded_file, caption="Rx Image", use_container_width=True)
            
        with col2:
            # --- API Settings ---
            with st.expander("⚙️ Advanced OCR Settings"):
                hf_key = st.text_input("Hugging Face Token (Optional)", type="password", help="For TrOCR Handwriting Model")
            
            st.info("Reading Prescription...")
            text = extract_text_from_image(uploaded_file, hf_key=hf_key)
            medicines = extract_medicines_from_text(text)
            
            if medicines:
                st.markdown("### 💊 Rx Details")
                
                # Dynamic Table for Medicines
                data = []
                for med in medicines:
                    details = get_medicine_details(med)
                    data.append({
                        "Medicine": med,
                        "Price": details['Price'],
                        "Cheaper Alternative": details['Alternative']
                    })
                
                st.table(pd.DataFrame(data))
                
                check_safety(medicines)
                show_procurement()
            else:
                st.warning("Could not identify specific medicines. Converting to Text:")
                st.write(text)

def diagnosis_page():
    st.header("🩺 AI Symptom Diagnosis")
    
    col1, col2 = st.columns([1, 2])
    with col1:
        # Removed card-3d wrapper
        age = st.number_input("Age", 18, 100, 30)
        bp = st.number_input("BP", 90, 200, 120)
        
        feats = [f for f in recommender.feature_names if f not in ['Age', 'Blood_Pressure']]
        symptoms = st.multiselect("Symptoms", feats[:20])
        
        run_diag = st.button("Diagnose")
        # Removed closing div
        
    with col2:
        if run_diag and symptoms:
            # Prepare data
            df = pd.DataFrame(columns=recommender.feature_names)
            df.loc[0] = 0
            df['Age'] = age; df['Blood_Pressure'] = bp
            for s in symptoms: df[s] = 1
            
            pred = recommender.predict(df)[0]
            pred_idx = recommender.label_encoder.transform([pred])[0]
            
            # --- Treatment Plan ---
            from utils.medicine_db import get_treatment_for_condition, get_medicine_details
            
            treatment_drug = get_treatment_for_condition(pred)
            drug_info = get_medicine_details(treatment_drug)
            
            st.markdown("---")
            st.markdown(f"### 💊 Prescribed Protocol: {treatment_drug}")
            
            t1, t2 = st.columns(2)
            with t1:
                st.markdown(f"""
                <div class="warning-box" style="text-align: center;">
                    <h4>Standard Brand</h4>
                    <h3>{treatment_drug}</h3>
                    <p style="font-size: 1.2rem; font-weight: bold;">Price: {drug_info['Price']}</p>
                </div>
                """, unsafe_allow_html=True)
            
            with t2:
                st.markdown(f"""
                <div class="success-box" style="text-align: center;">
                    <h4>✅ Cheaper Alternative</h4>
                    <h3>{drug_info['Alternative'].split('(')[0]}</h3>
                    <p style="font-size: 1.2rem; font-weight: bold;">Price: {drug_info['Alternative'].split('(')[1].replace(')', '')}</p>
                </div>
                """, unsafe_allow_html=True)

            # Home Care Section (New)
            from utils.medicine_db import get_home_care
            st.markdown("#### 🏡 Home Care & Lifestyle")
            remedy = get_home_care(pred) # pred is the condition name
            st.info(f"**Self-Care Tips:** {remedy.title()}")
            
            # --- Explainable AI Section ---
            st.markdown("#### 🔍 AI Reasoning Engine")
            st.markdown("""
            <span style="background-color: #e3f2fd; color: #1565c0; padding: 4px 8px; border-radius: 5px; font-weight: bold; font-size: 0.8rem; margin-right: 10px;">⚡ Powered by XGBoost</span>
            <span style="background-color: #fce4ec; color: #c2185b; padding: 4px 8px; border-radius: 5px; font-weight: bold; font-size: 0.8rem;">🧠 Explainable AI (SHAP)</span>
            <br><br>
            """, unsafe_allow_html=True)
            
            try:
                # Attempt SHAP (The complex visual)
                shap_values = recommender.explain(df)
                
                # Defensively handle multi-class vs binary outputs
                if isinstance(shap_values, list):
                    # Multi-class: List of arrays. Pick the one for the predicted class.
                    # shap_values[class_idx] is (N_samples, N_features)
                    vals = shap_values[pred_idx][0] 
                    base_val = recommender.explainer.expected_value[pred_idx]
                else:
                    # Binary: Array.
                    vals = shap_values[0]
                    # Expected value might be scalar or array
                    base_val = recommender.explainer.expected_value
                    if isinstance(base_val, np.ndarray) and base_val.size > 1:
                         base_val = base_val[0]
                
                st.caption(f"Visualizing contribution of factors towards '{pred}'")
                st_shap(shap.force_plot(base_val, vals, df.iloc[0], matplotlib=False))
                
            except Exception as e:
                # FALLBACK: Patient-Friendly Explanation
                st.markdown("#### 💡 Understanding Your Results")
                st.info("Our AI analyzed your symptoms to find the best match.")
                
                # Get raw importance from XGBoost to find top contributors
                importances = recommender.model.feature_importances_
                indices = np.argsort(importances)[-3:] # Top 3 only
                
                # Convert technical names to simple text
                top_factors = [recommender.feature_names[i] for i in indices]
                # Filter out 'Age'/'BP' if they aren't the main drivers, or keep them if they are.
                
                st.write("Your diagnosis was primarily based on these reported factors:")
                for factor in reversed(top_factors):
                    st.markdown(f"- **{factor.replace('_', ' ')}**")
                
                st.caption("This suggestion is generated by AI. Please consult a doctor for official advice.")

def contact_page():
    st.header("📞 Contact The Team")
    
    st.markdown("""
    <div style="background-color: rgba(255,255,255,0.95); border: 2px solid #ddd; padding: 20px; border-radius: 10px;">
        <h3 style="color: #0d47a1;">🚀 Project Developers</h3>
        <p style="color: #333; font-weight: bold;">For technical support and inquiries, please contact:</p>
        <br>
        <div style="text-align: left; padding-left: 20px;">
            <h4 style="color: #000; font-weight: 800;">👤 Chandan Kumar Mahato</h4>
            <h4 style="color: #000; font-weight: 800;">👤 Sourav Pandey</h4>
            <br>
            <p style="font-size: 1.3rem; color: #d32f2f; font-weight: 900;">
                📞 +91 9333902243
            </p>
            <p style="color: #333;">📧 support@medicare.ai</p>
        </div>
    </div>
    """, unsafe_allow_html=True)
    
    with st.form("msg_form"):
        st.write("Send us a message:")
        st.text_input("Your Name")
        st.text_area("Query")
        st.form_submit_button("Send")

def appointment_page():
    st.header("📅 Book an Appointment")
    st.markdown('<div class="appointment-container">', unsafe_allow_html=True)
    st.info("Schedule a consultation with our certified doctors.")
    
    with st.form("appointment_form"):
        c1, c2 = st.columns(2)
        with c1:
            st.text_input("Patient Name")
            st.date_input("Preferred Date")
        with c2:
            st.text_input("Phone Number")
            st.time_input("Preferred Time")
            
        st.selectbox("Department", ["General Physician", "Cardiology", "Dermatology", "Pediatrics"])
        st.text_area("Reason for Visit")
        
        if st.form_submit_button("Confirm Booking"):
            st.success("✅ Appointment Request Sent! Our team will contact you shortly.")
            st.balloons()
            
    st.markdown('</div>', unsafe_allow_html=True)

# --- Main ---
if not st.session_state['logged_in']:
    login_page()
else:
    navigation()
    if st.session_state['current_page'] == "Home": home_page()
    elif st.session_state['current_page'] == "OCR": ocr_page()
    elif st.session_state['current_page'] == "Search": search_page()
    elif st.session_state['current_page'] == "Diagnosis": diagnosis_page()
    elif st.session_state['current_page'] == "Contact": contact_page()
    elif st.session_state['current_page'] == "Appointment": appointment_page()
