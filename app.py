"""
Streamlit IDS App - With Real Feature Names
Load models from local saved_models/ folder
Run with: streamlit run streamlit_app.py
"""

import streamlit as st
import numpy as np
import pandas as pd
import json
import pickle
import os
from pathlib import Path

st.set_page_config(
    page_title="IDS Adversarial Detection System",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.title("🛡️ IDS Adversarial Detection System")
st.markdown("---")

# ============================================================================
# NSL-KDD FEATURE NAMES
# ============================================================================

REAL_FEATURE_NAMES = [
    'duration', 'protocol_type', 'service', 'flag', 'src_bytes', 'dst_bytes',
    'land', 'wrong_fragment', 'urgent', 'hot', 'num_failed_logins', 'logged_in',
    'num_compromised', 'root_shell', 'su_attempted', 'num_root', 'num_file_creations',
    'num_shells', 'num_access_files', 'num_outbound_cmds', 'is_host_login',
    'is_guest_login', 'count', 'srv_count', 'serror_rate', 'srv_serror_rate',
    'rerror_rate', 'srv_rerror_rate', 'same_srv_rate', 'diff_srv_rate',
    'srv_diff_host_rate', 'dst_host_count', 'dst_host_srv_count',
    'dst_host_same_srv_rate', 'dst_host_diff_srv_rate', 'dst_host_same_src_port_rate',
    'dst_host_srv_diff_host_rate', 'dst_host_serror_rate', 'dst_host_srv_serror_rate',
    'dst_host_rerror_rate', 'dst_host_srv_rerror_rate'
]

# ============================================================================
# MODEL PERSISTENCE CLASS
# ============================================================================

class PredictionInterface:
    def __init__(self, models_dict, scaler, features):
        self.models = models_dict
        self.scaler = scaler
        # Use real feature names if available, otherwise use provided ones
        self.features = REAL_FEATURE_NAMES if features and len(features) == 41 else features
    
    def predict(self, input_data, model_name='RandomForest'):
        if model_name not in self.models:
            return {
                'error': f"Model '{model_name}' not found",
                'available_models': list(self.models.keys()),
                'success': False
            }
        
        try:
            input_array = np.array(input_data).reshape(1, -1)
            input_scaled = self.scaler.transform(input_array)
            
            model = self.models[model_name]
            prediction = model.predict(input_scaled)[0]
            probability = model.predict_proba(input_scaled)[0]
            
            return {
                'model': model_name,
                'prediction': 'anomaly' if prediction == 1 else 'normal',
                'prediction_code': int(prediction),
                'confidence_normal': float(probability[0]),
                'confidence_anomaly': float(probability[1]),
                'success': True
            }
        except Exception as e:
            return {
                'error': str(e),
                'success': False
            }
    
    def predict_ensemble(self, input_data):
        predictions = []
        confidences = []
        
        for model_name, model in self.models.items():
            try:
                input_array = np.array(input_data).reshape(1, -1)
                input_scaled = self.scaler.transform(input_array)
                
                pred = model.predict(input_scaled)[0]
                prob = model.predict_proba(input_scaled)[0]
                
                predictions.append(pred)
                confidences.append(prob[1])
            except Exception as e:
                st.warning(f"Error with {model_name}: {str(e)}")
        
        if not predictions:
            return {'error': 'No valid predictions', 'success': False}
        
        ensemble_pred = np.mean(predictions) > 0.5
        avg_confidence = np.mean(confidences)
        
        return {
            'model': 'Ensemble',
            'prediction': 'anomaly' if ensemble_pred else 'normal',
            'prediction_code': int(ensemble_pred),
            'ensemble_confidence': float(avg_confidence),
            'individual_predictions': {
                name: 'anomaly' if pred == 1 else 'normal'
                for name, pred in zip(self.models.keys(), predictions)
            },
            'success': True
        }
    
    def get_available_models(self):
        return list(self.models.keys())

# ============================================================================
# LOAD MODELS FROM LOCAL FOLDER
# ============================================================================

@st.cache_resource
def load_models_from_local():
    """Load models from local saved_models/ folder"""
    try:
        models_path = "saved_models"
        
        if not os.path.exists(models_path):
            return None, f"Folder not found: {models_path}\nMake sure saved_models/ folder is in current directory"
        
        metadata_path = os.path.join(models_path, "models_metadata.json")
        if not os.path.exists(metadata_path):
            return None, f"metadata.json not found in {models_path}\nRun training script first to generate models"
        
        with open(metadata_path, 'r') as f:
            metadata = json.load(f)
        
        timestamps = sorted(metadata.keys(), reverse=True)
        if not timestamps:
            return None, "No models found in metadata"
        
        latest_timestamp = timestamps[0]
        latest_info = metadata[latest_timestamp]
        
        loaded_models = {}
        
        for model_name, info in latest_info['models'].items():
            try:
                with open(info['path'], 'rb') as f:
                    model = pickle.load(f)
                loaded_models[model_name] = model
            except Exception as e:
                return None, f"Error loading {model_name}: {str(e)}"
        
        try:
            with open(latest_info['scaler']['path'], 'rb') as f:
                scaler = pickle.load(f)
        except Exception as e:
            return None, f"Error loading scaler: {str(e)}"
        
        try:
            with open(latest_info['features']['path'], 'r') as f:
                features_info = json.load(f)
            features = features_info['feature_names']
        except Exception as e:
            return None, f"Error loading features: {str(e)}"
        
        return {
            'models': loaded_models,
            'scaler': scaler,
            'features': features
        }, None
    
    except Exception as e:
        return None, f"Error loading models: {str(e)}"

# ============================================================================
# INITIALIZE SESSION STATE
# ============================================================================

if 'predictor' not in st.session_state:
    st.session_state.predictor = None
if 'loaded_data' not in st.session_state:
    st.session_state.loaded_data = None

# ============================================================================
# SIDEBAR
# ============================================================================

st.sidebar.title("Navigation")
page = st.sidebar.radio("Select Page:", 
    ["Home", "Manual Input", "Batch Prediction", "Model Info", "About"])

# ============================================================================
# HOME PAGE
# ============================================================================

if page == "Home":
    st.header("Welcome to IDS Adversarial Detection System")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📊 System Overview")
        st.write("""
        This system uses machine learning to detect network intrusions:
        
        **6 Trained Models:**
        - Random Forest
        - Gradient Boosting
        - XGBoost
        - AdaBoost
        - Support Vector Machine
        - Multi-Layer Perceptron
        
        **Features:**
        - Individual model predictions
        - Ensemble voting
        - Confidence scores
        - Real-time analysis
        """)
    
    with col2:
        st.subheader("🚀 Getting Started")
        st.write("""
        1. **Load Models** - Load pre-trained models
        2. **Manual Input** - Test individual samples
        3. **Batch Prediction** - Test multiple samples
        4. **Model Info** - View model details
        
        **Setup:**
        1. Make sure saved_models/ folder is in same directory as this app
        2. Click "Load Models" button below
        3. Go to other pages to test
        """)
    
    st.markdown("---")
    
    if st.button("📥 Load Models from saved_models/", use_container_width=True):
        with st.spinner("Loading models..."):
            loaded_data, error = load_models_from_local()
            
            if error:
                st.error(f"❌ {error}")
            elif loaded_data:
                st.session_state.predictor = PredictionInterface(
                    loaded_data['models'],
                    loaded_data['scaler'],
                    loaded_data['features']
                )
                st.session_state.loaded_data = loaded_data
                st.success("✅ Models loaded successfully!")
                st.balloons()
            else:
                st.error("❌ Failed to load models")
    
    if st.session_state.predictor:
        st.success("✅ Models are loaded and ready!")
        st.info(f"Available models: {', '.join(st.session_state.predictor.get_available_models())}")

# ============================================================================
# MANUAL INPUT PAGE
# ============================================================================

elif page == "Manual Input":
    st.header("🔍 Manual Input Prediction")
    
    if not st.session_state.predictor:
        st.warning("⚠️ Please load models first from the Home page")
    else:
        st.write("Enter network flow characteristics to test the IDS")
        
        with st.form("prediction_form"):
            st.subheader("Input Network Features (41 total)")
            
            col1, col2 = st.columns(2)
            
            input_values = []
            feature_names = st.session_state.predictor.features
            
            mid = len(feature_names) // 2
            
            for i, feature_name in enumerate(feature_names[:mid]):
                with col1:
                    val = st.number_input(
                        f"{feature_name}",
                        value=0.0,
                        step=0.1,
                        key=f"feature_{i}"
                    )
                    input_values.append(val)
            
            for i, feature_name in enumerate(feature_names[mid:], start=mid):
                with col2:
                    val = st.number_input(
                        f"{feature_name}",
                        value=0.0,
                        step=0.1,
                        key=f"feature_{i}"
                    )
                    input_values.append(val)
            
            st.subheader("Select Model")
            selected_model = st.selectbox(
                "Choose prediction model:",
                ["RandomForest", "GradientBoosting", "XGBoost", "AdaBoost", "SVM", "MLP", "Ensemble Voting"]
            )
            
            submitted = st.form_submit_button("🔮 Predict", use_container_width=True)
        
        if submitted:
            input_array = np.array(input_values)
            
            if selected_model == "Ensemble Voting":
                with st.spinner("Making ensemble prediction..."):
                    result = st.session_state.predictor.predict_ensemble(input_array)
            else:
                with st.spinner(f"Making prediction with {selected_model}..."):
                    result = st.session_state.predictor.predict(input_array, selected_model)
            
            st.markdown("---")
            st.subheader("📈 Prediction Results")
            
            if result['success']:
                col1, col2, col3 = st.columns(3)
                
                with col1:
                    prediction = result['prediction'].upper()
                    if prediction == "ANOMALY":
                        st.error(f"🚨 {prediction}")
                    else:
                        st.success(f"✅ {prediction}")
                
                with col2:
                    if 'ensemble_confidence' in result:
                        confidence = result['ensemble_confidence'] * 100
                    else:
                        confidence = result['confidence_anomaly'] * 100
                    st.metric("Anomaly Confidence", f"{confidence:.2f}%")
                
                with col3:
                    st.metric("Model Used", result['model'])
                
                if 'ensemble_confidence' not in result:
                    st.subheader("Confidence Scores")
                    col_a, col_b = st.columns(2)
                    
                    with col_a:
                        st.metric(
                            "Normal Confidence",
                            f"{result['confidence_normal']*100:.2f}%"
                        )
                    
                    with col_b:
                        st.metric(
                            "Anomaly Confidence",
                            f"{result['confidence_anomaly']*100:.2f}%"
                        )
                else:
                    st.subheader("Individual Model Predictions")
                    pred_df = pd.DataFrame({
                        'Model': list(result['individual_predictions'].keys()),
                        'Prediction': list(result['individual_predictions'].values())
                    })
                    st.table(pred_df)
            else:
                st.error(f"❌ Error: {result['error']}")

# ============================================================================
# BATCH PREDICTION PAGE
# ============================================================================

elif page == "Batch Prediction":
    st.header("📊 Batch Prediction")
    
    if not st.session_state.predictor:
        st.warning("⚠️ Please load models first from the Home page")
    else:
        st.write("Upload a CSV file with network samples for batch testing")
        st.info("📋 Use sample_numeric_only.csv (all numeric values)")
        
        uploaded_file = st.file_uploader(
            "Choose CSV file",
            type=['csv'],
            help="CSV should have 41 features in columns"
        )
        
        if uploaded_file:
            df = pd.read_csv(uploaded_file)
            st.write(f"Loaded {len(df)} samples with {len(df.columns)} columns")
            st.write(df.head())
            
            # Encoding mappings for categorical features
            protocol_type_map = {'tcp': 0, 'udp': 1, 'icmp': 2}
            service_map = {
                'aol': 0, 'auth': 1, 'bgp': 2, 'courier': 3, 'csnet_ns': 4, 'ctf': 5,
                'daytime': 6, 'discard': 7, 'domain': 8, 'domain_u': 9, 'echo': 10,
                'eco_i': 11, 'ecr_i': 12, 'efs': 13, 'exec': 14, 'finger': 15,
                'ftp': 16, 'ftp_data': 17, 'gopher': 18, 'harvest': 19, 'hostnames': 20,
                'http': 21, 'http_2784': 22, 'http_443': 23, 'http_8001': 24, 'imap4': 25,
                'IRC': 26, 'iso_tsap': 27, 'klogin': 28, 'kshell': 29, 'ldap': 30,
                'link': 31, 'login': 32, 'mtp': 33, 'name': 34, 'netbios_dgm': 35,
                'netbios_ns': 36, 'netbios_ssn': 37, 'netstat': 38, 'nnsp': 39,
                'nntp': 40, 'ntp_u': 41, 'other': 42, 'pm_dump': 43, 'pop_2': 44,
                'pop_3': 45, 'printer': 46, 'private': 47, 'red_i': 48, 'remote_job': 49,
                'rje': 50, 'shell': 51, 'smtp': 52, 'sql_net': 53, 'ssh': 54,
                'sunrpc': 55, 'supdup': 56, 'systat': 57, 'telnet': 58, 'tftp_u': 59,
                'tim_i': 60, 'time': 61, 'urh_i': 62, 'urp_i': 63, 'uucp': 64,
                'uucp_path': 65, 'vmnet': 66, 'whois': 67, 'X11': 68, 'Z39_50': 69
            }
            flag_map = {
                'OTH': 0, 'REJ': 1, 'RSTO': 2, 'RSTOS0': 3, 'RSTR': 4,
                'S0': 5, 'S1': 6, 'S2': 7, 'S3': 8, 'SF': 9, 'SH': 10
            }
            
            # Check if columns need encoding
            df_processed = df.copy()
            needs_encoding = False
            
            if 'protocol_type' in df_processed.columns:
                if isinstance(df_processed['protocol_type'].iloc[0], str):
                    needs_encoding = True
                    st.info("ℹ️ Auto-encoding categorical features...")
                    df_processed['protocol_type'] = df_processed['protocol_type'].map(protocol_type_map)
                    df_processed['service'] = df_processed['service'].map(service_map)
                    df_processed['flag'] = df_processed['flag'].map(flag_map)
            
            selected_model = st.selectbox(
                "Select model for batch prediction:",
                ["RandomForest", "GradientBoosting", "XGBoost", "AdaBoost", "SVM", "MLP", "Ensemble Voting"]
            )
            
            if st.button("🔮 Predict All", use_container_width=True):
                predictions = []
                confidences = []
                
                progress_bar = st.progress(0)
                status_text = st.empty()
                
                for idx, row in df_processed.iterrows():
                    progress = (idx + 1) / len(df_processed)
                    progress_bar.progress(progress)
                    status_text.text(f"Processing: {idx + 1}/{len(df_processed)}")
                    
                    input_array = np.array(row.values)
                    
                    if selected_model == "Ensemble Voting":
                        result = st.session_state.predictor.predict_ensemble(input_array)
                        confidence = result['ensemble_confidence'] if result['success'] else 0
                    else:
                        result = st.session_state.predictor.predict(input_array, selected_model)
                        confidence = result['confidence_anomaly'] if result['success'] else 0
                    
                    predictions.append(result['prediction'] if result['success'] else 'error')
                    confidences.append(confidence)
                
                status_text.text("Completed!")
                
                results_df = df.copy()
                results_df['Prediction'] = predictions
                results_df['Confidence'] = confidences
                
                st.subheader("Results")
                st.dataframe(results_df, use_container_width=True)
                
                st.subheader("Summary Statistics")
                col1, col2, col3 = st.columns(3)
                
                normal_count = sum(1 for p in predictions if p == 'normal')
                anomaly_count = sum(1 for p in predictions if p == 'anomaly')
                avg_confidence = np.mean([c for c in confidences if c > 0]) if any(c > 0 for c in confidences) else 0
                
                with col1:
                    st.metric("Normal Samples", normal_count)
                
                with col2:
                    st.metric("Anomaly Samples", anomaly_count)
                
                with col3:
                    st.metric("Avg Confidence", f"{avg_confidence*100:.2f}%")
                
                csv = results_df.to_csv(index=False)
                st.download_button(
                    "📥 Download Results as CSV",
                    csv,
                    "predictions.csv",
                    "text/csv",
                    use_container_width=True
                )

# ============================================================================
# MODEL INFO PAGE
# ============================================================================

elif page == "Model Info":
    st.header("ℹ️ Model Information")
    
    if not st.session_state.predictor:
        st.warning("⚠️ Please load models first from the Home page")
    else:
        st.subheader("Loaded Models")
        
        models = st.session_state.predictor.get_available_models()
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write(f"**Total Models:** {len(models)}")
            st.write("**Available Models:**")
            for model in models:
                st.write(f"  • {model}")
        
        with col2:
            st.write(f"**Total Features:** 41")
            st.write("**First 10 Features:**")
            for feature in REAL_FEATURE_NAMES[:10]:
                st.write(f"  • {feature}")
        
        st.markdown("---")
        st.subheader("All 41 Features")
        features_df = pd.DataFrame({
            'Feature': REAL_FEATURE_NAMES
        })
        st.dataframe(features_df, use_container_width=True)
        
        st.markdown("---")
        st.subheader("Feature Descriptions (NSL-KDD)")
        st.write("""
        **Basic Connection Features:**
        - duration: Length of connection in seconds
        - protocol_type: TCP, UDP, or ICMP
        - service: Destination service (HTTP, FTP, etc.)
        - flag: Connection status flag
        - src_bytes: Bytes sent from source to destination
        - dst_bytes: Bytes sent from destination to source
        
        **Suspicious Activity Indicators:**
        - land: Whether connection is from/to same host/port
        - wrong_fragment: Number of wrong fragments
        - urgent: Number of urgent packets
        - hot: Number of "hot" indicators
        - num_failed_logins: Number of failed login attempts
        - logged_in: Successfully logged in?
        
        **Statistical Features:**
        - count: Number of connections in 2-second window
        - srv_count: Number of connections with same destination service
        - serror_rate: Percentage of connections with SYN error
        - same_srv_rate: Percentage of connections to same service
        - diff_srv_rate: Percentage of connections to different services
        """)

# ============================================================================
# ABOUT PAGE
# ============================================================================

elif page == "About":
    st.header("ℹ️ About This System")
    
    st.subheader("IDS Adversarial Detection System")
    st.write("""
    This system demonstrates machine learning-based intrusion detection
    on the NSL-KDD dataset with adversarial robustness analysis.
    
    **Features:**
    - 6 different ML models for ensemble voting
    - Real NSL-KDD network flow features
    - Adversarial attack simulation (FGSM, PGD)
    - Defense mechanisms testing
    - Real-time prediction interface
    
    **Dataset:**
    - NSL-KDD network intrusion dataset
    - 41 network flow characteristics
    - Binary classification (Normal/Anomaly)
    """)
    
    st.subheader("How to Use")
    st.write("""
    1. **Load Models** - Load pre-trained models from Home page
    2. **Manual Testing** - Input network features manually
    3. **Batch Testing** - Upload CSV with multiple samples
    4. **View Info** - Check model and feature details
    
    **Prediction Output:**
    - Classification: Normal or Anomaly
    - Confidence score for anomaly
    - Individual model predictions (for ensemble)
    """)
    
    st.subheader("Sample Data")
    st.write("""
    Use **sample_realistic.csv** for batch predictions.
    It contains realistic NSL-KDD network samples with proper feature values.
    """)

# ============================================================================
# FOOTER
# ============================================================================

st.markdown("---")
st.markdown("""
    <div style='text-align: center'>
        <p>🛡️ IDS Adversarial Detection System | NSL-KDD Dataset</p>
        <p><small>For research and educational purposes</small></p>
    </div>
""", unsafe_allow_html=True)