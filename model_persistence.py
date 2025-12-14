"""
Model Persistence Module
Saves and loads trained models as pickle files for production use
"""

import pickle
import os
import json
from datetime import datetime
from pathlib import Path

class ModelPersistence:
    """Save and load models for production deployment"""
    
    def __init__(self, model_dir="saved_models"):
        """
        Initialize model persistence
        
        Args:
            model_dir: Directory to save/load models
        """
        self.model_dir = model_dir
        self.metadata_file = os.path.join(model_dir, "models_metadata.json")
        
        # Create directory if it doesn't exist
        os.makedirs(model_dir, exist_ok=True)
    
    def save_models(self, ensemble, scaler, feature_names, description=""):
        """
        Save trained models and preprocessing objects
        
        Args:
            ensemble: IDSClassifierEnsemble object with trained models
            scaler: StandardScaler object
            feature_names: List of feature names
            description: Optional description of the models
        
        Returns:
            dict: Information about saved models
        """
        
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        
        print(f"\n{'='*60}")
        print(f"SAVING MODELS")
        print(f"{'='*60}\n")
        
        saved_info = {
            'timestamp': datetime.now().isoformat(),
            'description': description,
            'models': {}
        }
        
        # Save each individual model
        print("Saving individual models...")
        for model_name, model in ensemble.trained_models.items():
            model_path = os.path.join(self.model_dir, f"{model_name}_{timestamp}.pkl")
            
            try:
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                
                print(f"  ✓ {model_name}: {model_path}")
                saved_info['models'][model_name] = {
                    'path': model_path,
                    'filename': os.path.basename(model_path),
                    'size_kb': os.path.getsize(model_path) / 1024
                }
            except Exception as e:
                print(f"  ✗ {model_name}: {str(e)}")
        
        # Save scaler
        print("\nSaving preprocessor...")
        scaler_path = os.path.join(self.model_dir, f"scaler_{timestamp}.pkl")
        try:
            with open(scaler_path, 'wb') as f:
                pickle.dump(scaler, f)
            print(f"  ✓ StandardScaler: {scaler_path}")
            saved_info['scaler'] = {
                'path': scaler_path,
                'filename': os.path.basename(scaler_path),
                'size_kb': os.path.getsize(scaler_path) / 1024
            }
        except Exception as e:
            print(f"  ✗ StandardScaler: {str(e)}")
        
        # Save feature names
        print("\nSaving feature information...")
        features_path = os.path.join(self.model_dir, f"features_{timestamp}.json")
        try:
            with open(features_path, 'w') as f:
                json.dump({'feature_names': feature_names}, f, indent=2)
            print(f"  ✓ Features: {features_path}")
            saved_info['features'] = {
                'path': features_path,
                'filename': os.path.basename(features_path),
                'num_features': len(feature_names)
            }
        except Exception as e:
            print(f"  ✗ Features: {str(e)}")
        
        # Save metadata
        self._save_metadata(saved_info, timestamp)
        
        print(f"\n{'='*60}")
        print(f"✓ MODELS SAVED SUCCESSFULLY")
        print(f"{'='*60}")
        print(f"Location: {self.model_dir}/")
        print(f"Timestamp: {timestamp}")
        print(f"Models saved: {len(saved_info['models'])}")
        
        return saved_info
    
    def load_latest_models(self):
        """
        Load the most recently saved models
        
        Returns:
            dict: Contains 'models', 'scaler', 'features', and 'metadata'
        """
        
        print(f"\n{'='*60}")
        print(f"LOADING MODELS")
        print(f"{'='*60}\n")
        
        # Read metadata
        if not os.path.exists(self.metadata_file):
            print("✗ No saved models found")
            return None
        
        with open(self.metadata_file, 'r') as f:
            metadata = json.load(f)
        
        # Get latest timestamp
        timestamps = sorted(metadata.keys(), reverse=True)
        if not timestamps:
            print("✗ No saved models found")
            return None
        
        latest_timestamp = timestamps[0]
        latest_info = metadata[latest_timestamp]
        
        print(f"Loading models from: {latest_timestamp}")
        print(f"Description: {latest_info.get('description', 'N/A')}\n")
        
        loaded_data = {
            'models': {},
            'scaler': None,
            'features': None,
            'metadata': latest_info
        }
        
        # Load models
        print("Loading individual models...")
        for model_name, info in latest_info['models'].items():
            try:
                with open(info['path'], 'rb') as f:
                    model = pickle.load(f)
                loaded_data['models'][model_name] = model
                print(f"  ✓ {model_name}")
            except Exception as e:
                print(f"  ✗ {model_name}: {str(e)}")
        
        # Load scaler
        print("\nLoading preprocessor...")
        try:
            with open(latest_info['scaler']['path'], 'rb') as f:
                scaler = pickle.load(f)
            loaded_data['scaler'] = scaler
            print(f"  ✓ StandardScaler")
        except Exception as e:
            print(f"  ✗ StandardScaler: {str(e)}")
        
        # Load features
        print("\nLoading feature information...")
        try:
            with open(latest_info['features']['path'], 'r') as f:
                features_info = json.load(f)
            loaded_data['features'] = features_info['feature_names']
            print(f"  ✓ Features ({len(loaded_data['features'])} features)")
        except Exception as e:
            print(f"  ✗ Features: {str(e)}")
        
        print(f"\n{'='*60}")
        print(f"✓ MODELS LOADED SUCCESSFULLY")
        print(f"{'='*60}")
        print(f"Models loaded: {len(loaded_data['models'])}")
        
        return loaded_data
    
    def load_specific_models(self, timestamp):
        """
        Load models from a specific timestamp
        
        Args:
            timestamp: Timestamp string (format: YYYYMMDD_HHMMSS)
        
        Returns:
            dict: Contains loaded models, scaler, and features
        """
        
        if not os.path.exists(self.metadata_file):
            print(f"✗ No saved models found")
            return None
        
        with open(self.metadata_file, 'r') as f:
            metadata = json.load(f)
        
        if timestamp not in metadata:
            print(f"✗ No models found for timestamp: {timestamp}")
            print(f"Available timestamps: {list(metadata.keys())}")
            return None
        
        info = metadata[timestamp]
        
        loaded_data = {
            'models': {},
            'scaler': None,
            'features': None,
            'metadata': info
        }
        
        # Load models
        for model_name, model_info in info['models'].items():
            try:
                with open(model_info['path'], 'rb') as f:
                    model = pickle.load(f)
                loaded_data['models'][model_name] = model
            except Exception as e:
                print(f"✗ Failed to load {model_name}: {str(e)}")
        
        # Load scaler and features similarly
        try:
            with open(info['scaler']['path'], 'rb') as f:
                loaded_data['scaler'] = pickle.load(f)
        except Exception as e:
            print(f"✗ Failed to load scaler: {str(e)}")
        
        try:
            with open(info['features']['path'], 'r') as f:
                features_info = json.load(f)
            loaded_data['features'] = features_info['feature_names']
        except Exception as e:
            print(f"✗ Failed to load features: {str(e)}")
        
        return loaded_data
    
    def list_saved_models(self):
        """List all saved model timestamps"""
        
        if not os.path.exists(self.metadata_file):
            print("No saved models found")
            return []
        
        with open(self.metadata_file, 'r') as f:
            metadata = json.load(f)
        
        print(f"\nSaved Models ({len(metadata)} sets):")
        print("="*60)
        
        for timestamp in sorted(metadata.keys(), reverse=True):
            info = metadata[timestamp]
            print(f"\nTimestamp: {timestamp}")
            print(f"Description: {info.get('description', 'N/A')}")
            print(f"Models: {len(info['models'])}")
            print(f"  - {', '.join(info['models'].keys())}")
        
        return list(metadata.keys())
    
    def _save_metadata(self, saved_info, timestamp):
        """Save metadata about saved models"""
        
        # Load existing metadata
        metadata = {}
        if os.path.exists(self.metadata_file):
            with open(self.metadata_file, 'r') as f:
                metadata = json.load(f)
        
        # Add new entry
        metadata[timestamp] = {
            'timestamp': saved_info['timestamp'],
            'description': saved_info['description'],
            'models': saved_info['models'],
            'scaler': saved_info['scaler'],
            'features': saved_info['features']
        }
        
        # Save metadata
        with open(self.metadata_file, 'w') as f:
            json.dump(metadata, f, indent=2)

class PredictionInterface:
    """Interface for making predictions with loaded models"""
    
    def __init__(self, loaded_data):
        """
        Initialize prediction interface
        
        Args:
            loaded_data: Dict from ModelPersistence.load_latest_models()
        """
        self.models = loaded_data['models']
        self.scaler = loaded_data['scaler']
        self.features = loaded_data['features']
    
    def predict(self, input_data, model_name='RandomForest'):
        """
        Make prediction on input data
        
        Args:
            input_data: numpy array or list of features (must match training features)
            model_name: Name of model to use
        
        Returns:
            dict: Prediction results
        """
        
        import numpy as np
        
        if model_name not in self.models:
            return {
                'error': f"Model '{model_name}' not found",
                'available_models': list(self.models.keys())
            }
        
        try:
            # Ensure input is array
            input_array = np.array(input_data).reshape(1, -1)
            
            # Scale input
            input_scaled = self.scaler.transform(input_array)
            
            # Get model
            model = self.models[model_name]
            
            # Make prediction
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
        """
        Make prediction using ensemble voting
        
        Args:
            input_data: numpy array or list of features
        
        Returns:
            dict: Ensemble prediction results
        """
        
        import numpy as np
        
        predictions = []
        confidences = []
        
        for model_name, model in self.models.items():
            try:
                input_array = np.array(input_data).reshape(1, -1)
                input_scaled = self.scaler.transform(input_array)
                
                pred = model.predict(input_scaled)[0]
                prob = model.predict_proba(input_scaled)[0]
                
                predictions.append(pred)
                confidences.append(prob[1])  # anomaly confidence
            
            except Exception as e:
                print(f"Error with {model_name}: {str(e)}")
        
        # Ensemble voting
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
        """Get list of available models"""
        return list(self.models.keys())

if __name__ == "__main__":
    print("="*60)
    print("Model Persistence Module")
    print("="*60)
    print("\nUsage in your code:")
    print("\n# Saving models after training:")
    print("persistence = ModelPersistence('saved_models')")
    print("persistence.save_models(ensemble, scaler, feature_names)")
    print("\n# Loading models for prediction:")
    print("loaded = persistence.load_latest_models()")
    print("predictor = PredictionInterface(loaded)")
    print("result = predictor.predict(input_data, 'RandomForest')")