import numpy as np
import pandas as pd
import warnings
warnings.filterwarnings('ignore')

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier, AdaBoostClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
import xgboost as xgb
from scipy.io import arff
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import json

class NSLKDDDataLoader:
    def __init__(self, train_path, test_path):
        self.train_path = train_path
        self.test_path = test_path
        self.label_encoders = {}
        self.scaler = StandardScaler()
        
    def load_arff(self, filepath):
        data, meta = arff.loadarff(filepath)
        df = pd.DataFrame(data)
        for col in df.columns:
            if df[col].dtype == 'object':
                df[col] = df[col].str.decode('utf-8')
        return df
    
    def preprocess(self, df_train, df_test):
        df_combined = pd.concat([df_train, df_test], ignore_index=True)
        
        categorical_cols = ['protocol_type', 'service', 'flag', 'land', 'logged_in', 'is_host_login', 'is_guest_login']
        
        for col in categorical_cols:
            if col in df_combined.columns:
                le = LabelEncoder()
                df_combined[col] = le.fit_transform(df_combined[col].astype(str))
                self.label_encoders[col] = le
        
        y_combined = df_combined['class'].map({'normal': 0, 'anomaly': 1})
        X_combined = df_combined.drop('class', axis=1)
        
        split_point = len(df_train)
        X_train = X_combined.iloc[:split_point]
        X_test = X_combined.iloc[split_point:]
        y_train = y_combined.iloc[:split_point]
        y_test = y_combined.iloc[split_point:]
        
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        return X_train_scaled, X_test_scaled, y_train.values, y_test.values, X_train.columns.tolist()
    
    def load_and_preprocess(self):
        df_train = self.load_arff(self.train_path)
        df_test = self.load_arff(self.test_path)
        return self.preprocess(df_train, df_test)

class IDSClassifierEnsemble:
    def __init__(self, random_state=42):
        self.models = {
            'RandomForest': RandomForestClassifier(n_estimators=200, max_depth=15, 
                                                    random_state=random_state, n_jobs=-1),
            'GradientBoosting': GradientBoostingClassifier(n_estimators=200, learning_rate=0.05, 
                                                           max_depth=7, random_state=random_state),
            'XGBoost': xgb.XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=7, 
                                         random_state=random_state, n_jobs=-1),
            'AdaBoost': AdaBoostClassifier(n_estimators=200, learning_rate=0.05, random_state=random_state),
            'SVM': SVC(kernel='rbf', C=100, probability=True, random_state=random_state),
            'MLP': MLPClassifier(hidden_layer_sizes=(256, 128, 64), learning_rate_init=0.001, 
                                max_iter=500, batch_size=32, random_state=random_state, early_stopping=True)
        }
        self.trained_models = {}
    
    def train_all(self, X_train, y_train):
        print("Training IDS Models...")
        for name, model in self.models.items():
            print(f"  Training {name}...", end=' ')
            model.fit(X_train, y_train)
            self.trained_models[name] = model
            print("✓")
    
    def predict(self, X, model_name='RandomForest'):
        return self.trained_models[model_name].predict(X)
    
    def predict_proba(self, X, model_name='RandomForest'):
        return self.trained_models[model_name].predict_proba(X)
    
    def evaluate_all(self, X_test, y_test):
        results = {}
        for name in self.trained_models.keys():
            y_pred = self.predict(X_test, name)
            y_pred_proba = self.predict_proba(X_test, name)[:, 1]
            
            results[name] = {
                'accuracy': accuracy_score(y_test, y_pred),
                'precision': precision_score(y_test, y_pred, zero_division=0),
                'recall': recall_score(y_test, y_pred, zero_division=0),
                'f1': f1_score(y_test, y_pred, zero_division=0),
                'auc_roc': roc_auc_score(y_test, y_pred_proba)
            }
        return results

class AdversarialAttackGenerator:
    def __init__(self, model, X_min=None, X_max=None):
        self.model = model
        self.X_min = X_min if X_min is not None else -np.inf
        self.X_max = X_max if X_max is not None else np.inf
    
    def fgsm(self, X, y, epsilon=0.1, model_name='RandomForest'):
        X_adv = X.copy().astype(np.float32)
        
        for i in range(len(X)):
            x = X[i:i+1].astype(np.float32)
            x_var = x.copy()
            
            try:
                pred_proba = self.model.predict_proba(x_var, model_name)
                pred_label = np.argmax(pred_proba[0])
                
                if pred_label == y[i]:
                    loss_grad = self._estimate_gradient(x_var, y[i], model_name)
                    x_adv = x_var + epsilon * np.sign(loss_grad)
                    x_adv = np.clip(x_adv, self.X_min, self.X_max)
                    X_adv[i] = x_adv[0]
            except:
                pass
        
        return X_adv
    
    def pgd(self, X, y, epsilon=0.1, step_size=0.02, num_steps=10, model_name='RandomForest'):
        X_adv = X.copy().astype(np.float32)
        X_orig = X.copy().astype(np.float32)
        
        for step in range(num_steps):
            for i in range(len(X)):
                x = X_adv[i:i+1].astype(np.float32)
                
                try:
                    pred_proba = self.model.predict_proba(x, model_name)
                    pred_label = np.argmax(pred_proba[0])
                    
                    if pred_label == y[i]:
                        loss_grad = self._estimate_gradient(x, y[i], model_name)
                        x_adv = x + step_size * np.sign(loss_grad)
                        
                        x_adv = np.clip(x_adv, X_orig[i:i+1] - epsilon, 
                                       X_orig[i:i+1] + epsilon)
                        x_adv = np.clip(x_adv, self.X_min, self.X_max)
                        X_adv[i] = x_adv[0]
                except:
                    pass
        
        return X_adv
    
    def _estimate_gradient(self, x, y_true, model_name='RandomForest', delta=0.001):
        grad = np.zeros_like(x, dtype=np.float32)
        
        for j in range(x.shape[1]):
            x_plus = x.copy()
            x_minus = x.copy()
            x_plus[0, j] += delta
            x_minus[0, j] -= delta
            
            try:
                pred_plus = self.model.predict_proba(x_plus, model_name)[0]
                pred_minus = self.model.predict_proba(x_minus, model_name)[0]
                
                loss_plus = -np.log(pred_plus[y_true] + 1e-10)
                loss_minus = -np.log(pred_minus[y_true] + 1e-10)
                
                grad[0, j] = (loss_plus - loss_minus) / (2 * delta)
            except:
                grad[0, j] = 0
        
        return grad

class RobustnessEvaluator:
    def __init__(self, ensemble, scaler):
        self.ensemble = ensemble
        self.scaler = scaler
    
    def evaluate_robustness(self, X_test, y_test, X_adv_fgsm, X_adv_pgd):
        results = {}
        
        for model_name in self.ensemble.trained_models.keys():
            y_pred_clean = self.ensemble.predict(X_test, model_name)
            y_pred_fgsm = self.ensemble.predict(X_adv_fgsm, model_name)
            y_pred_pgd = self.ensemble.predict(X_adv_pgd, model_name)
            
            results[model_name] = {
                'clean_accuracy': accuracy_score(y_test, y_pred_clean),
                'fgsm_accuracy': accuracy_score(y_test, y_pred_fgsm),
                'pgd_accuracy': accuracy_score(y_test, y_pred_pgd),
                'fgsm_asr': np.mean(y_pred_fgsm != y_pred_clean),
                'pgd_asr': np.mean(y_pred_pgd != y_pred_clean),
                'robustness_drop_fgsm': accuracy_score(y_test, y_pred_clean) - accuracy_score(y_test, y_pred_fgsm),
                'robustness_drop_pgd': accuracy_score(y_test, y_pred_clean) - accuracy_score(y_test, y_pred_pgd)
            }
        
        return results

class DefenseStrategy:
    def __init__(self, ensemble):
        self.ensemble = ensemble
        self.ensemble_voting = None
    
    def ensemble_voting(self, X):
        predictions = []
        for model_name in self.ensemble.trained_models.keys():
            pred = self.ensemble.predict(X, model_name)
            predictions.append(pred)
        predictions = np.array(predictions)
        return np.argmax(np.bincount(predictions.flatten().astype(int)))
    
    def defensive_distillation(self, X_test, y_test, temperature=3.0):
        votes = []
        for i in range(len(X_test)):
            x = X_test[i:i+1]
            model_probs = []
            
            for model_name in self.ensemble.trained_models.keys():
                proba = self.ensemble.predict_proba(x, model_name)[0]
                proba = np.power(proba, 1.0/temperature)
                proba = proba / np.sum(proba)
                model_probs.append(proba)
            
            avg_proba = np.mean(model_probs, axis=0)
            votes.append(np.argmax(avg_proba))
        
        return np.array(votes)
    
    def input_validation(self, X, percentile=95):
        X_validated = X.copy()
        for col in range(X.shape[1]):
            lower = np.percentile(X[:, col], 100 - percentile)
            upper = np.percentile(X[:, col], percentile)
            X_validated[:, col] = np.clip(X[:, col], lower, upper)
        return X_validated

def main():
    print("="*70)
    print("IDS ADVERSARIAL ATTACK AND DEFENSE ANALYSIS")
    print("="*70)
    
    data_loader = NSLKDDDataLoader(
        r'C:\Users\dhyan\Projects_All\4th_Year\7th_Sem\ML_in_Cyber\ids_dataset\KDDTrain+.arff',
        r'C:\Users\dhyan\Projects_All\4th_Year\7th_Sem\ML_in_Cyber\ids_dataset\KDDTest+.arff'
    )
    
    print("\nLoading and preprocessing data...")
    X_train, X_test, y_train, y_test, feature_names = data_loader.load_and_preprocess()
    print(f"Training set: {X_train.shape}, Testing set: {X_test.shape}")
    print(f"Class distribution - Train: {np.bincount(y_train)}")
    print(f"Class distribution - Test: {np.bincount(y_test)}")
    
    ensemble = IDSClassifierEnsemble()
    ensemble.train_all(X_train, y_train)
    
    print("\nEvaluating models on clean data...")
    clean_results = ensemble.evaluate_all(X_test, y_test)
    
    print("\n" + "="*70)
    print("CLEAN MODEL PERFORMANCE")
    print("="*70)
    for model, metrics in clean_results.items():
        print(f"\n{model}:")
        for metric, value in metrics.items():
            print(f"  {metric}: {value:.4f}")
    
    print("\n" + "="*70)
    print("GENERATING ADVERSARIAL EXAMPLES")
    print("="*70)
    
    X_min = X_test.min(axis=0)
    X_max = X_test.max(axis=0)
    
    attack_gen = AdversarialAttackGenerator(ensemble, X_min, X_max)
    
    print("\nGenerating FGSM attacks (epsilon=0.1)...", end=' ')
    X_adv_fgsm = attack_gen.fgsm(X_test, y_test, epsilon=0.1)
    print("✓")
    
    print("Generating PGD attacks (epsilon=0.1, steps=10)...", end=' ')
    X_adv_pgd = attack_gen.pgd(X_test, y_test, epsilon=0.1, step_size=0.02, num_steps=10)
    print("✓")
    
    print("\n" + "="*70)
    print("ROBUSTNESS EVALUATION")
    print("="*70)
    
    evaluator = RobustnessEvaluator(ensemble, data_loader.scaler)
    robustness = evaluator.evaluate_robustness(X_test, y_test, X_adv_fgsm, X_adv_pgd)
    
    for model, metrics in robustness.items():
        print(f"\n{model}:")
        print(f"  Clean Accuracy: {metrics['clean_accuracy']:.4f}")
        print(f"  FGSM Accuracy: {metrics['fgsm_accuracy']:.4f} (Drop: {metrics['robustness_drop_fgsm']:.4f})")
        print(f"  PGD Accuracy: {metrics['pgd_accuracy']:.4f} (Drop: {metrics['robustness_drop_pgd']:.4f})")
        print(f"  FGSM ASR: {metrics['fgsm_asr']:.4f}")
        print(f"  PGD ASR: {metrics['pgd_asr']:.4f}")
    
    print("\n" + "="*70)
    print("DEFENSE MECHANISMS")
    print("="*70)
    
    defender = DefenseStrategy(ensemble)
    
    print("\nApplying Ensemble Voting Defense...")
    defended_fgsm_votes = []
    for i in range(len(X_adv_fgsm)):
        pred = defender.ensemble_voting(X_adv_fgsm[i:i+1])
        defended_fgsm_votes.append(pred)
    defended_fgsm = np.array(defended_fgsm_votes)
    
    defended_pgd_votes = []
    for i in range(len(X_adv_pgd)):
        pred = defender.ensemble_voting(X_adv_pgd[i:i+1])
        defended_pgd_votes.append(pred)
    defended_pgd = np.array(defended_pgd_votes)
    
    ensemble_defense_acc_fgsm = accuracy_score(y_test, defended_fgsm)
    ensemble_defense_acc_pgd = accuracy_score(y_test, defended_pgd)
    
    print(f"Ensemble Voting - FGSM Accuracy: {ensemble_defense_acc_fgsm:.4f}")
    print(f"Ensemble Voting - PGD Accuracy: {ensemble_defense_acc_pgd:.4f}")
    
    print("\nApplying Defensive Distillation...")
    distilled_fgsm = defender.defensive_distillation(X_adv_fgsm, y_test, temperature=3.0)
    distilled_pgd = defender.defensive_distillation(X_adv_pgd, y_test, temperature=3.0)
    
    distilled_acc_fgsm = accuracy_score(y_test, distilled_fgsm)
    distilled_acc_pgd = accuracy_score(y_test, distilled_pgd)
    
    print(f"Defensive Distillation - FGSM Accuracy: {distilled_acc_fgsm:.4f}")
    print(f"Defensive Distillation - PGD Accuracy: {distilled_acc_pgd:.4f}")
    
    print("\nApplying Input Validation Defense...")
    X_adv_fgsm_validated = defender.input_validation(X_adv_fgsm, percentile=95)
    X_adv_pgd_validated = defender.input_validation(X_adv_pgd, percentile=95)
    
    validated_fgsm_preds = ensemble.predict(X_adv_fgsm_validated, 'RandomForest')
    validated_pgd_preds = ensemble.predict(X_adv_pgd_validated, 'RandomForest')
    
    validated_acc_fgsm = accuracy_score(y_test, validated_fgsm_preds)
    validated_acc_pgd = accuracy_score(y_test, validated_pgd_preds)
    
    print(f"Input Validation - FGSM Accuracy: {validated_acc_fgsm:.4f}")
    print(f"Input Validation - PGD Accuracy: {validated_acc_pgd:.4f}")
    
    print("\n" + "="*70)
    print("COMPREHENSIVE SUMMARY")
    print("="*70)
    
    summary = {
        'timestamp': datetime.now().isoformat(),
        'dataset': 'NSL-KDD',
        'models_trained': list(ensemble.trained_models.keys()),
        'clean_baseline': clean_results,
        'adversarial_robustness': robustness,
        'defense_results': {
            'ensemble_voting': {
                'fgsm_accuracy': float(ensemble_defense_acc_fgsm),
                'pgd_accuracy': float(ensemble_defense_acc_pgd)
            },
            'defensive_distillation': {
                'fgsm_accuracy': float(distilled_acc_fgsm),
                'pgd_accuracy': float(distilled_acc_pgd)
            },
            'input_validation': {
                'fgsm_accuracy': float(validated_acc_fgsm),
                'pgd_accuracy': float(validated_acc_pgd)
            }
        }
    }
    
    with open('ids_adversarial_results.json', 'w') as f:
        json.dump(summary, f, indent=2, default=str)
    
    print("\n✓ Results saved to 'ids_adversarial_results.json'")
    print("\n" + "="*70)

if __name__ == '__main__':
    main()