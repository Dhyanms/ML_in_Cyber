#ids_advanced_attacks.py
import numpy as np
from scipy.optimize import minimize
import warnings
warnings.filterwarnings('ignore')

class AdvancedAdversarialAttacks:
    def __init__(self, model, feature_bounds=None):
        self.model = model
        self.feature_bounds = feature_bounds
    
    def carlini_wagner(self, X, y, model_name='RandomForest', c=0.1, max_iter=100, learning_rate=0.01):
        """
        Carlini & Wagner L2 attack
        Generates adversarial examples by optimizing perturbations
        """
        X_adv = X.copy().astype(np.float32)
        
        for i in range(len(X)):
            x_orig = X[i:i+1].astype(np.float32)
            
            def loss_function(delta):
                x_adv_candidate = x_orig + delta.reshape(1, -1).astype(np.float32)
                
                if self.feature_bounds is not None:
                    x_adv_candidate = np.clip(x_adv_candidate, 
                                             self.feature_bounds[:, 0], 
                                             self.feature_bounds[:, 1])
                
                try:
                    pred_proba = self.model.predict_proba(x_adv_candidate, model_name)
                    pred_label = np.argmax(pred_proba[0])
                    
                    if pred_label == y[i]:
                        loss = -np.log(pred_proba[0, y[i]] + 1e-10)
                    else:
                        loss = np.log(pred_proba[0, 1 - y[i]] + 1e-10)
                    
                    l2_dist = np.sum(delta ** 2)
                    total_loss = l2_dist + c * loss
                    
                    return total_loss
                except:
                    return 1e10
            
            delta_init = np.zeros(X[i].shape[0])
            result = minimize(loss_function, delta_init, method='Adam', 
                            options={'maxiter': max_iter, 'learning_rate': learning_rate})
            
            delta_opt = result.x.reshape(1, -1).astype(np.float32)
            x_adv_opt = x_orig + delta_opt
            
            if self.feature_bounds is not None:
                x_adv_opt = np.clip(x_adv_opt, 
                                   self.feature_bounds[:, 0], 
                                   self.feature_bounds[:, 1])
            
            X_adv[i] = x_adv_opt[0]
        
        return X_adv
    
    def deepfool(self, X, y, model_name='RandomForest', overshoot=0.02, max_iter=50):
        """
        DeepFool attack - finds minimal adversarial perturbation
        """
        X_adv = X.copy().astype(np.float32)
        
        for i in range(len(X)):
            x = X[i:i+1].astype(np.float32)
            x_adv = x.copy()
            
            for iteration in range(max_iter):
                try:
                    pred_proba = self.model.predict_proba(x_adv, model_name)
                    pred_label = np.argmax(pred_proba[0])
                    
                    if pred_label != y[i]:
                        break
                    
                    grad = self._estimate_gradient_batch(x_adv, y[i], model_name, delta=0.001)
                    
                    if np.linalg.norm(grad) < 1e-10:
                        break
                    
                    grad_norm = np.linalg.norm(grad)
                    perturbation = (grad / (grad_norm + 1e-10))
                    perturbation_magnitude = 1.0 / (grad_norm + 1e-10)
                    
                    x_adv = x_adv + overshoot * perturbation_magnitude * perturbation
                    
                    if self.feature_bounds is not None:
                        x_adv = np.clip(x_adv, 
                                       self.feature_bounds[:, 0], 
                                       self.feature_bounds[:, 1])
                    
                except:
                    break
            
            X_adv[i] = x_adv[0]
        
        return X_adv
    
    def jsma(self, X, y, model_name='RandomForest', theta=0.1, gamma=0.1, max_features=None):
        """
        Jacobian Saliency Map Attack - targets specific features
        """
        X_adv = X.copy().astype(np.float32)
        
        if max_features is None:
            max_features = X.shape[1] // 10
        
        for i in range(len(X)):
            x = X[i:i+1].astype(np.float32)
            x_adv = x.copy()
            
            for _ in range(max_features):
                try:
                    pred_proba = self.model.predict_proba(x_adv, model_name)
                    pred_label = np.argmax(pred_proba[0])
                    
                    if pred_label != y[i]:
                        break
                    
                    jacobian = self._compute_jacobian(x_adv, model_name)
                    
                    target_class = 1 - y[i]
                    saliency = jacobian[target_class] * (-jacobian[y[i]])
                    
                    saliency = np.maximum(0, saliency[0])
                    
                    if np.sum(saliency) == 0:
                        break
                    
                    max_idx = np.argmax(saliency)
                    
                    if np.abs(gamma) < 1e-10:
                        break
                    
                    x_adv[0, max_idx] += np.sign(jacobian[target_class, 0, max_idx]) * gamma
                    
                    if self.feature_bounds is not None:
                        x_adv[0, max_idx] = np.clip(x_adv[0, max_idx],
                                                    self.feature_bounds[max_idx, 0],
                                                    self.feature_bounds[max_idx, 1])
                    
                except:
                    break
            
            X_adv[i] = x_adv[0]
        
        return X_adv
    
    def _estimate_gradient_batch(self, x, y_true, model_name='RandomForest', delta=0.001):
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
    
    def _compute_jacobian(self, x, model_name='RandomForest', delta=0.001):
        """Compute Jacobian matrix of model output w.r.t input"""
        jacobian = np.zeros((2, x.shape[0], x.shape[1]))
        
        try:
            pred_center = self.model.predict_proba(x, model_name)[0]
            
            for i in range(x.shape[1]):
                x_plus = x.copy()
                x_plus[0, i] += delta
                
                try:
                    pred_plus = self.model.predict_proba(x_plus, model_name)[0]
                    jacobian[:, 0, i] = (pred_plus - pred_center) / delta
                except:
                    jacobian[:, 0, i] = 0
        except:
            pass
        
        return jacobian

class EvasionTechniques:
    def __init__(self, feature_importance=None):
        self.feature_importance = feature_importance
    
    def gradient_masking_evasion(self, X_adv, feature_sensitivity=None):
        """
        Evades detection by targeting less sensitive features
        """
        if feature_sensitivity is None:
            feature_sensitivity = np.ones(X_adv.shape[1])
        
        X_evaded = X_adv.copy()
        
        sensitivity_norm = feature_sensitivity / (np.max(feature_sensitivity) + 1e-10)
        perturbation_mask = 1.0 - sensitivity_norm
        
        X_evaded = X_adv * (1 - perturbation_mask * 0.5)
        
        return X_evaded
    
    def feature_squeezing(self, X, bit_depth=8):
        """
        Defense technique: reduces feature precision to remove adversarial noise
        """
        X_squeezed = X.copy()
        
        max_val = np.max(np.abs(X))
        X_normalized = X / (max_val + 1e-10)
        
        X_quantized = np.round(X_normalized * ((2 ** bit_depth) - 1)) / ((2 ** bit_depth) - 1)
        
        X_squeezed = X_quantized * max_val
        
        return X_squeezed
    
    def spatial_smoothing(self, X, kernel_size=3):
        """
        Spatial smoothing defense
        """
        X_smoothed = X.copy()
        
        for i in range(X.shape[0]):
            for j in range(max(0, i - kernel_size // 2), 
                          min(X.shape[0], i + kernel_size // 2 + 1)):
                X_smoothed[i] = np.mean(X[j:j+1], axis=0)
        
        return X_smoothed
    
    def noise_augmentation_defense(self, X, noise_level=0.05):
        """
        Defensive technique: add random noise during training/inference
        """
        noise = np.random.normal(0, noise_level, X.shape)
        X_augmented = X + noise
        return X_augmented

class TransferabilityAnalysis:
    def __init__(self, ensemble):
        self.ensemble = ensemble
    
    def analyze_transferability(self, X_adv, y_true, attack_type='FGSM'):
        """
        Analyze how adversarial examples transfer between models
        """
        transfer_matrix = np.zeros((len(self.ensemble.trained_models), 
                                   len(self.ensemble.trained_models)))
        
        model_names = list(self.ensemble.trained_models.keys())
        
        for i, source_model in enumerate(model_names):
            source_pred = self.ensemble.predict(X_adv, source_model)
            
            for j, target_model in enumerate(model_names):
                target_pred = self.ensemble.predict(X_adv, target_model)
                
                misclassification_rate = np.mean(source_pred != target_pred)
                transfer_matrix[i, j] = misclassification_rate
        
        return transfer_matrix, model_names
    
    def compute_adversarial_statistics(self, X_original, X_adv_fgsm, X_adv_pgd):
        """
        Compute statistics about adversarial examples
        """
        stats = {
            'fgsm': {},
            'pgd': {}
        }
        
        fgsm_pert = np.abs(X_adv_fgsm - X_original)
        pgd_pert = np.abs(X_adv_pgd - X_original)
        
        stats['fgsm']['mean_perturbation'] = np.mean(fgsm_pert)
        stats['fgsm']['max_perturbation'] = np.max(fgsm_pert)
        stats['fgsm']['std_perturbation'] = np.std(fgsm_pert)
        stats['fgsm']['l2_norm'] = np.mean(np.linalg.norm(fgsm_pert, axis=1))
        stats['fgsm']['linf_norm'] = np.mean(np.max(fgsm_pert, axis=1))
        stats['fgsm']['num_perturbed_features'] = np.mean(np.sum(fgsm_pert > 0, axis=1))
        
        stats['pgd']['mean_perturbation'] = np.mean(pgd_pert)
        stats['pgd']['max_perturbation'] = np.max(pgd_pert)
        stats['pgd']['std_perturbation'] = np.std(pgd_pert)
        stats['pgd']['l2_norm'] = np.mean(np.linalg.norm(pgd_pert, axis=1))
        stats['pgd']['linf_norm'] = np.mean(np.max(pgd_pert, axis=1))
        stats['pgd']['num_perturbed_features'] = np.mean(np.sum(pgd_pert > 0, axis=1))
        
        return stats

class RobustnessMetrics:
    @staticmethod
    def certified_robustness(predictions_clean, predictions_perturbed, epsilon=0.1):
        """
        Compute certified robustness bounds
        """
        consistent = np.sum(predictions_clean == predictions_perturbed)
        total = len(predictions_clean)
        
        return consistent / total, epsilon
    
    @staticmethod
    def perturbation_budget_analysis(X_original, X_adv, epsilon_range):
        """
        Analyze robustness under different perturbation budgets
        """
        perturbations = np.abs(X_adv - X_original)
        max_pert = np.max(perturbations, axis=1)
        
        results = {}
        for epsilon in epsilon_range:
            within_budget = np.sum(max_pert <= epsilon)
            results[epsilon] = within_budget / len(X_original)
        
        return results
    
    @staticmethod
    def adversarial_confidence(predictions_clean, predictions_adv):
        """
        Measure confidence drop under adversarial examples
        """
        confidence_drop = predictions_clean - predictions_adv
        return np.mean(confidence_drop), np.std(confidence_drop)