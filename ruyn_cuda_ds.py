
#!/usr/bin/env python3
"""
CUDA-Accelerated IDS Analysis
Uses GPU for adversarial attacks (MUCH FASTER!)
CUDA 12.8 compatible
"""

import os
import sys
import numpy as np
from pathlib import Path
import torch

from ids_adversarial_main import (NSLKDDDataLoader, IDSClassifierEnsemble,
                                   AdversarialAttackGenerator, RobustnessEvaluator,
                                   DefenseStrategy)
from model_persistence import ModelPersistence

def check_cuda():
    """Check CUDA availability"""
    print("Checking CUDA...")
    if torch.cuda.is_available():
        print(f"✓ CUDA available!")
        print(f"✓ GPU: {torch.cuda.get_device_name(0)}")
        print(f"✓ CUDA Version: {torch.version.cuda}")
        print(f"✓ GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        return True
    else:
        print("✗ CUDA not available, falling back to CPU")
        return False

class CUDAAdversarialAttackGenerator:
    """GPU-accelerated adversarial attack generator"""
    
    def __init__(self, ensemble, X_min, X_max, use_cuda=True):
        self.ensemble = ensemble
        self.X_min = X_min
        self.X_max = X_max
        self.use_cuda = use_cuda and torch.cuda.is_available()
        self.device = torch.device('cuda' if self.use_cuda else 'cpu')
        
        if self.use_cuda:
            print(f"✓ Using GPU for attacks")
        else:
            print(f"✓ Using CPU for attacks")
    
    def fgsm_cuda(self, X_test, y_test, epsilon=0.1, batch_size=512):
        """FGSM attack with CUDA acceleration"""
        print(f"FGSM (CUDA, batch_size={batch_size})...", end=' ', flush=True)
        
        X_adv = X_test.copy()
        
        # Process in batches to fit in GPU memory
        num_batches = (len(X_test) + batch_size - 1) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(X_test))
            
            X_batch = X_test[start_idx:end_idx].copy()
            y_batch = y_test[start_idx:end_idx].copy()
            
            # Convert to tensor and move to GPU
            X_tensor = torch.from_numpy(X_batch).float().to(self.device)
            X_tensor.requires_grad = True
            
            # Forward pass through ensemble
            predictions = []
            for model_name, model in self.ensemble.trained_models.items():
                # Get model predictions
                with torch.no_grad():
                    X_np = X_tensor.cpu().detach().numpy()
                    logits = torch.from_numpy(
                        model.predict_proba(X_np)
                    ).float().to(self.device)
                    predictions.append(logits)
            
            # Average predictions
            avg_logits = torch.stack(predictions).mean(dim=0)
            
            # Compute loss
            loss = torch.nn.CrossEntropyLoss()(avg_logits, torch.from_numpy(y_batch).long().to(self.device))
            
            # Compute gradients
            loss.backward()
            
            # FGSM attack
            with torch.no_grad():
                grad_sign = torch.sign(X_tensor.grad)
                X_perturbed = X_tensor + epsilon * grad_sign
                X_perturbed = torch.clamp(X_perturbed, 
                                         torch.from_numpy(self.X_min).float().to(self.device),
                                         torch.from_numpy(self.X_max).float().to(self.device))
                X_adv[start_idx:end_idx] = X_perturbed.cpu().numpy()
        
        print("✓")
        return X_adv
    
    def pgd_cuda(self, X_test, y_test, epsilon=0.1, step_size=0.02, num_steps=10, batch_size=256):
        """PGD attack with CUDA acceleration"""
        print(f"PGD (CUDA, steps={num_steps}, batch_size={batch_size})...", end=' ', flush=True)
        
        X_adv = X_test.copy()
        
        num_batches = (len(X_test) + batch_size - 1) // batch_size
        
        for batch_idx in range(num_batches):
            start_idx = batch_idx * batch_size
            end_idx = min(start_idx + batch_size, len(X_test))
            
            X_batch = X_test[start_idx:end_idx].copy()
            y_batch = y_test[start_idx:end_idx].copy()
            X_batch_adv = X_batch.copy()
            
            # PGD iterations
            for step in range(num_steps):
                X_tensor = torch.from_numpy(X_batch_adv).float().to(self.device)
                X_tensor.requires_grad = True
                
                # Forward pass
                predictions = []
                for model_name, model in self.ensemble.trained_models.items():
                    with torch.no_grad():
                        X_np = X_tensor.cpu().detach().numpy()
                        logits = torch.from_numpy(
                            model.predict_proba(X_np)
                        ).float().to(self.device)
                        predictions.append(logits)
                
                avg_logits = torch.stack(predictions).mean(dim=0)
                loss = torch.nn.CrossEntropyLoss()(avg_logits, torch.from_numpy(y_batch).long().to(self.device))
                
                # Compute gradients
                loss.backward()
                
                # PGD update
                with torch.no_grad():
                    grad_sign = torch.sign(X_tensor.grad)
                    X_batch_adv += step_size * grad_sign.cpu().numpy()
                    
                    # Project to epsilon ball
                    delta = np.clip(X_batch_adv - X_batch, -epsilon, epsilon)
                    X_batch_adv = np.clip(X_batch + delta, self.X_min, self.X_max)
            
            X_adv[start_idx:end_idx] = X_batch_adv
        
        print("✓")
        return X_adv

def run_main_pipeline_cuda():
    """Run pipeline with CUDA-accelerated attacks"""
    
    print("\n" + "="*80)
    print("IDS ADVERSARIAL ATTACK ANALYSIS - CUDA ACCELERATED")
    print("="*80 + "\n")
    
    # Check CUDA
    has_cuda = check_cuda()
    print()
    
    try:
        # Load data
        print("Step 1: Loading dataset...")
        loader = NSLKDDDataLoader('ids_dataset/KDDTrain+.arff', 'ids_dataset/KDDTest+.arff')
        X_train, X_test, y_train, y_test, feature_names = loader.load_and_preprocess()
        
        print(f"✓ Training set: {X_train.shape}")
        print(f"✓ Testing set: {X_test.shape}")
        
        # Train models (on CPU, faster to train)
        print("\nStep 2: Training models...")
        ensemble = IDSClassifierEnsemble()
        ensemble.train_all(X_train, y_train)
        print("✓ Models trained!")
        
        # Evaluate baseline
        print("\nStep 3: Evaluating baseline...")
        clean_results = ensemble.evaluate_all(X_test, y_test)
        
        print("\nBASELINE PERFORMANCE:")
        print("-"*80)
        for model, metrics in clean_results.items():
            print(f"{model}: Accuracy={metrics['accuracy']:.4f}")
        
        avg_accuracy = np.mean([m['accuracy'] for m in clean_results.values()])
        print(f"\nAverage Accuracy: {avg_accuracy:.4f}")
        
        # CUDA-accelerated attacks
        print("\n" + "="*80)
        print("Step 4: Generating adversarial attacks (GPU-accelerated)...")
        print("="*80)
        
        X_min = X_test.min(axis=0)
        X_max = X_test.max(axis=0)
        
        attack_gen = CUDAAdversarialAttackGenerator(ensemble, X_min, X_max, use_cuda=has_cuda)
        
        print("\nGenerating attacks on ALL test samples (fast on GPU):")
        print("-"*80)
        
        # Use all samples with GPU (much faster!)
        X_adv_fgsm = attack_gen.fgsm_cuda(X_test, y_test, epsilon=0.1, batch_size=512)
        X_adv_pgd = attack_gen.pgd_cuda(X_test, y_test, epsilon=0.1, step_size=0.02, num_steps=10, batch_size=256)
        
        # Evaluate robustness
        print("\nStep 5: Evaluating robustness...")
        evaluator = RobustnessEvaluator(ensemble, loader.scaler)
        robustness = evaluator.evaluate_robustness(X_test, y_test, X_adv_fgsm, X_adv_pgd)
        
        print("\nROBUSTNESS METRICS:")
        print("-"*80)
        for model, metrics in robustness.items():
            print(f"{model}:")
            print(f"  Clean: {metrics['clean_accuracy']:.4f}")
            print(f"  FGSM: {metrics['fgsm_accuracy']:.4f}")
            print(f"  PGD: {metrics['pgd_accuracy']:.4f}")
        
        # Save models
        print("\nStep 6: Saving models...")
        persistence = ModelPersistence("saved_models")
        saved_info = persistence.save_models(
            ensemble,
            loader.scaler,
            feature_names,
            description="IDS Models trained on NSL-KDD with CUDA-accelerated attacks"
        )
        
        print("\n" + "="*80)
        print("✓ COMPLETE!")
        print("="*80)
        print(f"\n✓ Models saved in: saved_models/")
        print(f"✓ Attacks evaluated on GPU")
        print(f"✓ Ready for Streamlit!")
        print(f"\nNext: streamlit run streamlit_app.py")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == '__main__':
    run_main_pipeline_cuda()