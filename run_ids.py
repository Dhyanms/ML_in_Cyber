#!/usr/bin/env python3
"""
Enhanced IDS Analysis with Model Persistence
Runs the pipeline and saves trained models for production use
"""

import os
import sys
import numpy as np
from pathlib import Path

from ids_adversarial_main import (NSLKDDDataLoader, IDSClassifierEnsemble,
                                   AdversarialAttackGenerator, RobustnessEvaluator,
                                   DefenseStrategy)
from model_persistence import ModelPersistence

def check_dependencies():
    """Check if all required packages are installed"""
    required_packages = {
        'numpy': 'numpy',
        'pandas': 'pandas',
        'sklearn': 'scikit-learn',
        'scipy': 'scipy',
        'xgboost': 'xgboost',
        'matplotlib': 'matplotlib',
        'seaborn': 'seaborn'
    }
    
    print("Checking dependencies...")
    missing = []
    
    for import_name, package_name in required_packages.items():
        try:
            __import__(import_name)
        except ImportError:
            missing.append(package_name)
    
    if missing:
        print(f"\n✗ Missing packages: {', '.join(missing)}")
        print(f"\nInstall with: pip install {' '.join(missing)}")
        return False
    
    print("✓ All dependencies installed\n")
    return True

def check_dataset():
    """Verify dataset files exist"""
    dataset_files = [
        'ids_dataset/KDDTrain+.arff',
        'ids_dataset/KDDTest+.arff'
    ]
    
    print("Checking dataset files...")
    for file in dataset_files:
        if not Path(file).exists():
            print(f"✗ Missing file: {file}")
            return False
        print(f"✓ Found: {file}")
    
    print()
    return True

def run_main_pipeline_with_save():
    """Run the main adversarial attack analysis pipeline and save models"""
    
    print("\n" + "="*80)
    print("STARTING MAIN PIPELINE: IDS ADVERSARIAL ATTACK & DEFENSE")
    print("WITH MODEL PERSISTENCE")
    print("="*80 + "\n")
    
    try:
        # Load data
        print("Step 1: Loading dataset...")
        loader = NSLKDDDataLoader('ids_dataset/KDDTrain+.arff', 'ids_dataset/KDDTest+.arff')
        X_train, X_test, y_train, y_test, feature_names = loader.load_and_preprocess()
        
        print(f"\n✓ Training set: {X_train.shape}")
        print(f"✓ Testing set: {X_test.shape}")
        print(f"✓ Class distribution (Train): {np.bincount(y_train)}")
        print(f"✓ Class distribution (Test): {np.bincount(y_test)}")
        
        # Train models
        print("\nStep 2: Training models...")
        ensemble = IDSClassifierEnsemble()
        ensemble.train_all(X_train, y_train)
        
        # Evaluate baseline
        print("\nStep 3: Evaluating baseline performance...")
        clean_results = ensemble.evaluate_all(X_test, y_test)
        
        print("\n" + "-"*80)
        print("BASELINE MODEL PERFORMANCE (CLEAN DATA)")
        print("-"*80)
        
        for model, metrics in clean_results.items():
            print(f"\n{model}:")
            for metric, value in metrics.items():
                print(f"  {metric:15s}: {value:8.4f}")
        
        avg_accuracy = np.mean([m['accuracy'] for m in clean_results.values()])
        print(f"\n{'Average Accuracy':15s}: {avg_accuracy:8.4f}")
        
        # Generate attacks
        print("\n" + "="*80)
        print("Step 4: Generating adversarial attacks...")
        print("="*80)
        
        X_min = X_test.min(axis=0)
        X_max = X_test.max(axis=0)
        
        attack_gen = AdversarialAttackGenerator(ensemble, X_min, X_max)
        
        print("\nGenerating FGSM attacks (epsilon=0.1)...", end=' ', flush=True)
        X_adv_fgsm = attack_gen.fgsm(X_test[:1000], y_test[:1000], epsilon=0.1)
        print("✓")
        
        print("Generating PGD attacks (epsilon=0.1, steps=10)...", end=' ', flush=True)
        X_adv_pgd = attack_gen.pgd(X_test[:1000], y_test[:1000], epsilon=0.1, step_size=0.02, num_steps=10)
        print("✓")
        
        # Evaluate robustness
        print("\n" + "="*80)
        print("Step 5: Evaluating robustness...")
        print("="*80 + "\n")
        
        evaluator = RobustnessEvaluator(ensemble, loader.scaler)
        robustness = evaluator.evaluate_robustness(X_test, y_test, X_adv_fgsm, X_adv_pgd)
        
        print("ROBUSTNESS METRICS")
        print("-"*80)
        
        for model, metrics in robustness.items():
            print(f"\n{model}:")
            print(f"  Clean Accuracy: {metrics['clean_accuracy']:.4f}")
            print(f"  FGSM Accuracy: {metrics['fgsm_accuracy']:.4f} (Drop: {metrics['robustness_drop_fgsm']:.4f})")
            print(f"  PGD Accuracy: {metrics['pgd_accuracy']:.4f} (Drop: {metrics['robustness_drop_pgd']:.4f})")
            print(f"  FGSM ASR: {metrics['fgsm_asr']:.4f}")
            print(f"  PGD ASR: {metrics['pgd_asr']:.4f}")
        
        # Evaluate defenses
        print("\n" + "="*80)
        print("Step 6: Testing defense mechanisms...")
        print("="*80 + "\n")
        
        defender = DefenseStrategy(ensemble)
        
        defense_results = {}
        
        print("Testing defense on FGSM attacks...")
        ensemble_votes_fgsm = []
        for i in range(len(X_adv_fgsm)):
            pred = defender.ensemble_voting(X_adv_fgsm[i:i+1])
            ensemble_votes_fgsm.append(pred)
        
        from sklearn.metrics import accuracy_score
        ensemble_acc_fgsm = accuracy_score(y_test, ensemble_votes_fgsm)
        print(f"  Ensemble Voting - FGSM Accuracy: {ensemble_acc_fgsm:.4f}")
        
        print("Testing defense on PGD attacks...")
        ensemble_votes_pgd = []
        for i in range(len(X_adv_pgd)):
            pred = defender.ensemble_voting(X_adv_pgd[i:i+1])
            ensemble_votes_pgd.append(pred)
        
        ensemble_acc_pgd = accuracy_score(y_test, ensemble_votes_pgd)
        print(f"  Ensemble Voting - PGD Accuracy: {ensemble_acc_pgd:.4f}")
        
        # SAVE MODELS
        print("\n" + "="*80)
        print("Step 7: Saving trained models...")
        print("="*80)
        
        persistence = ModelPersistence("saved_models")
        saved_info = persistence.save_models(
            ensemble,
            loader.scaler,
            feature_names,
            description="IDS Models trained on NSL-KDD with 6 diverse algorithms"
        )
        
        # Summary
        print("\n" + "="*80)
        print("EXPERIMENT COMPLETE")
        print("="*80)
        
        print("\n✓ SUMMARY:")
        print(f"  Models trained: {len(ensemble.trained_models)}")
        print(f"  Baseline accuracy: {avg_accuracy:.4f}")
        print(f"  Defense recovery (FGSM): {ensemble_acc_fgsm:.4f}")
        print(f"  Defense recovery (PGD): {ensemble_acc_pgd:.4f}")
        print(f"  Models saved: {len(saved_info['models'])}")
        print(f"  Save location: saved_models/")
        
        print("\n✓ NEXT STEPS:")
        print("  1. Run Streamlit app: streamlit run streamlit_app.py")
        print("  2. Load models from the Home page")
        print("  3. Test predictions manually or in batch")
        
        return True
        
    except Exception as e:
        print(f"\n✗ Error during pipeline: {str(e)}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("\n")
    print("╔" + "="*78 + "╗")
    print("║" + " "*15 + "IDS ADVERSARIAL ATTACK & DEFENSE ANALYSIS" + " "*22 + "║")
    print("║" + " "*20 + "NSL-KDD Dataset | Model Persistence" + " "*22 + "║")
    print("╚" + "="*78 + "╝\n")
    
    if not check_dependencies():
        sys.exit(1)
    
    if not check_dataset():
        print("✗ Dataset not found. Please ensure dataset files are in 'ids_dataset/' directory")
        sys.exit(1)
    
    if run_main_pipeline_with_save():
        print("\n" + "="*80)
        print("✓ ALL STEPS COMPLETED SUCCESSFULLY!")
        print("="*80)
        print("\nModels are saved in: saved_models/")
        print("Run Streamlit app: streamlit run streamlit_app.py")
    else:
        print("\n" + "="*80)
        print("✗ Pipeline failed")
        print("="*80)
        sys.exit(1)

if __name__ == '__main__':
    main()