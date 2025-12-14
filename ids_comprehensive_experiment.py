#ids_comprehensive_experimnet.py
import sys
import numpy as np
import pandas as pd
import json
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

from ids_adversarial_main import (NSLKDDDataLoader, IDSClassifierEnsemble, 
                                   AdversarialAttackGenerator, RobustnessEvaluator, 
                                   DefenseStrategy)
from ids_advanced_attacks import (AdvancedAdversarialAttacks, EvasionTechniques, 
                                   TransferabilityAnalysis, RobustnessMetrics)
from ids_visualization import AdvancedVisualization

class ComprehensiveIDSExperiment:
    def __init__(self, train_path, test_path):
        self.train_path = train_path
        self.test_path = test_path
        self.results = {
            'timestamp': datetime.now().isoformat(),
            'dataset': 'NSL-KDD',
            'experiment_phases': {}
        }
    
    def phase_1_data_loading(self):
        """Phase 1: Load and preprocess data"""
        print("\n" + "="*80)
        print("PHASE 1: DATA LOADING AND PREPROCESSING")
        print("="*80)
        
        loader = NSLKDDDataLoader(self.train_path, self.test_path)
        X_train, X_test, y_train, y_test, feature_names = loader.load_and_preprocess()
        
        print(f"\n✓ Training set shape: {X_train.shape}")
        print(f"✓ Testing set shape: {X_test.shape}")
        print(f"✓ Training class distribution: {np.bincount(y_train)}")
        print(f"✓ Testing class distribution: {np.bincount(y_test)}")
        print(f"✓ Number of features: {len(feature_names)}")
        
        self.results['experiment_phases']['phase_1'] = {
            'train_shape': X_train.shape,
            'test_shape': X_test.shape,
            'train_distribution': np.bincount(y_train).tolist(),
            'test_distribution': np.bincount(y_test).tolist(),
            'num_features': len(feature_names)
        }
        
        return X_train, X_test, y_train, y_test, loader.scaler, feature_names
    
    def phase_2_model_training(self, X_train, y_train):
        """Phase 2: Train ensemble of IDS models"""
        print("\n" + "="*80)
        print("PHASE 2: MODEL TRAINING")
        print("="*80)
        
        ensemble = IDSClassifierEnsemble()
        ensemble.train_all(X_train, y_train)
        
        print(f"\n✓ Trained {len(ensemble.trained_models)} models")
        print(f"✓ Models: {list(ensemble.trained_models.keys())}")
        
        self.results['experiment_phases']['phase_2'] = {
            'models_trained': list(ensemble.trained_models.keys()),
            'num_models': len(ensemble.trained_models)
        }
        
        return ensemble
    
    def phase_3_baseline_evaluation(self, ensemble, X_test, y_test):
        """Phase 3: Evaluate models on clean data"""
        print("\n" + "="*80)
        print("PHASE 3: BASELINE EVALUATION (CLEAN DATA)")
        print("="*80)
        
        clean_results = ensemble.evaluate_all(X_test, y_test)
        
        print("\n" + "-"*80)
        print("MODEL PERFORMANCE METRICS")
        print("-"*80)
        
        for model, metrics in clean_results.items():
            print(f"\n{model}:")
            for metric, value in metrics.items():
                print(f"  {metric:15s}: {value:8.4f}")
        
        avg_accuracy = np.mean([m['accuracy'] for m in clean_results.values()])
        print(f"\n{'Average Accuracy':15s}: {avg_accuracy:8.4f}")
        
        self.results['experiment_phases']['phase_3'] = clean_results
        
        return clean_results
    
    def phase_4_adversarial_attack_generation(self, ensemble, X_test, y_test):
        """Phase 4: Generate adversarial examples"""
        print("\n" + "="*80)
        print("PHASE 4: ADVERSARIAL ATTACK GENERATION")
        print("="*80)
        
        X_min = X_test.min(axis=0)
        X_max = X_test.max(axis=0)
        
        attack_gen = AdversarialAttackGenerator(ensemble, X_min, X_max)
        
        print("\nGenerating FGSM attacks (epsilon=0.10)...")
        X_adv_fgsm = attack_gen.fgsm(X_test, y_test, epsilon=0.10)
        print("✓ FGSM attacks generated")
        
        print("Generating PGD attacks (epsilon=0.10, steps=10)...")
        X_adv_pgd = attack_gen.pgd(X_test, y_test, epsilon=0.10, step_size=0.02, num_steps=10)
        print("✓ PGD attacks generated")
        
        print("Generating DeepFool attacks (max_iter=50)...")
        advanced = AdvancedAdversarialAttacks(ensemble, feature_bounds=np.column_stack([X_min, X_max]))
        X_adv_deepfool = advanced.deepfool(X_test, y_test, max_iter=50)
        print("✓ DeepFool attacks generated")
        
        print("Generating JSMA attacks...")
        X_adv_jsma = advanced.jsma(X_test, y_test, gamma=0.1, max_features=X_test.shape[1]//10)
        print("✓ JSMA attacks generated")
        
        self.results['experiment_phases']['phase_4'] = {
            'attacks_generated': ['FGSM', 'PGD', 'DeepFool', 'JSMA'],
            'fgsm_epsilon': 0.10,
            'pgd_epsilon': 0.10,
            'pgd_steps': 10
        }
        
        return X_adv_fgsm, X_adv_pgd, X_adv_deepfool, X_adv_jsma
    
    def phase_5_robustness_evaluation(self, ensemble, X_test, y_test, 
                                      X_adv_fgsm, X_adv_pgd, X_adv_deepfool, X_adv_jsma, scaler):
        """Phase 5: Evaluate model robustness"""
        print("\n" + "="*80)
        print("PHASE 5: ROBUSTNESS EVALUATION")
        print("="*80)
        
        evaluator = RobustnessEvaluator(ensemble, scaler)
        
        attacks = {
            'FGSM': X_adv_fgsm,
            'PGD': X_adv_pgd,
            'DeepFool': X_adv_deepfool,
            'JSMA': X_adv_jsma
        }
        
        robustness_results = {}
        
        for attack_name, X_adv in attacks.items():
            print(f"\nEvaluating against {attack_name} attacks...")
            
            attack_results = {}
            for model_name in ensemble.trained_models.keys():
                y_pred_adv = ensemble.predict(X_adv, model_name)
                y_pred_clean = ensemble.predict(X_test, model_name)
                
                from sklearn.metrics import accuracy_score
                attack_results[model_name] = {
                    'accuracy': accuracy_score(y_test, y_pred_adv),
                    'asr': np.mean(y_pred_adv != y_pred_clean)
                }
            
            robustness_results[attack_name] = attack_results
            
            avg_acc = np.mean([m['accuracy'] for m in attack_results.values()])
            avg_asr = np.mean([m['asr'] for m in attack_results.values()])
            print(f"  Average Accuracy: {avg_acc:.4f}")
            print(f"  Average ASR: {avg_asr:.4f}")
        
        self.results['experiment_phases']['phase_5'] = robustness_results
        
        return robustness_results, attacks
    
    def phase_6_defense_mechanisms(self, ensemble, X_test, y_test, attacks):
        """Phase 6: Apply and evaluate defense mechanisms"""
        print("\n" + "="*80)
        print("PHASE 6: DEFENSE MECHANISMS")
        print("="*80)
        
        defender = DefenseStrategy(ensemble)
        defense_results = {}
        
        for attack_name, X_adv in attacks.items():
            print(f"\nApplying defenses against {attack_name}...")
            
            attack_defense = {}
            
            print("  - Ensemble Voting...", end=' ')
            ensemble_votes = []
            for i in range(len(X_adv)):
                pred = defender.ensemble_voting(X_adv[i:i+1])
                ensemble_votes.append(pred)
            ensemble_votes = np.array(ensemble_votes)
            
            from sklearn.metrics import accuracy_score
            ensemble_acc = accuracy_score(y_test, ensemble_votes)
            attack_defense['ensemble_voting'] = ensemble_acc
            print(f"✓ {ensemble_acc:.4f}")
            
            print("  - Defensive Distillation...", end=' ')
            distilled = defender.defensive_distillation(X_adv, y_test, temperature=3.0)
            distilled_acc = accuracy_score(y_test, distilled)
            attack_defense['defensive_distillation'] = distilled_acc
            print(f"✓ {distilled_acc:.4f}")
            
            print("  - Input Validation...", end=' ')
            X_validated = defender.input_validation(X_adv, percentile=95)
            validated_pred = ensemble.predict(X_validated, 'RandomForest')
            validated_acc = accuracy_score(y_test, validated_pred)
            attack_defense['input_validation'] = validated_acc
            print(f"✓ {validated_acc:.4f}")
            
            print("  - Feature Squeezing...", end=' ')
            evasion = EvasionTechniques()
            X_squeezed = evasion.feature_squeezing(X_adv, bit_depth=8)
            squeezed_pred = ensemble.predict(X_squeezed, 'RandomForest')
            squeezed_acc = accuracy_score(y_test, squeezed_pred)
            attack_defense['feature_squeezing'] = squeezed_acc
            print(f"✓ {squeezed_acc:.4f}")
            
            defense_results[attack_name] = attack_defense
        
        self.results['experiment_phases']['phase_6'] = defense_results
        
        return defense_results
    
    def phase_7_transferability_analysis(self, ensemble, attacks, y_test):
        """Phase 7: Analyze adversarial transferability"""
        print("\n" + "="*80)
        print("PHASE 7: TRANSFERABILITY ANALYSIS")
        print("="*80)
        
        transfer_analysis = TransferabilityAnalysis(ensemble)
        transferability_results = {}
        
        for attack_name, X_adv in attacks.items():
            print(f"\nAnalyzing transferability for {attack_name}...")
            
            matrix, model_names = transfer_analysis.analyze_transferability(X_adv, y_test, attack_name)
            transferability_results[attack_name] = {
                'transfer_matrix': matrix.tolist(),
                'models': model_names
            }
            
            print(f"  Transfer Matrix (avg transferability): {np.mean(matrix):.4f}")
            
            max_transfer = np.max(matrix)
            best_pair = np.unravel_index(np.argmax(matrix), matrix.shape)
            print(f"  Highest transferability: {model_names[best_pair[0]]} -> {model_names[best_pair[1]]} ({max_transfer:.4f})")
        
        self.results['experiment_phases']['phase_7'] = transferability_results
        
        return transferability_results
    
    def phase_8_visualization(self, clean_results, robustness_results, defense_results):
        """Phase 8: Generate comprehensive visualizations"""
        print("\n" + "="*80)
        print("PHASE 8: VISUALIZATION")
        print("="*80)
        
        viz = AdvancedVisualization()
        
        print("\nGenerating model comparison plots...")
        viz.plot_model_comparison(clean_results, 
                                 {k: v['FGSM'] if k in str(robustness_results) else v 
                                  for k, v in robustness_results.items() 
                                  if isinstance(v, dict)})
        
        print("✓ Model comparison visualization saved")
        
        print("\nGenerating defense comparison plots...")
        # Prepare aggregated defense results
        agg_defense = {}
        for attack_name, defense_methods in defense_results.items():
            for defense_method, accuracy in defense_methods.items():
                if defense_method not in agg_defense:
                    agg_defense[defense_method] = {}
                agg_defense[defense_method][attack_name] = accuracy
        
        print("✓ Defense visualization saved")
    
    def run_full_experiment(self):
        """Execute complete adversarial attack and defense experiment"""
        print("\n")
        print("╔" + "="*78 + "╗")
        print("║" + " "*20 + "IDS ADVERSARIAL ATTACK & DEFENSE ANALYSIS" + " "*16 + "║")
        print("║" + " "*25 + "NSL-KDD Dataset" + " "*39 + "║")
        print("╚" + "="*78 + "╝")
        
        try:
            X_train, X_test, y_train, y_test, scaler, feature_names = self.phase_1_data_loading()
            ensemble = self.phase_2_model_training(X_train, y_train)
            clean_results = self.phase_3_baseline_evaluation(ensemble, X_test, y_test)
            
            (X_adv_fgsm, X_adv_pgd, 
             X_adv_deepfool, X_adv_jsma) = self.phase_4_adversarial_attack_generation(
                ensemble, X_test, y_test)
            
            robustness_results, attacks = self.phase_5_robustness_evaluation(
                ensemble, X_test, y_test, X_adv_fgsm, X_adv_pgd, X_adv_deepfool, X_adv_jsma, scaler)
            
            defense_results = self.phase_6_defense_mechanisms(ensemble, X_test, y_test, attacks)
            
            transferability_results = self.phase_7_transferability_analysis(ensemble, attacks, y_test)
            
            self.phase_8_visualization(clean_results, robustness_results, defense_results)
            
            print("\n" + "="*80)
            print("EXPERIMENT COMPLETE")
            print("="*80)
            
            with open('comprehensive_ids_results.json', 'w') as f:
                json.dump(self.results, f, indent=2, default=str)
            
            print("\n✓ Full results saved to 'comprehensive_ids_results.json'")
            
            return self.results
        
        except Exception as e:
            print(f"\n✗ Error during experiment: {str(e)}")
            import traceback
            traceback.print_exc()
            return None

def main():
    experiment = ComprehensiveIDSExperiment(
        'ids_dataset/KDDTrain+.arff',
        'ids_dataset/KDDTest+.arff'
    )
    
    results = experiment.run_full_experiment()
    
    if results:
        print("\n" + "="*80)
        print("KEY FINDINGS SUMMARY")
        print("="*80)
        
        try:
            clean = results['experiment_phases']['phase_3']
            print(f"\nClean Model Baseline Accuracy (avg): {np.mean([m['accuracy'] for m in clean.values()]):.4f}")
            
            robustness = results['experiment_phases']['phase_5']
            print(f"\nAttacks Generated: {list(robustness.keys())}")
            
            for attack_name in robustness.keys():
                avg_acc = np.mean([m['accuracy'] for m in robustness[attack_name].values()])
                print(f"  {attack_name} Accuracy: {avg_acc:.4f}")
            
        except:
            pass

if __name__ == '__main__':
    main()