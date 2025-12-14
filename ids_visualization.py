import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import json
from matplotlib.gridspec import GridSpec

class AdvancedVisualization:
    def __init__(self, style='seaborn-v0_8-darkgrid'):
        plt.style.use(style)
        sns.set_palette("husl")
    
    def plot_model_comparison(self, clean_results, robustness_results, save_path='model_comparison.png'):
        fig = plt.figure(figsize=(18, 12))
        gs = GridSpec(3, 3, figure=fig, hspace=0.3, wspace=0.3)
        
        models = list(clean_results.keys())
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc_roc']
        
        colors = plt.cm.Set3(np.linspace(0, 1, len(models)))
        
        for idx, metric in enumerate(metrics):
            ax = fig.add_subplot(gs[idx // 3, idx % 3])
            values = [clean_results[model][metric] for model in models]
            bars = ax.bar(models, values, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
            ax.set_ylabel(metric.capitalize(), fontsize=11, fontweight='bold')
            ax.set_title(f'Clean Data - {metric.upper()}', fontsize=12, fontweight='bold')
            ax.set_ylim([0, 1.05])
            ax.grid(axis='y', alpha=0.3)
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width()/2., height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=9)
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        ax = fig.add_subplot(gs[1, 2])
        attack_types = ['FGSM', 'PGD']
        fgsm_drops = [robustness_results[model]['robustness_drop_fgsm'] for model in models]
        pgd_drops = [robustness_results[model]['robustness_drop_pgd'] for model in models]
        
        x = np.arange(len(models))
        width = 0.35
        ax.bar(x - width/2, fgsm_drops, width, label='FGSM', alpha=0.8, edgecolor='black')
        ax.bar(x + width/2, pgd_drops, width, label='PGD', alpha=0.8, edgecolor='black')
        ax.set_ylabel('Accuracy Drop', fontsize=11, fontweight='bold')
        ax.set_title('Robustness Drop by Attack', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        ax = fig.add_subplot(gs[2, 1])
        fgsm_asr = [robustness_results[model]['fgsm_asr'] for model in models]
        pgd_asr = [robustness_results[model]['pgd_asr'] for model in models]
        
        ax.bar(x - width/2, fgsm_asr, width, label='FGSM ASR', alpha=0.8, edgecolor='black')
        ax.bar(x + width/2, pgd_asr, width, label='PGD ASR', alpha=0.8, edgecolor='black')
        ax.set_ylabel('Attack Success Rate', fontsize=11, fontweight='bold')
        ax.set_title('Attack Success Rates', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        ax = fig.add_subplot(gs[2, 2])
        clean_accs = [clean_results[model]['accuracy'] for model in models]
        fgsm_accs = [robustness_results[model]['fgsm_accuracy'] for model in models]
        pgd_accs = [robustness_results[model]['pgd_accuracy'] for model in models]
        
        ax.plot(models, clean_accs, marker='o', linewidth=2, markersize=8, label='Clean', color='green')
        ax.plot(models, fgsm_accs, marker='s', linewidth=2, markersize=8, label='FGSM', color='orange')
        ax.plot(models, pgd_accs, marker='^', linewidth=2, markersize=8, label='PGD', color='red')
        ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax.set_title('Accuracy Under Attack', fontsize=12, fontweight='bold')
        ax.legend()
        ax.grid(alpha=0.3)
        plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        ax.set_ylim([0, 1.05])
        
        ax = fig.add_subplot(gs[2, 0])
        ax.axis('off')
        summary_text = "ROBUSTNESS METRICS\n" + "="*30 + "\n"
        for model in models[:3]:
            summary_text += f"{model}:\n"
            summary_text += f"  Clean: {clean_results[model]['accuracy']:.3f}\n"
            summary_text += f"  FGSM: {robustness_results[model]['fgsm_accuracy']:.3f}\n"
            summary_text += f"  PGD: {robustness_results[model]['pgd_accuracy']:.3f}\n\n"
        
        ax.text(0.1, 0.5, summary_text, fontsize=10, family='monospace',
               verticalalignment='center', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        
        plt.suptitle('Model Performance: Clean Data vs Adversarial Attacks', 
                    fontsize=16, fontweight='bold', y=0.995)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_defense_comparison(self, robustness_results, defense_results, save_path='defense_comparison.png'):
        fig, axes = plt.subplots(2, 3, figsize=(18, 10), constrained_layout=True)
        
        models = list(robustness_results.keys())
        x = np.arange(len(models))
        width = 0.25
        
        clean_accs = [robustness_results[model]['clean_accuracy'] for model in models]
        fgsm_accs = [robustness_results[model]['fgsm_accuracy'] for model in models]
        pgd_accs = [robustness_results[model]['pgd_accuracy'] for model in models]
        
        ax = axes[0, 0]
        ax.bar(x - width, clean_accs, width, label='Clean', alpha=0.8, edgecolor='black')
        ax.bar(x, fgsm_accs, width, label='FGSM', alpha=0.8, edgecolor='black')
        ax.bar(x + width, pgd_accs, width, label='PGD', alpha=0.8, edgecolor='black')
        ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax.set_title('Base Model Vulnerabilities', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        ensemble_voting = defense_results['ensemble_voting']
        ax = axes[0, 1]
        defense_fgsm = ensemble_voting['fgsm_accuracy']
        defense_pgd = ensemble_voting['pgd_accuracy']
        
        attacks = ['FGSM', 'PGD']
        base_values = [np.mean([robustness_results[m]['fgsm_accuracy'] for m in models]),
                       np.mean([robustness_results[m]['pgd_accuracy'] for m in models])]
        defended_values = [defense_fgsm, defense_pgd]
        improvements = [defended_values[i] - base_values[i] for i in range(len(attacks))]
        
        x_pos = np.arange(len(attacks))
        ax.bar(x_pos - 0.2, base_values, 0.4, label='Base Model (avg)', alpha=0.8, edgecolor='black')
        ax.bar(x_pos + 0.2, defended_values, 0.4, label='Ensemble Voting', alpha=0.8, edgecolor='black')
        ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax.set_title('Ensemble Voting Defense', fontsize=12, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(attacks)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        for i, (base, defended, imp) in enumerate(zip(base_values, defended_values, improvements)):
            ax.text(i - 0.2, base + 0.02, f'{base:.3f}', ha='center', fontsize=9)
            ax.text(i + 0.2, defended + 0.02, f'{defended:.3f}', ha='center', fontsize=9)
            ax.text(i + 0.4, max(base, defended) + 0.05, f'+{imp:.3f}', 
                   ha='center', fontsize=9, color='green', fontweight='bold')
        
        distilled = defense_results['defensive_distillation']
        ax = axes[0, 2]
        base_values = [np.mean([robustness_results[m]['fgsm_accuracy'] for m in models]),
                       np.mean([robustness_results[m]['pgd_accuracy'] for m in models])]
        defended_values = [distilled['fgsm_accuracy'], distilled['pgd_accuracy']]
        
        x_pos = np.arange(len(attacks))
        ax.bar(x_pos - 0.2, base_values, 0.4, label='Base Model (avg)', alpha=0.8, edgecolor='black')
        ax.bar(x_pos + 0.2, defended_values, 0.4, label='Distillation', alpha=0.8, edgecolor='black')
        ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax.set_title('Defensive Distillation', fontsize=12, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(attacks)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        validated = defense_results['input_validation']
        ax = axes[1, 0]
        base_values = [np.mean([robustness_results[m]['fgsm_accuracy'] for m in models]),
                       np.mean([robustness_results[m]['pgd_accuracy'] for m in models])]
        defended_values = [validated['fgsm_accuracy'], validated['pgd_accuracy']]
        
        x_pos = np.arange(len(attacks))
        ax.bar(x_pos - 0.2, base_values, 0.4, label='Base Model (avg)', alpha=0.8, edgecolor='black')
        ax.bar(x_pos + 0.2, defended_values, 0.4, label='Input Validation', alpha=0.8, edgecolor='black')
        ax.set_ylabel('Accuracy', fontsize=11, fontweight='bold')
        ax.set_title('Input Validation Defense', fontsize=12, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(attacks)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.set_ylim([0, 1.05])
        
        ax = axes[1, 1]
        defense_methods = ['Ensemble\nVoting', 'Defensive\nDistillation', 'Input\nValidation']
        fgsm_improvements = [
            ensemble_voting['fgsm_accuracy'] - np.mean([robustness_results[m]['fgsm_accuracy'] for m in models]),
            distilled['fgsm_accuracy'] - np.mean([robustness_results[m]['fgsm_accuracy'] for m in models]),
            validated['fgsm_accuracy'] - np.mean([robustness_results[m]['fgsm_accuracy'] for m in models])
        ]
        pgd_improvements = [
            ensemble_voting['pgd_accuracy'] - np.mean([robustness_results[m]['pgd_accuracy'] for m in models]),
            distilled['pgd_accuracy'] - np.mean([robustness_results[m]['pgd_accuracy'] for m in models]),
            validated['pgd_accuracy'] - np.mean([robustness_results[m]['pgd_accuracy'] for m in models])
        ]
        
        x_pos = np.arange(len(defense_methods))
        ax.bar(x_pos - 0.2, fgsm_improvements, 0.4, label='FGSM Improvement', alpha=0.8, edgecolor='black')
        ax.bar(x_pos + 0.2, pgd_improvements, 0.4, label='PGD Improvement', alpha=0.8, edgecolor='black')
        ax.set_ylabel('Accuracy Improvement', fontsize=11, fontweight='bold')
        ax.set_title('Defense Effectiveness Comparison', fontsize=12, fontweight='bold')
        ax.set_xticks(x_pos)
        ax.set_xticklabels(defense_methods)
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        ax.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
        
        ax = axes[1, 2]
        ax.axis('off')
        summary = "DEFENSE EFFECTIVENESS\n" + "="*35 + "\n\n"
        summary += "Ensemble Voting:\n"
        summary += f"  FGSM: {ensemble_voting['fgsm_accuracy']:.4f}\n"
        summary += f"  PGD: {ensemble_voting['pgd_accuracy']:.4f}\n\n"
        summary += "Defensive Distillation:\n"
        summary += f"  FGSM: {distilled['fgsm_accuracy']:.4f}\n"
        summary += f"  PGD: {distilled['pgd_accuracy']:.4f}\n\n"
        summary += "Input Validation:\n"
        summary += f"  FGSM: {validated['fgsm_accuracy']:.4f}\n"
        summary += f"  PGD: {validated['pgd_accuracy']:.4f}\n"
        
        ax.text(0.05, 0.5, summary, fontsize=10, family='monospace',
               verticalalignment='center', bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.7))
        
        plt.suptitle('Defense Mechanisms Against Adversarial Attacks', 
                    fontsize=16, fontweight='bold')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()
    
    def plot_attack_perturbation_analysis(self, X_original, X_adv_fgsm, X_adv_pgd, 
                                         feature_names, save_path='perturbation_analysis.png'):
        fig, axes = plt.subplots(1, 3, figsize=(18, 5), constrained_layout=True)
        
        fgsm_perturbations = np.abs(X_adv_fgsm - X_original)
        pgd_perturbations = np.abs(X_adv_pgd - X_original)
        
        ax = axes[0]
        fgsm_mean = np.mean(fgsm_perturbations, axis=0)
        top_indices = np.argsort(fgsm_mean)[-10:]
        ax.barh(range(10), fgsm_mean[top_indices], alpha=0.8, edgecolor='black')
        ax.set_yticks(range(10))
        ax.set_yticklabels([f'Feature {i}' for i in top_indices], fontsize=9)
        ax.set_xlabel('Mean Perturbation', fontsize=11, fontweight='bold')
        ax.set_title('FGSM: Top 10 Perturbed Features', fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        ax = axes[1]
        pgd_mean = np.mean(pgd_perturbations, axis=0)
        top_indices = np.argsort(pgd_mean)[-10:]
        ax.barh(range(10), pgd_mean[top_indices], alpha=0.8, edgecolor='black', color='orange')
        ax.set_yticks(range(10))
        ax.set_yticklabels([f'Feature {i}' for i in top_indices], fontsize=9)
        ax.set_xlabel('Mean Perturbation', fontsize=11, fontweight='bold')
        ax.set_title('PGD: Top 10 Perturbed Features', fontsize=12, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        
        ax = axes[2]
        perturbation_comparison = [
            np.mean(fgsm_perturbations),
            np.max(fgsm_perturbations),
            np.mean(pgd_perturbations),
            np.max(pgd_perturbations)
        ]
        labels = ['FGSM\nMean', 'FGSM\nMax', 'PGD\nMean', 'PGD\nMax']
        colors_list = ['#FF6B6B', '#FF8C8C', '#4ECDC4', '#45B7AA']
        bars = ax.bar(range(4), perturbation_comparison, color=colors_list, alpha=0.8, edgecolor='black')
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels)
        ax.set_ylabel('Perturbation Magnitude', fontsize=11, fontweight='bold')
        ax.set_title('Perturbation Magnitude Comparison', fontsize=12, fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
        
        for bar in bars:
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{height:.4f}', ha='center', va='bottom', fontsize=10)
        
        plt.suptitle('Adversarial Perturbation Analysis', fontsize=16, fontweight='bold')
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved: {save_path}")
        plt.close()

def visualize_results(results_json_path='ids_adversarial_results.json'):
    with open(results_json_path, 'r') as f:
        results = json.load(f)
    
    viz = AdvancedVisualization()
    
    clean_results = results['clean_baseline']
    robustness = results['adversarial_robustness']
    defense = results['defense_results']
    
    viz.plot_model_comparison(clean_results, robustness)
    viz.plot_defense_comparison(robustness, defense)
    
    print("\n" + "="*70)
    print("VISUALIZATION COMPLETE")
    print("="*70)

if __name__ == '__main__':
    visualize_results()