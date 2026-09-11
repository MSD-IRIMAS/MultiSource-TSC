import os
import glob
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

from src.utils._utils import get_min_max, load_multisource_data, min_max_norm

def evaluate_late_fusion_ensemble(base_path, X_test_dict, y_test_true, modality_names, n_models=5):
    """
    Evaluates late-fusion single-modality models.
    Assumes base_path contains folders '0', '1', etc., representing sources.
    """
    n_sources = len(modality_names)
    
    # Store predictions: all_probs[source_idx][iter_idx]
    all_probs = {s: [] for s in range(n_sources)}
    
    print(f"--- Chargement et Prédictions ({n_sources * n_models} modèles) ---")
    
    for source_idx, mod_name in enumerate(modality_names):
        print(f"\n-> Source {source_idx} ({mod_name})")
        for iter_idx in range(n_models):
            iter_dir = os.path.join(base_path, str(source_idx), f'iter_{iter_idx}')
            keras_files = glob.glob(os.path.join(iter_dir, '*.keras'))
            
            if not keras_files:
                raise FileNotFoundError(f"Aucun modèle .keras trouvé dans {iter_dir}")
            
            model_path = keras_files[0]
            print(f"   Chargement : iter_{iter_idx}")
            
            model = tf.keras.models.load_model(model_path)
            
            y_pred_proba = model.predict(X_test_dict[mod_name], verbose=0)
            all_probs[source_idx].append(y_pred_proba)
            
            tf.keras.backend.clear_session()

    def calculate_metrics(y_true, y_pred_classes):
        return {
            'accuracy': accuracy_score(y_true, y_pred_classes),
            'precision': precision_score(y_true, y_pred_classes, average='macro', zero_division=0),
            'recall': recall_score(y_true, y_pred_classes, average='macro', zero_division=0),
            'f1': f1_score(y_true, y_pred_classes, average='macro', zero_division=0)
        }

    results_lines = []

    # Averaging all metrics for each source with standard deviation
    results_lines.append("=== 1. PERFORMANCES INDIVIDUELLES PAR SOURCE (Moyenne ± Std) ===\n")
    
    for source_idx in range(n_sources):
        source_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
        
        for iter_idx in range(n_models):
            preds_classes = np.argmax(all_probs[source_idx][iter_idx], axis=1)
            m = calculate_metrics(y_test_true, preds_classes)
            for k in source_metrics:
                source_metrics[k].append(m[k])
                
        results_lines.append(f"Source {source_idx} ({modality_names[source_idx]}) (Basé sur {n_models} modèles) :")
        for metric_name, values in source_metrics.items():
            mean_val = np.mean(values)
            std_val = np.std(values)
            results_lines.append(f"  {metric_name.capitalize():<10}: {mean_val:.4f} ± {std_val:.4f}")
        results_lines.append("")

    # Ensemble of each source (Fusing the 5 iterations of a single modality)
    results_lines.append("=== 2. ENSEMBLE PAR SOURCE (Fusion des itérations d'une même modalité) ===\n")
    
    for source_idx in range(n_sources):
        # Sum probabilities of all 5 iterations for this specific source
        source_ensemble_proba = np.sum(all_probs[source_idx], axis=0)
        source_ensemble_classes = np.argmax(source_ensemble_proba, axis=1)
        
        m = calculate_metrics(y_test_true, source_ensemble_classes)
        
        results_lines.append(f"Ensemble Source {source_idx} ({modality_names[source_idx]}) :")
        results_lines.append(f"  Accuracy : {m['accuracy']:.4f}")
        results_lines.append(f"  Precision: {m['precision']:.4f}")
        results_lines.append(f"  Recall   : {m['recall']:.4f}")
        results_lines.append(f"  F1-Score : {m['f1']:.4f}\n")

    # Ensemble of iter_N across sources, then averaged
    results_lines.append("=== 3. ENSEMBLES MULTIMODAUX PAR ITÉRATION (Moyenne ± Std) ===")
    results_lines.append(" (Ex: Probabilités de 0/iter_0 + 1/iter_0)\n")
    
    ensemble_metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    
    for iter_idx in range(n_models):
        iter_probs = np.sum([all_probs[s][iter_idx] for s in range(n_sources)], axis=0)
        iter_classes = np.argmax(iter_probs, axis=1)
        
        m = calculate_metrics(y_test_true, iter_classes)
        for k in ensemble_metrics:
            ensemble_metrics[k].append(m[k])

    for metric_name, values in ensemble_metrics.items():
        mean_val = np.mean(values)
        std_val = np.std(values)
        results_lines.append(f"  Ensemble {metric_name.capitalize():<10}: {mean_val:.4f} ± {std_val:.4f}")
    results_lines.append("\n")

    # Grand ensemble of all models
    results_lines.append("=== 4. GRAND ENSEMBLE GLOBAL (Les 10 modèles fusionnés) ===\n")
    
    all_10_probs = []
    for s in range(n_sources):
        all_10_probs.extend(all_probs[s])
        
    grand_proba = np.sum(all_10_probs, axis=0)
    grand_classes = np.argmax(grand_proba, axis=1)
    grand_m = calculate_metrics(y_test_true, grand_classes)
    
    results_lines.append(f"Global Accuracy : {grand_m['accuracy']:.4f}")
    results_lines.append(f"Global Precision: {grand_m['precision']:.4f}")
    results_lines.append(f"Global Recall   : {grand_m['recall']:.4f}")
    results_lines.append(f"Global F1-Score : {grand_m['f1']:.4f}\n")
    
    results_lines.append("Classification Report (Grand Ensemble) :")
    results_lines.append(classification_report(y_test_true, grand_classes, zero_division=0))

    # Save results
    results_path = os.path.join(base_path, "late_fusion_results.txt")
    with open(results_path, "w", encoding="utf-8") as f:
        f.write("\n".join(results_lines))

    print(f"\nTerminé ! Les résultats complets sont enregistrés dans : {results_path}")
    return grand_classes, grand_proba


base_directory = "/home/myuser/code/result/urban_tree_species/multideep/tempcnn/offline/lite"
data_directory = "/home/myuser/code/data/"

modality_order = ['ps', 's2']

(
    xtrains, ytrain,
    xtests, ytest,
    xvals, yval,
    info
) = load_multisource_data(data_directory)

# Data Normalization
for mod in modality_order:
    min_val, max_val = get_min_max(xtrains[mod])
    xtests[mod] = min_max_norm(xtests[mod], min_val, max_val)

# Run Evaluation
grand_preds, grand_probs = evaluate_late_fusion_ensemble(
    base_path=base_directory,
    X_test_dict=xtests,              
    y_test_true=ytest,
    modality_names=modality_order,   
    n_models=5              
)