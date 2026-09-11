import os
import glob
import numpy as np
import tensorflow as tf
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report

from src.utils._utils import get_min_max, load_multisource_data, min_max_norm

def evaluate_multimodal_ensemble(base_path, X_test_dict, y_test_true, modality_names, n_models=5):
    """
    Evaluates an ensemble of multimodal models and saves the results to a txt file.
    """
    
    # Maps 'ps' -> 'Input_PS' and 's2' -> 'Input_S2'
    test_inputs = {f"Input_{mod.upper()}": X_test_dict[mod] for mod in modality_names}
    
    metrics = {'accuracy': [], 'precision': [], 'recall': [], 'f1': []}
    all_preds_proba = []
    
    print(f"--- Évaluation de {n_models} modèles individuels ---")
    
    for i in range(n_models):
        iter_dir = os.path.join(base_path, f'iter_{i}')
        keras_files = glob.glob(os.path.join(iter_dir, '*.keras'))
        
        if not keras_files:
            raise FileNotFoundError(f"Aucun modèle .keras trouvé dans {iter_dir}")
        
        model_path = keras_files[0]
        print(f"Chargement : {model_path}")
        
        model = tf.keras.models.load_model(model_path)
        y_pred_proba = model.predict(test_inputs, verbose=0)
        all_preds_proba.append(y_pred_proba)
        
        y_pred_classes = np.argmax(y_pred_proba, axis=1)
        
        acc = accuracy_score(y_test_true, y_pred_classes)
        prec = precision_score(y_test_true, y_pred_classes, average='macro', zero_division=0)
        rec = recall_score(y_test_true, y_pred_classes, average='macro', zero_division=0)
        f1 = f1_score(y_test_true, y_pred_classes, average='macro', zero_division=0)
        
        metrics['accuracy'].append(acc)
        metrics['precision'].append(prec)
        metrics['recall'].append(rec)
        metrics['f1'].append(f1)
        
        tf.keras.backend.clear_session()

    # Probabilistic Ensemble
    ensemble_proba = np.sum(all_preds_proba, axis=0)
    ensemble_classes = np.argmax(ensemble_proba, axis=1)
    
    ens_acc = accuracy_score(y_test_true, ensemble_classes)
    ens_prec = precision_score(y_test_true, ensemble_classes, average='macro', zero_division=0)
    ens_rec = recall_score(y_test_true, ensemble_classes, average='macro', zero_division=0)
    ens_f1 = f1_score(y_test_true, ensemble_classes, average='macro', zero_division=0)

    # Save to results.txt
    results_path = os.path.join(base_path, "results.txt")
    print(f"\nSauvegarde des résultats dans : {results_path}")
    
    with open(results_path, "w", encoding="utf-8") as f:
        # Global Ensemble Results
        f.write("=== RÉSULTATS TEST (Ensemble Probabiliste Global) ===\n")
        f.write(f"Accuracy Test Ensemble : {ens_acc:.4f}\n")
        f.write(f"Precision (Macro)      : {ens_prec:.4f}\n")
        f.write(f"Recall (Macro)         : {ens_rec:.4f}\n")
        f.write(f"F1-Score (Macro)       : {ens_f1:.4f}\n")
        
        f.write("\nClassification Report (Ensemble) :\n")
        f.write(classification_report(y_test_true, ensemble_classes, zero_division=0))
        
        # Mean and Standard Deviation over individual models
        f.write("\n\n=== RÉSUMÉ DES MODÈLES INDIVIDUELS (Moyenne ± Std) ===\n")
        for metric_name, values in metrics.items():
            mean_val = np.mean(values)
            std_val = np.std(values)
            f.write(f"{metric_name.capitalize():<10}: {mean_val:.4f} ± {std_val:.4f}\n")
            
        # Detailed Results per model
        f.write("\n\n=== RÉSULTATS DÉTAILLÉS (Par Modèle) ===\n")
        for i in range(n_models):
            f.write(f"Modèle iter_{i} :\n")
            f.write(f"  Accuracy : {metrics['accuracy'][i]:.4f}\n")
            f.write(f"  Precision: {metrics['precision'][i]:.4f}\n")
            f.write(f"  Recall   : {metrics['recall'][i]:.4f}\n")
            f.write(f"  F1-Score : {metrics['f1'][i]:.4f}\n")
            f.write("-" * 30 + "\n")

    print("Terminé ! Les résultats sont enregistrés.")
    return ensemble_classes, ensemble_proba


base_directory = "/home/myuser/code/result/urban_tree_species/multideep/tempcnn/online"
data_directory = "/home/myuser/code/data/"

modality_order = ['ps', 's2'] 

(
    xtrains, ytrain,
    xtests, ytest,
    xvals, yval,
    info
) = load_multisource_data(data_directory)

for mod in modality_order:
    min_val, max_val = get_min_max(xtrains[mod])
    
    xtests[mod] = min_max_norm(xtests[mod], min_val, max_val)
    
final_predictions, final_probabilities = evaluate_multimodal_ensemble(
    base_path=base_directory,
    X_test_dict=xtests,
    y_test_true=ytest,
    modality_names=modality_order,
    n_models=5
)