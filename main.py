import os
import numpy as np
import hydra
from omegaconf import DictConfig, OmegaConf

from src.classifiers.deep_classifier_time import ClassifierTime
from src.classifiers.multi_catch22_join import MultiCatch22Join
from src.classifiers.multi_catch22_split import MultiCatch22Split
from src.classifiers.multi_multirocket_join import Multi_MultiRocket_Join
from src.classifiers.multi_multirocket_split import Multi_MultiRocket_Split
from src.classifiers.multi_knn import Multi_KNN
from src.classifiers.multi_deep_classifier_time import MultiClassifierTime
from src.classifiers.multi_quant_join import Multi_Quant_Join
from src.classifiers.multi_quant_split import Multi_Quant_Split

from src.utils._utils import create_directory, get_min_max, load_multisource_data, min_max_norm
from sklearn.metrics import accuracy_score, classification_report

@hydra.main(config_name="config_hydra.yaml", config_path="config", version_base=None)
def main(args: DictConfig):
    with open("config.yaml", "w") as f:
        OmegaConf.save(args, f)
    
    task = args.get("task")
    
    (
        xtrains, ytrain,
        xtests, ytest,
        xvals, yval,
        info
    ) = load_multisource_data(args.get('root_path'))
    
    print(info)
    
    # Check if validation data actually exists
    has_val = (xvals is not None) and (len(xvals) > 0) and (yval is not None) and (len(yval) > 0)
    
    modalites = sorted(xtrains.keys())
    print(f"Modalities: {modalites}")
    print(f"Validation data found: {has_val}")
    
    X_train_list = [xtrains[mod] for mod in modalites]
    X_test_list = [xtests[mod] for mod in modalites]
    
    # Conditionally create the validation list
    X_val_list = [xvals[mod] for mod in modalites] if has_val else None
    
    for i, mod in enumerate(modalites):

        min_val, max_val = get_min_max(X_train_list[i])

        X_train_list[i] = min_max_norm(X_train_list[i], min_val, max_val)
        X_test_list[i] = min_max_norm(X_test_list[i], min_val, max_val)
        
        # Conditionally normalize validation data
        if has_val:
            X_val_list[i] = min_max_norm(X_val_list[i], min_val, max_val)
        
        print(f"Modality: {mod}, Min: {min_val}, Max: {max_val}")
    
    output_dir = args.output_dir
    create_directory(output_dir)
    
    output_dir_dataset = os.path.join(output_dir, args.dataset_name)
    create_directory(output_dir_dataset)
    
    output_dir_classifier = os.path.join(output_dir_dataset, task)
    create_directory(output_dir_classifier)
    
    if task == "multideep":
        
        type = args.MultiDeepClassifier.type
        
        output_dir_architecture = os.path.join(output_dir_classifier, args.MultiDeepClassifier.architecture)
        create_directory(output_dir_architecture)
        
        output_dir_online = os.path.join(output_dir_architecture, type)
        create_directory(output_dir_online)
        
        if type == "online":
            
            cls = MultiClassifierTime(
                output_directory=output_dir_online,
                n_classes=args.n_classes,
                best_file_name=args.MultiDeepClassifier.get("best_file_name", "best_model.h5"),
                model_name=args.MultiDeepClassifier.architecture,
                init_file_name=args.MultiDeepClassifier.get("init_file_name", None),
                n_classifiers=args.MultiDeepClassifier.get("n_classifiers", 5),
                batch_size=args.MultiDeepClassifier.get("batch_size", 64),
                n_filters=args.MultiDeepClassifier.get("n_filters", 32),
                n_epochs=args.MultiDeepClassifier.get("n_epochs", 1500),
                random_state=args.MultiDeepClassifier.get("random_state", 1)
            )
            
            X_train_dict = {mod: X_train_list[i] for i, mod in enumerate(modalites)}
            X_test_dict = {mod: X_test_list[i] for i, mod in enumerate(modalites)}
            
            # Conditionally build validation dict
            X_val_dict = {mod: X_val_list[i] for i, mod in enumerate(modalites)} if has_val else None
            
            print("Starting training phase...")
            cls.fit(
                X_train_dict=X_train_dict, 
                y=ytrain, 
                X_val_dict=X_val_dict, 
                y_val=yval if has_val else None
            )
            
            print("\n--- Prédiction sur le Test (Ensemble Global) ---")
            y_test_pred_ensemble = cls.predict(X_test_dict)
            test_acc_ensemble = accuracy_score(ytest, y_test_pred_ensemble)
            
            print(f"Accuracy Test Ensemble : {test_acc_ensemble:.4f}")
            print("\nClassification Report (Ensemble) :")
            print(classification_report(ytest, y_test_pred_ensemble))
            
            results_path = os.path.join(output_dir_online, "results.txt")
            with open(results_path, "w") as f:
                f.write("=== RÉSULTATS TEST (Ensemble Global) ===\n")
                f.write(f"Accuracy Test: {test_acc_ensemble:.4f}\n")
                f.write("\nClassification Report :\n")
                f.write(classification_report(ytest, y_test_pred_ensemble))
                
                f.write("\n\n=== RÉSULTATS DÉTAILLÉS (Par Modèle) ===\n")
                for i, model in enumerate(cls.classifiers):
                    proba_single = model.predict_proba(X_test_dict)
                    y_pred_single = np.array([cls.classes_[np.argmax(p)] for p in proba_single])
                    
                    acc_single = accuracy_score(ytest, y_pred_single)
                    f.write(f"Modèle iter_{i} Accuracy: {acc_single:.4f}\n")
        
        elif type == "offline":    
                      
            cls = ClassifierTime(
                output_directory=output_dir_online,
                n_classes=args.n_classes,
            )
                
            cls.fit(x_trains=X_train_list, ytrain=ytrain, x_vals=X_val_list if has_val else None, yval=yval if has_val else None)
            
            print("\n--- Prédiction sur le Test (Ensemble Global) ---")
            
            # Using X_test_list as defined in your main function loop
            y_test_pred_ensemble = cls.predict(X_test_list)
            test_acc_ensemble = accuracy_score(ytest, y_test_pred_ensemble)
            
            print(f"Accuracy Test Ensemble : {test_acc_ensemble:.4f}")
            print("\nClassification Report (Ensemble) :")
            print(classification_report(ytest, y_test_pred_ensemble))
            
            results_path = os.path.join(output_dir_online, "results.txt")
            with open(results_path, "w") as f:
                f.write("=== RÉSULTATS TEST (Ensemble Global) ===\n")
                f.write(f"Accuracy Test: {test_acc_ensemble:.4f}\n")
                f.write("\nClassification Report :\n")
                f.write(classification_report(ytest, y_test_pred_ensemble))
                
                f.write("\n\n=== RÉSULTATS DÉTAILLÉS (Par Modèle) ===\n")
                for i, model in enumerate(cls.classifiers):
                    # model refers to the underlying LITEMV instance
                    proba_single = model.predict_proba(X_test_list)
                    y_pred_single = np.array([cls.classes_[np.argmax(p)] for p in proba_single])
                    
                    acc_single = accuracy_score(ytest, y_pred_single)
                    f.write(f"Modèle iter_{i} Accuracy: {acc_single:.4f}\n")
                       
    elif task == "multiknn":
        
        n_neighbors = args.MultiKNN.n_neighbors
        n_jobs = args.MultiKNN.n_jobs
        distance = args.MultiKNN.distance
        
        output_dir_distance = os.path.join(output_dir_dataset, distance)
        create_directory(output_dir_distance)
        output_dir_neighbors = os.path.join(output_dir_distance, "neighbors_" + str(n_neighbors))
        create_directory(output_dir_neighbors)
        
        X_train_full_list = []
        for i, mod in enumerate(modalites):
            # Conditionally concatenate train and val
            if has_val:
                X_merged = np.concatenate((X_train_list[i], X_val_list[i]), axis=0)
            else:
                X_merged = X_train_list[i]
            X_train_full_list.append(X_merged)
            
        ytrain_full = np.concatenate((ytrain, yval), axis=0) if has_val else ytrain
        
        model = Multi_KNN(n_neighbors=n_neighbors, n_jobs=n_jobs, distance=distance)
        model.fit(X_train_full_list, ytrain_full)
        
        print("\n--- Prédiction sur le Test ---")
        y_test_pred = model.predict(X_test_list, ytrain_full)
        test_acc = accuracy_score(ytest, y_test_pred)
        print(f"Accuracy Test : {test_acc:.4f}")
        print("\nClassification Report :")
        print(classification_report(ytest, y_test_pred))
        
        with open(os.path.join(output_dir_neighbors, "results.txt"), "w") as f:
                f.write("=== RÉSULTATS TEST (Train+Val Fusionnés) ===\n")
                f.write(f"Accuracy Test: {test_acc}\n")
                f.write("\nClassification Report :\n")
                f.write(classification_report(ytest, y_test_pred))
        
    elif task == "multimultirocketsplit":
        
        # Fixing bug: X_train_full_list was not defined here previously
        X_train_full_list = []
        for i, mod in enumerate(modalites):
            if has_val:
                X_merged = np.concatenate((X_train_list[i], X_val_list[i]), axis=0)
            else:
                X_merged = X_train_list[i]
            X_train_full_list.append(X_merged)
            
        ytrain_full = np.concatenate((ytrain, yval), axis=0) if has_val else ytrain
        
        model = Multi_MultiRocket_Split(n_jobs=-1)
        model.fit(
            X_trains=X_train_full_list, 
            y_train=ytrain_full
        )

        print("\n--- Prédiction sur le Test ---")
        y_test_pred = model.predict(X_test_list)
        test_acc = accuracy_score(ytest, y_test_pred)
        print(f"Accuracy Test : {test_acc:.4f}")
        print("\nClassification Report :")
        print(classification_report(ytest, y_test_pred))

        with open(os.path.join(output_dir_classifier, "results.txt"), "w") as f:
                f.write("=== RÉSULTATS TEST (Train+Val Fusionnés) ===\n")
                f.write(f"Accuracy Test: {test_acc}\n")
                f.write("\nClassification Report :\n")
                f.write(classification_report(ytest, y_test_pred))
         
    elif task == "multimultirocketjoin":
        
        X_train_full_list = []
        for i, mod in enumerate(modalites):
            if has_val:
                X_merged = np.concatenate((X_train_list[i], X_val_list[i]), axis=0)
            else:
                X_merged = X_train_list[i]
            X_train_full_list.append(X_merged)
            
        ytrain_full = np.concatenate((ytrain, yval), axis=0) if has_val else ytrain
        
        # Safely delete variables to free up memory
        del X_train_list
        if has_val:
            del X_val_list 
        
        model = Multi_MultiRocket_Join(n_jobs=-1)
        model.fit(X_trains=X_train_full_list, y_train=ytrain_full)
        
        print("\nPredictions")
        y_test_pred = model.predict(X_test_list)
        test_acc = accuracy_score(ytest, y_test_pred)
        print(f"Accuracy Test : {test_acc:.4f}")
        print("\nClassification Report :")
        print(classification_report(ytest, y_test_pred))
        
        with open(os.path.join(output_dir_classifier, "results.txt"), "w") as f:
                f.write("=== RÉSULTATS TEST (Train+Val Fusionnés) ===\n")
                f.write(f"Accuracy Test: {test_acc}\n")
                f.write("\nClassification Report :\n")
                f.write(classification_report(ytest, y_test_pred))  
              
    elif task == "multiquantjoin":
        
        X_train_full_list = []
        for i, mod in enumerate(modalites):
            if has_val:
                X_merged = np.concatenate((X_train_list[i], X_val_list[i]), axis=0)
            else:
                X_merged = X_train_list[i]
            X_train_full_list.append(X_merged)
            
        ytrain_full = np.concatenate((ytrain, yval), axis=0) if has_val else ytrain
        
        model = Multi_Quant_Join()
        model.fit(X_trains=X_train_full_list, y_train=ytrain_full)
        
        print("\nPredictions")
        y_test_pred = model.predict(X_test_list)
        test_acc = accuracy_score(ytest, y_test_pred)
        print(f"Accuracy Test : {test_acc:.4f}")
        print("\nClassification Report :")
        print(classification_report(ytest, y_test_pred))
        
        with open(os.path.join(output_dir_classifier, "results.txt"), "w") as f:
                f.write("=== RÉSULTATS TEST (Train+Val Fusionnés) ===\n")
                f.write(f"Accuracy Test: {test_acc}\n")
                f.write("\nClassification Report :\n")
                f.write(classification_report(ytest, y_test_pred))
                
    elif task == "multiquantsplit":
        X_train_full_list = []
        for i, mod in enumerate(modalites):
            if has_val:
                X_merged = np.concatenate((X_train_list[i], X_val_list[i]), axis=0)
            else:
                X_merged = X_train_list[i]
            X_train_full_list.append(X_merged)
            
        ytrain_full = np.concatenate((ytrain, yval), axis=0) if has_val else ytrain
        
        model = Multi_Quant_Split()
        model.fit(X_trains=X_train_full_list, y_train=ytrain_full)
        
        print("\nPredictions")
        y_test_pred = model.predict(X_test_list)
        test_acc = accuracy_score(ytest, y_test_pred)
        print(f"Accuracy Test : {test_acc:.4f}")
        print("\nClassification Report :")
        print(classification_report(ytest, y_test_pred))
        
        with open(os.path.join(output_dir_classifier, "results.txt"), "w") as f:
                f.write("=== RÉSULTATS TEST (Train+Val Fusionnés) ===\n")
                f.write(f"Accuracy Test: {test_acc}\n")
                f.write("\nClassification Report :\n")
                f.write(classification_report(ytest, y_test_pred)) 
                
    elif task == "multicatch22join":
        
        X_train_full_list = []
        for i, mod in enumerate(modalites):
            if has_val:
                X_merged = np.concatenate((X_train_list[i], X_val_list[i]), axis=0)
            else:
                X_merged = X_train_list[i]
            X_train_full_list.append(X_merged)
            
        ytrain_full = np.concatenate((ytrain, yval), axis=0) if has_val else ytrain
        
        model = MultiCatch22Join()
        model.fit(X_trains=X_train_full_list, y_train=ytrain_full)
        
        print("\nPredictions")
        y_test_pred = model.predict(X_test_list)
        test_acc = accuracy_score(ytest, y_test_pred)
        print(f"Accuracy Test : {test_acc:.4f}")
        print("\nClassification Report :")
        print(classification_report(ytest, y_test_pred))
        
        with open(os.path.join(output_dir_classifier, "results.txt"), "w") as f:
                f.write("=== RÉSULTATS TEST (Train+Val Fusionnés) ===\n")
                f.write(f"Accuracy Test: {test_acc}\n")
                f.write("\nClassification Report :\n")
                f.write(classification_report(ytest, y_test_pred))
                
    elif task == "multicatch22split":
        
        X_train_full_list = []
        for i, mod in enumerate(modalites):
            if has_val:
                X_merged = np.concatenate((X_train_list[i], X_val_list[i]), axis=0)
            else:
                X_merged = X_train_list[i]
            X_train_full_list.append(X_merged)
            
        ytrain_full = np.concatenate((ytrain, yval), axis=0) if has_val else ytrain
        
        model = MultiCatch22Split()
        model.fit(X_trains=X_train_full_list, y_train=ytrain_full)
        
        print("\nPredictions")
        y_test_pred = model.predict(X_test_list)
        test_acc = accuracy_score(ytest, y_test_pred)
        print(f"Accuracy Test : {test_acc:.4f}")
        print("\nClassification Report :")
        print(classification_report(ytest, y_test_pred))
        
        with open(os.path.join(output_dir_classifier, "results.txt"), "w") as f:
                f.write("=== RÉSULTATS TEST (Train+Val Fusionnés) ===\n")
                f.write(f"Accuracy Test: {test_acc}\n")
                f.write("\nClassification Report :\n")
                f.write(classification_report(ytest, y_test_pred))      
                
    else:
        raise ValueError(f"Unknown task '{task}'. Valid options are: 'duallitemvtime', 'litemvtime'")

if __name__ == "__main__":
    main()