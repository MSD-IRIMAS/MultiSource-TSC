import os
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from typing import Tuple
from sklearn.preprocessing import StandardScaler

def create_directory(directory_path):

    if not os.path.isdir(directory_path):
        os.mkdir(directory_path)

def load_subset_multisource(root_path, subset_name, filenames):

    sources = {}
    base_path = os.path.join(root_path, subset_name)
    
    modalites = [d for d in os.listdir(base_path) if d.lower().startswith("x_")]
    
    for mod in modalites:
        source_name = mod.split("_")[1] # "s2", "ps", etc.
        sources[source_name] = []
        
    y = []
    
    for f in filenames:
        for mod in modalites:
            source_name = mod.split("_")[1]
            chemin_x = os.path.join(base_path, mod, f)
            sources[source_name].append(np.load(chemin_x))
            
        chemin_y = os.path.join(base_path, "y", f)
        y.append(np.load(chemin_y))
        
    for source_name in sources:
        sources[source_name] = np.array(sources[source_name])
        
    return sources, np.array(y)

def load_multisource_data(root_path: str):
    try:
        ytrain_files = sorted(os.listdir(os.path.join(root_path, "train", "y")))
        ytest_files  = sorted(os.listdir(os.path.join(root_path, "test", "y"))) 
    except FileNotFoundError as e:
        print(f"Critical Error: Train or Test directory is missing. {e}")
        return None

    xtrains, ytrain = load_subset_multisource(root_path, "train", ytrain_files)
    xtests, ytest   = load_subset_multisource(root_path, "test", ytest_files)

    val_path_y = os.path.join(root_path, "val", "y")
    if os.path.exists(val_path_y):
        yval_files = sorted(os.listdir(val_path_y))
        xvals, yval = load_subset_multisource(root_path, "val", yval_files)
    else:
        print("Notice: No validation directory found. Proceeding without validation data.")
        xvals, yval = None, None

    # xtrains is a dictionnary such as : {"s2": array, "ps": array, "lidar": array...}
    dynamic_shapes = {
        f"input_shape_{mod_name}": mod_data.shape[1:] 
        for mod_name, mod_data in xtrains.items() 
        if mod_data.size > 0
    }

    dataset_info = {
        **dynamic_shapes, 
        "n_train_samples": len(ytrain),
        "n_test_samples": len(ytest),
        "n_val_samples": len(yval) if yval is not None else 0 
    }

    return (
        xtrains, ytrain, 
        xtests, ytest, 
        xvals, yval, 
        dataset_info
    )


def load_data_part(root_path, id_list, fold = "train"):
    x_s2 = []
    x_ps = []
    y = []

    if fold in ["train", "test", "val"]:
        for id in id_list:
            x_s2.append(np.load(os.path.join(root_path, fold, "x_s2", f"{id}.npy")))
            x_ps.append(np.load(os.path.join(root_path, fold, "x_ps", f"{id}.npy")))
            y.append(np.load(os.path.join(root_path, fold, "y", f"{id}.npy")))
       
    return x_s2, x_ps, y

def get_min_max(X):
    min_val = X.min(axis=(0, 2), keepdims=True)
    max_val = X.max(axis=(0, 2), keepdims=True)
    return min_val, max_val


def min_max_norm(X, min_val, max_val):
    return (X - min_val) / (max_val - min_val + 1)
