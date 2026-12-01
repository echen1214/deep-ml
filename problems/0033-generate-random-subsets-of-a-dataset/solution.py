# Cell 1
import numpy as np

def get_random_subsets(X, y, n_subsets, replacements=True):
    n = len(y)
    if replacements:
        draws = n 
    else:
        draws = n // 2
        
    subsets = []
    for _ in range(n_subsets):
        idx = np.random.choice(n, draws, replace=replacements)
        subsets.append((X[idx].tolist(), y[idx].tolist()))
    return subsets
     
    # pass