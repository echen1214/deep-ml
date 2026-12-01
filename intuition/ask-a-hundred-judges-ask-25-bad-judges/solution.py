def rows_for(judge, n_rows):
    # judge: which judge this is, 0 to 24
    # n_rows: how many visits the bakery logged (rows 0 to n_rows - 1)
    # return the row numbers this judge learns from, as a list (a row may appear more than once)

    import numpy as np
    # bootstrap aggregating, n_rows
    idx = np.random.choice(100, 25, replace=True)
    return np.arange(100)[idx].tolist()
    # pass

