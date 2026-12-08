import numpy as np

def to_categorical(x, n_col=None):
    # Your code here
    if n_col is None:
        n_col = x.max() + 1
    output = []
    for element in x:
        one_hot_encoding = [0 for _ in range(n_col)]
        one_hot_encoding[element] += 1
        output.append(one_hot_encoding)
    return np.array(output)