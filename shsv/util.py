"""
Active learning query strategies and helper functions.

@author: de Moura, K.
"""
import importlib

import numpy as np
from scipy.stats import mode
from sklearn.neighbors import NearestNeighbors

from shsv.data import load_diss_data


def load_class(class_path):
    """
    Dynamically load a class from its full import path.
    Example: "shsv.util.KdnSamplingN"
    """
    module_name, class_name = class_path.rsplit(".", 1)
    module = importlib.import_module(module_name)
    return getattr(module, class_name)


def check_query_strategy_params(params):
    """
    Convert a list of "key=value" strings into a dictionary.
    Numeric values are converted to int or float; other values are kept as strings.
    """
    query_strategy_params = {}
    if params:
        for param in params:
            key, value = param.split("=")
            # Convert numeric values
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)
                except ValueError:
                    pass
            query_strategy_params[key] = value

    return query_strategy_params


def _select_signatures(sorted_indices, sig_ids, n_signatures):
    """
    Return the indices of all dissimilarity samples that belong to the first
    n_signatures distinct signatures found in sorted_indices.
    """
    unique_sig_ids = list(dict.fromkeys(sig_ids[sorted_indices]))
    return np.where(np.isin(sig_ids, unique_sig_ids[:n_signatures]))[0]


# Query strategies
#
# A query strategy is a class that implements:
#
#     query(x_values, clf, sig_ids, batch_size) -> queried_indices
#
#     x_values : dissimilarity samples of the chunk, shape (n_samples, n_features)
#     clf : current classifier
#     sig_ids : id of the claimed signature of each sample, shape (n_samples,)
#     batch_size : number of signatures to be labeled
#     queried_indices : indices of all samples of the selected signatures


class Dummy:
    """No model update. Used to obtain the static baseline."""


class RandomShsvN:
    """Random sampling: signatures are selected uniformly at random."""

    def __init__(self, rng=np.random.RandomState(42)):
        self.rng = rng

    def query(self, x_values, clf, sig_ids, batch_size=1):
        selected_sig_ids = self.rng.choice(np.unique(sig_ids), size=batch_size, replace=False)
        return np.where(np.isin(sig_ids, selected_sig_ids))[0]


class DistanceBasedSamplingN:
    """Hyperplane distance: signatures closest to the decision boundary are selected."""

    def query(self, x_values, clf, sig_ids, batch_size=1):
        scores = clf.decision_function(x_values)
        sorted_indices = np.argsort(np.abs(scores), axis=0)
        return _select_signatures(sorted_indices, sig_ids, batch_size)


class KdnSamplingN:
    """
    k-Disagreeing Neighbors (kDN) sampling: signatures with the highest kDN score are selected.

    Parameters:
    -----------
    data_path : str
        Path to the .npz dissimilarity training file used to train the initial model.
        The nearest neighbors are searched in this data.
    k : int
        Number of nearest neighbors.
    """

    def __init__(self, data_path, k=7):
        x_train, self.y_train, *_ = load_diss_data(data_path)
        self.model = NearestNeighbors(n_neighbors=k).fit(x_train)
        self.k = k

    def query(self, x_values, clf, sig_ids, batch_size=1):
        # Find the k nearest neighbors in the training set for each sample
        _, indices = self.model.kneighbors(x_values)

        # Get the labels of the k nearest neighbors, shape (n_samples, k)
        neighbor_labels = self.y_train[indices]

        # The label of each sample is estimated by the majority vote of its neighbors
        predicted_labels = mode(neighbor_labels, axis=1).mode.ravel()

        # kDN score: proportion of neighbors that disagree with the estimated label
        disagree_counts = np.sum(neighbor_labels != predicted_labels[:, np.newaxis], axis=1)
        scores = disagree_counts / self.k

        # Many samples have the same score. The order of ties given by np.argsort
        # may vary with the NumPy version and the CPU (see README).
        sorted_indices = np.argsort(scores, axis=0)[::-1]
        return _select_signatures(sorted_indices, sig_ids, batch_size)
