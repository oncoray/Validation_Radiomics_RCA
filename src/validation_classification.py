"""Classification performance and resampling procedures."""

import numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.utils import resample
from scipy.stats import bootstrap
from .model_factory import build_model

# Function to calculate AUC-ROC and bootstrap confidence interval for dynamic pai
def bootstrap_identical_model(y_true, y_scores, n_resamples=10000, confidence_level=0.95):
    # Function to compute AUC-ROC from resampled indices
    """Estimate BCa confidence intervals for AUC, average precision and prevalence-normalised average precision."""
    def auc_roc_resample(indices):
        return roc_auc_score(y_true[indices], y_scores[indices])

    def aupr_resample(indices):
        return average_precision_score(y_true[indices], y_scores[indices])
    
    def aupr_normalised_resample(indices):
        return average_precision_score(y_true[indices], y_scores[indices])/(np.sum(y_true[indices] == 1)/ len(y_true[indices]))

    np.random.seed(42)
    # Perform bootstrap
    ci_auc = bootstrap((np.arange(len(y_true)),), auc_roc_resample, 
                        confidence_level=confidence_level, n_resamples=n_resamples, method='BCa')

    ci_aupr = bootstrap((np.arange(len(y_true)),), aupr_resample, 
                        confidence_level=confidence_level, n_resamples=n_resamples, method='BCa')

    ci__norm_aupr = bootstrap((np.arange(len(y_true)),), aupr_normalised_resample, 
                              confidence_level=confidence_level, n_resamples=n_resamples, method='BCa')
    
    return ci_auc.confidence_interval, ci_aupr.confidence_interval, ci__norm_aupr.confidence_interval

def retrain_model_bt(X,y,model_type,n_bootstraps = 10000):
    """Refit the configured model on bootstrap samples and evaluate out-of-bag predictions."""
    n_samples = len(X)
    auc_scores = []
    aupr_scores = []
    aupr_norm_scores = []
    # coefs_bt = []
    i = 0

    np.random.seed(42)
    
    #module_path, class_name = model_type["class"].rsplit(".", 1)
    #model_class = getattr(importlib.import_module(module_path), class_name)

    while i < n_bootstraps:
        # bootstrapping
        #train_indices = resample(range(n_samples), replace=True, n_samples=n_samples)
        train_indices = resample(range(n_samples), replace=True, n_samples=n_samples)
        test_indices = list(set(range(n_samples)) - set(train_indices))

        if len(test_indices) == 0:
            continue  # skip iteration if no out-of-bag samples

        X_train, y_train = X.iloc[train_indices], y.iloc[train_indices]
        X_test, y_test = X.iloc[test_indices], y.iloc[test_indices]

        if len(np.unique(y_test)) < 2:
            continue  # skip iteration if only one class is in test cohort

        model = build_model(model_type)
        model.fit(X_train, y_train)

        y_probs = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_probs)
        auc_scores.append(auc)

        aupr = average_precision_score(y_test, y_probs)
        aupr_scores.append(aupr)

        aupr_norm_scores.append(aupr/(np.sum(y_test == 1)/len(y_test)))

        i = i + 1

    return auc_scores, aupr_scores, aupr_norm_scores
