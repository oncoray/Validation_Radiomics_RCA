"""Survival performance, bootstrap retraining and cross-validation procedures."""

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.utils import resample
from scipy.stats import bootstrap
from sksurv.metrics import concordance_index_censored
from sklearn.model_selection import LeaveOneOut, RepeatedStratifiedKFold
from sksurv.util import Surv
from .model_factory import build_model

# Function to calculate AUC-ROC and bootstrap confidence interval for dynamic pai
def bootstrap_results(metric, y_true, y_scores, event = None, n_resamples=10000, confidence_level=0.95):
    # Function to compute AUC-ROC from resampled indices
    """Estimate a BCa confidence interval for the selected discrimination metric."""
    def auc_roc_resample(indices):
        return roc_auc_score(y_true[indices], y_scores[indices])
    
    def c_index_resample(indices):
        return concordance_index_censored(event[indices].astype(bool),y_true[indices],y_scores[indices])[0]

    np.random.seed(42)
    # Perform bootstrap

    function = {'c_index':c_index_resample,
                'AUC': auc_roc_resample}

    ci = bootstrap((np.arange(len(y_true)),), function[metric], 
                confidence_level=confidence_level, n_resamples=n_resamples, method='BCa')
    
    return ci.confidence_interval

def retrain_model_bt(X, y, events, outcomes, metrics, model_type,n_bootstraps = 10000):
    """Refit the configured model on bootstrap samples and evaluate out-of-bag predictions."""
    n_samples = len(X)

    column_names = [a + '_' +  b for a,b in zip(metrics,outcomes) ]

    scores = pd.DataFrame(columns = column_names)

    y = pd.concat([events.astype(bool),y],axis=1)
    i = 0

    np.random.seed(42)
    
    #module_path, class_name = model_type["class"].rsplit(".", 1)
    #model_class = getattr(importlib.import_module(module_path), class_name)

    while i < n_bootstraps:
        # bootstrapping
        train_indices = resample(range(n_samples), replace=True, n_samples=n_samples)
        test_indices = list(set(range(n_samples)) - set(train_indices))

        if len(test_indices) == 0:
            continue  # skip iteration if no out-of-bag samples

        X_train, y_train = X.iloc[train_indices], y.iloc[train_indices]
        X_test, y_test = X.iloc[test_indices], y.iloc[test_indices]


        y_surv = Surv.from_dataframe(y_train.columns[0],y_train.columns[1],y_train)

        if len(np.unique(y_test)) < 2:
            continue  # skip iteration if only one class is in test cohort

        model = build_model(model_type)
        model.fit(X_train, y_surv)

        #model = model_class(**model_type.get('params', {}))
        #model.fit(X_train, y_surv)
        risk = model.predict(X_test)

        for j,metric in enumerate(metrics):
            if metric == 'c_index':
                event_test = y_test.iloc[:,0].astype(bool)
                time = y_test.iloc[:,j + 1]
                score = concordance_index_censored(event_test,time, risk)[0]
            elif metric == 'AUC':
                time_class = y_test.iloc[:,j + 1]
                notna = time_class.notna()
                score = roc_auc_score(time_class[notna].reset_index(drop=True),risk[notna])

            scores.loc[i,scores.columns[j]] = score
        i = i + 1

    return scores
