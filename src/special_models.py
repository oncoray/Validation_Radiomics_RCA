import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.utils import resample


def CombinedSVM(X,y,n_bootstraps,results_yaml,good_models,best_auc):
    n_samples = len(X)
    auc_scores_lr = []
    auc_scores_rf = []
    auc_scores_svm = []
    # coefs_bt = []
    i = 0
    np.random.seed(42)

    while i < n_bootstraps:
        # bootstrapping
        train_indices = resample(range(n_samples), replace=True, n_samples=n_samples)
        test_indices = list(set(range(n_samples)) - set(train_indices))

        if len(test_indices) == 0:
            continue  # skip iteration if no out-of-bag samples

        X_train, y_train = X.iloc[train_indices], y.iloc[train_indices]
        X_test, y_test = X.iloc[test_indices], y.iloc[test_indices]

        if len(np.unique(y_test)) < 2:
            continue  # skip iteration if only one class is in test cohort    

        lr = LogisticRegression(penalty=None)
        rf = RandomForestClassifier()

        lr.fit(X_train,y_train)
        rf.fit(X_train,y_train)

        # test models
        lr_prob =lr.predict_proba(X_test)[:,1]
        rf_prob = rf.predict_proba(X_test)[:,1]

        auc_scores_lr.append(roc_auc_score(y_test,lr_prob))
        auc_scores_rf.append(roc_auc_score(y_test,rf_prob))

        features = pd.DataFrame({
            'LR': lr.predict_proba(X)[:,1],
            'RF': rf.predict_proba(X)[:,1]
        })

        X_train, X_test = features.iloc[train_indices], features.iloc[test_indices]

        svm = SVC(probability=True)
        svm.fit(X_train,y_train)

        svm_prob = svm.predict_proba(X_test)[:,1]
        auc_scores_svm.append(roc_auc_score(y_test,svm_prob))
        i = i + 1

    model_types = ['LogisticRegression','RandomForest','CombinedSVM']
    auc_scores = [auc_scores_lr,auc_scores_rf,auc_scores_svm]

    for model_type,auc in zip(model_types,auc_scores): 
        results_yaml['models'][model_type] = {}
        auc_mean_bt = np.mean(auc)
        results_yaml['models'][model_type]['AUC'] = float(round(auc_mean_bt,3))

        bt_lower, bt_upper = np.percentile(auc, [2.5, 97.5])
        results_yaml['models'][model_type]['CI-95%'] = [float(round(bt_lower,3)),float(round(bt_upper,3))]

        if bt_lower > 0.5:
            good_models.append(model_type)

        if auc_mean_bt > best_auc:
            best_auc = auc_mean_bt 
            best_model= model_type

        print(f"{model_type} - AUC (95%-CI): {auc_mean_bt:.3f} ({bt_lower:.3f} - {bt_upper:.3f})")
    
    return results_yaml, good_models, best_model, best_auc