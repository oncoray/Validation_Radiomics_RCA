"""Clinical discrimination and paired bootstrap utilities from the original analysis."""
import numpy as np
import pandas as pd
from datetime import datetime as dt
from scipy.stats import mannwhitneyu
from sklearn.utils import resample
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

def ci_bootstrap_auc(y_test, y, n_bootstraps=1000, random_state=42):
    rng = np.random.RandomState(random_state)
    bootstrapped_scores = []

    for i in range(n_bootstraps):
        y_test_resampled, y_resampled = resample(y_test, y, random_state=rng)
        if len(np.unique(y_resampled)) < 2:
            continue
        score = roc_auc_score(y_test_resampled, y_resampled)
        bootstrapped_scores.append(score)

    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()

    lower_bound = np.percentile(sorted_scores, 2.5)
    upper_bound = np.percentile(sorted_scores, 97.5)

    return lower_bound, upper_bound

def ci_bootstrap_c_index(time, risk, event, n_bootstraps=1000, random_state=42):
    from lifelines.utils import concordance_index
    rng = np.random.RandomState(random_state)
    bootstrapped_scores = []

    for i in range(n_bootstraps):
        time_resampled, risk_resampled, event_resampled = resample(time, risk, event, random_state=rng)
        if len(np.unique(event_resampled)) < 2:
            continue
        score = concordance_index(time_resampled, -risk_resampled, event_resampled)
        bootstrapped_scores.append(score)

    sorted_scores = np.array(bootstrapped_scores)
    sorted_scores.sort()

    lower_bound = np.percentile(sorted_scores, 2.5)
    upper_bound = np.percentile(sorted_scores, 97.5)

    return lower_bound, upper_bound

def paired_bootstrap_difference(
    y,
    pred1,
    pred2,
    metric,
    n_bootstraps=2000,
    random_state=42
):
    rng = np.random.default_rng(random_state)

    y = np.asarray(y)
    pred1 = np.asarray(pred1)
    pred2 = np.asarray(pred2)

    n = len(y)

    metric1 = metric(y, pred1)
    metric2 = metric(y, pred2)
    observed_diff = metric1 - metric2

    differences = []

    for _ in range(n_bootstraps):
        idx = rng.choice(n, size=n, replace=True)

        try:
            m1 = metric(y[idx], pred1[idx])
            m2 = metric(y[idx], pred2[idx])

            differences.append(m1 - m2)

        except ValueError:
            # e.g. AUC undefined if only one class occurs
            continue

    differences = np.asarray(differences)

    ci_low, ci_high = np.percentile(
        differences, [2.5, 97.5]
    )

    return {
        "metric1": metric1,
        "metric2": metric2,
        "difference": observed_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "bootstrap_differences": differences
    }

def p_value_from_bootstrap(bootstrap_differences):
    """
    Compute a two-sided p-value from bootstrap differences.

    Parameters
    ----------
    differences : array-like
        Bootstrap differences.

    Returns
    -------
    float
        Two-sided p-value.
    """
    n = len(bootstrap_differences)

    n_lower = np.sum(bootstrap_differences <= 0)
    n_upper = np.sum(bootstrap_differences >= 0)

    p_value = 2 * min(
        (n_lower + 1) / (n + 1),
        (n_upper + 1) / (n + 1)
    )

    p_value = min(p_value, 1.0)
    return p_value

def survival_data(df, duration_tps, ref_tp, event_cols, legacy_event_times=True):
    """Prepare survival endpoint; retain original event-time handling by default."""
    df = df[df[ref_tp].notna()].copy()
    df['nodes'] = df['cN'].apply(lambda x: 1 if x > 0 else 0)
    df['event_time'] = 10000000
    df['event'] = 0
    for event in event_cols:
        df.loc[df[event] == 1, 'event'] = 1
    for i in df.index:
        for event, time in zip(event_cols, duration_tps):
            if df.loc[i, event] == 1:
                days = (dt.strptime(df.loc[i, time], "%d.%m.%Y") - dt.strptime(df.loc[i, ref_tp], "%d.%m.%Y")).days
                if days < df.loc[i, 'event_time']:
                    df.loc[i, 'event_time'] = days
            elif legacy_event_times or df.loc[i, 'event'] == 0:
                df.loc[i, 'event_time'] = (dt.strptime(df.loc[i, 'last_fu'], "%d.%m.%Y") - dt.strptime(df.loc[i, ref_tp], "%d.%m.%Y")).days
    return df[df['event_time'] >= 90].copy()


def evaluate_response(df, threshold, predictors):
    """Original univariate discrimination and Mann–Whitney comparison."""
    df_trg = df.dropna(subset=['TRG']).copy()
    df_trg['response'] = (df_trg['TRG'] >= threshold).astype(int)
    df_trg['nodes'] = df_trg['cN'].apply(lambda x: 1 if x > 0 else 0)
    df_nr = df_trg[df_trg['response'] == 0]
    df_r = df_trg[df_trg['response'] == 1]
    rows = []
    for col in predictors:
        stat, p = mannwhitneyu(df_nr[col], df_r[col], nan_policy='omit')
        data = df_trg[[col, 'response']].dropna()
        X, y = data[col], data['response']
        auc_score = roc_auc_score(y, X)
        lower_ci, upper_ci = ci_bootstrap_auc(y, X)
        if auc_score < 0.5:
            auc_score = 1 - auc_score
            lower_ci, upper_ci = 1 - upper_ci, 1 - lower_ci
        rows.append(dict(predictor=col, n=len(data), result=auc_score, ci_low=lower_ci, ci_up=upper_ci, p_value=p))
    return pd.DataFrame(rows)


def evaluate_survival(df, predictors):
    """Original univariate Cox p-values and raw-predictor discrimination."""
    from lifelines import CoxPHFitter
    from lifelines.utils import concordance_index
    rows = []
    for col in predictors:
        data = df[['event_time', 'event', col]].dropna().copy()
        data[col] = StandardScaler().fit_transform(data[[col]])
        cph = CoxPHFitter()
        cph.fit(data, duration_col='event_time', event_col='event')
        p_value = cph.summary.loc[col, 'p']
        c_index = concordance_index(data['event_time'], data[col], data['event'])
        lower_ci, upper_ci = ci_bootstrap_c_index(data['event_time'], -data[col], data['event'], n_bootstraps=1000, random_state=42)
        if c_index < 0.5:
            c_index = 1 - c_index
            lower_ci, upper_ci = 1 - upper_ci, 1 - lower_ci
        rows.append(dict(predictor=col, n=len(data), result=c_index, ci_low=lower_ci, ci_up=upper_ci, p_value=p_value))
    return pd.DataFrame(rows)
