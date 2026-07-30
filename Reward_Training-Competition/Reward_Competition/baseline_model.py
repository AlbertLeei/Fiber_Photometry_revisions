import sys
import os

PROJECT_ROOT = os.path.abspath(os.path.join(os.getcwd(), '..'))
sys.path.append(PROJECT_ROOT)

from rc_extension import Reward_Competition
from pathlib import Path


import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import math
from scipy.stats import ttest_ind

import matplotlib

# Must appear before importing matplotlib.pyplot.
matplotlib.use("TkAgg")

import matplotlib.pyplot as plt

saved_rc_exp_path = r"C:\Users\nancy\Downloads\Preprocessed Photometry Data for Analysis\preprocessed_reward_competition.pkl"

if saved_rc_exp_path:
    rc_exp = Reward_Competition.load_preprocessed(saved_rc_exp_path)
else:
    rc_exp = Reward_Competition(experiment_folder_path=experiment_path, behavior_folder_path=None)
    rc_exp.rtc_processing()
    # rc_exp.read_manual_scoring(manual_scoring_path)
    # rc_exp.merge_data()

    rc_exp.read_and_merge_manual_scoring(manual_scoring_path)
    rc_exp.remove_specified_subjects()   # Remove specified subjects from the analysis
    rc_exp.read_hvl_scoring(hvl_path)
    # rc_exp.read_hvl_scoring_keep_ties(hvl_path)
    # print(rc_exp.trials_df)
    rc_exp.remove_tangles(placeholders= True)   # Remove sound cues and winner array indexes where there are tangles
    rc_exp.extract_da_columns()   # Grab only essential columns for analysis
    rc_exp.find_first_port_entry_after_sound_cue()

#rc_exp.compute_standard_DA(
 #   pre_time=0,
  #  post_time=20,
#)
                


def explode_event_traces(
    df: pd.DataFrame,
    comp_col:      str,
    time_col:      str,
    trace_col:     str,
    array_cols:    list[str]  = None
) -> pd.DataFrame:
    """
    For each session-row in df, explodes each event i into its own row:
      subject_name | comp | time (1d-array) | trace (1d-array) | <other array cols>...
    Drops any events where comp is nan.

    Parameters
    ----------
    df : DataFrame
        Must contain at least columns [subject_name, comp_col, time_col, trace_col]
        and any array_cols you want to carry along.
    comp_col, time_col, trace_col : str
        Column names holding lists/arrays of comps, time axes, and traces.
    array_cols : list[str]
        List of additional column names in `df` whose values are lists/arrays
        of the same length.  Each element at index i will be picked into the
        exploded row.  If None, no extras are grabbed.

    Returns
    -------
    exploded : DataFrame
        One row per event, with scalar comp and array-valued time/trace, plus
        scalar or array values for each array_cols entry.
    """
    if array_cols is None:
        array_cols = []

    rows = []
    for _, row in df.iterrows():
        subj   = row['subject_name']
        comps  = row.get(comp_col)  or []
        times  = row.get(time_col)  or []
        traces = row.get(trace_col) or []
        # get other arrays, default to [] if missing
        extras = {
            col: (row.get(col) or [])
            for col in array_cols
        }

        n = max(len(comps), len(times), len(traces), 
                *[len(extras[col]) for col in array_cols])

        for i in range(n):
            c = comps[i]  if i < len(comps)  else np.nan
            if pd.isna(c):
                continue

            t = times[i]  if i < len(times)  else []
            z = traces[i] if i < len(traces) else []

            # build base dict
            out = {
                'subject_name': subj,
                'comp':         int(c),
                'time':         np.asarray(t, dtype=float),
                'trace':        np.asarray(z, dtype=float),
            }

            # add each extra column element
            for col in array_cols:
                arr = extras[col]
                out[col] = arr[i] if i < len(arr) else np.nan

            rows.append(out)

    return pd.DataFrame(rows)



def explode_event_traces_ties(
    df: pd.DataFrame,
    comp_col:      str,
    time_col:      str,
    trace_col:     str,
    array_cols:    list[str]  = None,
    *,
    tie_mask_col:  str | None = None,     # optional boolean list column marking ties
    tie_tokens:    tuple = ("T", "t", "tie", "Tie", "TIE"),
    keep_ties:     bool = True,           # include tie rows?
    ties_only:     bool = True,          # include ONLY tie rows?
    drop_missing_non_tie: bool = True     # drop rows where comp is missing and not a tie
) -> pd.DataFrame:
    """
    Explode per-event arrays to rows, preserving 'ties'.

    - If `tie_mask_col` is provided, an event is a tie when that mask[i] is True.
    - Otherwise, an event is a tie if comp equals a string in `tie_tokens` OR comp is NaN.
    - Adds an `outcome` column: 'tie' or 'non-tie'.
    - Keeps both original `comp_raw` and a numeric `comp_num` (when castable).

    Returns one row per event with:
      subject_name | outcome | comp_raw | comp_num | time | trace | <array_cols>...
    """
    if array_cols is None:
        array_cols = []

    def _is_tie(i, comps, row):
        # Priority: explicit boolean tie mask if provided
        if tie_mask_col is not None:
            mask = row.get(tie_mask_col) or []
            return (i < len(mask)) and bool(mask[i])
        # Fallback: detect ties from comp token or NaN
        c = comps[i] if i < len(comps) else np.nan
        if isinstance(c, str) and c.strip() in tie_tokens:
            return True
        return pd.isna(c)

    def _to_int_or_nan(x):
        # best-effort numeric cast; return np.nan if not numeric
        try:
            if pd.isna(x): 
                return np.nan
        except Exception:
            pass
        try:
            # allow float-like "3.0" or "3"
            v = float(x)
            if np.isnan(v):
                return np.nan
            return int(v)
        except Exception:
            return np.nan

    rows = []
    for _, row in df.iterrows():
        subj   = row['subject_name']
        comps  = row.get(comp_col)  or []
        times  = row.get(time_col)  or []
        traces = row.get(trace_col) or []
        extras = {col: (row.get(col) or []) for col in array_cols}

        n = max(len(comps), len(times), len(traces), *[len(extras[col]) for col in array_cols] or [0])

        for i in range(n):
            tie = _is_tie(i, comps, row)

            # filtering logic for ties
            if ties_only and not tie:
                continue
            if not keep_ties and tie:
                continue

            c_raw = comps[i] if i < len(comps) else np.nan
            # if not a tie and comp is missing, optionally drop
            if (not tie) and drop_missing_non_tie and pd.isna(c_raw):
                continue

            t = times[i]  if i < len(times)  else []
            z = traces[i] if i < len(traces) else []

            out = {
                'subject_name': subj,
                'outcome':      'tie' if tie else 'non-tie',
                'comp_raw':     c_raw,                         # preserves original token/number
                'comp':     _to_int_or_nan(c_raw),         # numeric when possible, else NaN
                'time':         np.asarray(t, dtype=float),
                'trace':        np.asarray(z, dtype=float),
            }
            for col in array_cols:
                arr = extras[col]
                out[col] = arr[i] if i < len(arr) else np.nan

            rows.append(out)

    return pd.DataFrame(rows)
metrics = [
    'filtered_winner_array', 'HVL_Comp', 'Tone_Time_Axis', 'Tone_Zscore',
    'PE_Time_Axis', 'PE_Zscore', 
    'Tone AUC', 'Tone Max Peak', 'Tone Time of Max Peak', 'Tone Mean Z-score',
    'PE AUC', 'PE Max Peak', 'PE Time of Max Peak', 'PE Mean Z-score',
]

trial_exploded = explode_event_traces(
    rc_exp.da_df,
    comp_col  = 'HVL_Comp',
    time_col  = 'Tone_Time_Axis',
    trace_col = 'Tone_Zscore',
    array_cols=metrics
)
# ============================================================
# PRETRIAL DOPAMINE-ONLY PREDICTION OF CURRENT-TRIAL LABELS
# ============================================================

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.model_selection import (
    StratifiedKFold,
    GridSearchCV,
)
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    roc_auc_score,
    average_precision_score,
    log_loss,
    brier_score_loss,
    classification_report,
    ConfusionMatrixDisplay,
    RocCurveDisplay,
)

RANDOM_STATE = 42
PRETRIAL_WINDOW = (-10, 0)
BIN_WIDTH = 1.0


# ============================================================
# 1. Align trial.zscore to each tone
# ============================================================

# This extracts the existing session/trial-level z-scored signal.
# It does not subtract an additional event-specific baseline.
rc_exp.compute_standard_DA(
    pre_time=10,
    post_time=20,
)


# ============================================================
# 2. Create one row per trial
# ============================================================

def as_event_list(value):
    if isinstance(value, (list, tuple, np.ndarray)):
        return value
    return []


def create_pretrial_trial_dataframe(df):
    rows = []

    for session_row_index, row in df.iterrows():
        subject = str(
            row["subject_name"]
        ).strip().lower()

        session_id = row.get(
            "file name",
            session_row_index,
        )

        winners = as_event_list(
            row.get("filtered_winner_array")
        )
        hvl_labels = as_event_list(
            row.get("HVL_Comp")
        )
        times = as_event_list(
            row.get("Tone_Time_Axis")
        )
        traces = as_event_list(
            row.get("Tone_Zscore")
        )

        # A dopamine trace is required for each model observation.
        n_trials = len(traces)

        for trial_index in range(n_trials):
            rows.append(
                {
                    "subject_name": subject,
                    "session_id": session_id,
                    "trial_index": trial_index,

                    "filtered_winner_array": (
                        winners[trial_index]
                        if trial_index < len(winners)
                        else np.nan
                    ),

                    "HVL_Comp": (
                        hvl_labels[trial_index]
                        if trial_index < len(hvl_labels)
                        else np.nan
                    ),

                    "time": np.asarray(
                        times[trial_index]
                        if trial_index < len(times)
                        else [],
                        dtype=float,
                    ),

                    "trace": np.asarray(
                        traces[trial_index],
                        dtype=float,
                    ),
                }
            )

    return pd.DataFrame(rows)


pretrial_df = create_pretrial_trial_dataframe(
    rc_exp.da_df
)

print(f"Initial trials: {len(pretrial_df)}")
# ============================================================
# 3. Create current-trial labels
# ============================================================

pretrial_df["subject_name"] = (
    pretrial_df["subject_name"]
    .astype("string")
    .str.strip()
    .str.lower()
)

pretrial_df["filtered_winner_array"] = (
    pretrial_df["filtered_winner_array"]
    .astype("string")
    .str.strip()
    .str.lower()
)

invalid_winner = (
    pretrial_df["filtered_winner_array"].isna()
    | pretrial_df[
        "filtered_winner_array"
    ].isin(["tie", "tangle"])
)

# Current-trial win label.
pretrial_df["win"] = np.where(
    invalid_winner,
    np.nan,
    (
        pretrial_df["subject_name"]
        == pretrial_df["filtered_winner_array"]
    ).astype(float),
)

# Current-trial competition label.
pretrial_df["HVL_Comp"] = pd.to_numeric(
    pretrial_df["HVL_Comp"],
    errors="coerce",
)

pretrial_df.loc[
    ~pretrial_df["HVL_Comp"].isin([0, 1]),
    "HVL_Comp",
] = np.nan

# Remove ties and tangles.
pretrial_df = pretrial_df.loc[
    ~invalid_winner
].reset_index(drop=True)

print(f"Trials after removing ties/tangles: {len(pretrial_df)}")
# ============================================================
# 4. Create ten 1-second pretrial dopamine features
# ============================================================

def create_pretrial_trace_features(
    df,
    window=(-10, 0),
    bin_width=1.0,
):
    """
    Calculate the mean dopamine signal in each 1-second bin
    immediately preceding the tone.
    """
    bin_edges = np.arange(
        window[0],
        window[1] + bin_width,
        bin_width,
    )

    feature_names = [
        f"pretrial_DA_{left:g}_{right:g}s"
        for left, right in zip(
            bin_edges[:-1],
            bin_edges[1:],
        )
    ]

    feature_rows = []

    for _, row in df.iterrows():
        time = np.asarray(
            row["time"],
            dtype=float,
        )
        trace = np.asarray(
            row["trace"],
            dtype=float,
        )

        length = min(len(time), len(trace))
        time = time[:length]
        trace = trace[:length]

        valid = np.isfinite(time) & np.isfinite(trace)
        time = time[valid]
        trace = trace[valid]

        row_features = []

        for bin_number, (left, right) in enumerate(
            zip(
                bin_edges[:-1],
                bin_edges[1:],
            )
        ):
            # Include time 0 in the final bin.
            if bin_number == len(bin_edges) - 2:
                mask = (
                    (time >= left)
                    & (time <= right)
                )
            else:
                mask = (
                    (time >= left)
                    & (time < right)
                )

            row_features.append(
                np.nanmean(trace[mask])
                if mask.any()
                else np.nan
            )

        feature_rows.append(row_features)

    return pd.DataFrame(
        feature_rows,
        columns=feature_names,
        index=df.index,
    )


pretrial_features_df = create_pretrial_trace_features(
    pretrial_df,
    window=PRETRIAL_WINDOW,
    bin_width=BIN_WIDTH,
)

pretrial_df = pd.concat(
    [
        pretrial_df,
        pretrial_features_df,
    ],
    axis=1,
)

pretrial_features = (
    pretrial_features_df.columns.tolist()
)

print(f"Pretrial dopamine features: {len(pretrial_features)}")
print(pretrial_features)

# ============================================================
# 5. Define dopamine-only classifiers
# ============================================================

def create_models():
    return {
        "Logistic regression": {
            "pipeline": Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median"
                        ),
                    ),
                    (
                        "scaler",
                        StandardScaler(),
                    ),
                    (
                        "classifier",
                        LogisticRegression(
                            penalty="l2",
                            solver="liblinear",
                            class_weight="balanced",
                            max_iter=5000,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),

            "parameter_grid": {
                "classifier__C": [
                    0.001,
                    0.01,
                    0.1,
                    1,
                    10,
                    100,
                ]
            },

            "has_coefficients": True,
        },

        "RBF SVM": {
            "pipeline": Pipeline(
                [
                    (
                        "imputer",
                        SimpleImputer(
                            strategy="median"
                        ),
                    ),
                    (
                        "scaler",
                        StandardScaler(),
                    ),
                    (
                        "classifier",
                        SVC(
                            kernel="rbf",
                            class_weight="balanced",
                            probability=True,
                            random_state=RANDOM_STATE,
                        ),
                    ),
                ]
            ),

            "parameter_grid": {
                "classifier__C": [
                    0.01,
                    0.1,
                    1,
                    10,
                ],

                "classifier__gamma": [
                    "scale",
                    0.001,
                    0.01,
                    0.1,
                ],
            },

            "has_coefficients": False,
        },
    }
# ============================================================
# 6. Nested cross-validation
# ============================================================

def run_pretrial_dopamine_models(
    df,
    target,
    group_name,
):
    target_values = pd.to_numeric(
        df[target],
        errors="coerce",
    )

    valid_target = target_values.isin([0, 1])

    task_df = df.loc[
        valid_target
    ].reset_index(drop=True)

    y = (
        target_values.loc[valid_target]
        .astype(int)
        .to_numpy()
    )

    X = task_df[
        pretrial_features
    ].apply(
        pd.to_numeric,
        errors="coerce",
    )

    class_counts = (
        pd.Series(y)
        .value_counts()
        .sort_index()
    )

    print(f"\n{'=' * 70}")
    print(f"Group: {group_name}")
    print(f"Current-trial target: {target}")
    print(f"Trials: {len(y)}")
    print(f"Class counts: {class_counts.to_dict()}")

    if len(class_counts) < 2:
        print("Skipped: only one target class is present.")
        return [], [], [], []

    n_outer_folds = min(
        5,
        int(class_counts.min()),
    )

    if n_outer_folds < 2:
        print(
            "Skipped: insufficient minority-class trials."
        )
        return [], [], [], []

    outer_cv = StratifiedKFold(
        n_splits=n_outer_folds,
        shuffle=True,
        random_state=RANDOM_STATE,
    )

    # Store splits so both classifiers use identical test trials.
    outer_splits = list(
        outer_cv.split(X, y)
    )

    result_rows = []
    fold_rows = []
    coefficient_rows = []
    prediction_frames = []

    for model_name, specification in create_models().items():
        oof_prediction = np.full(
            len(y),
            np.nan,
        )

        oof_probability = np.full(
            len(y),
            np.nan,
        )

        oof_fold = np.full(
            len(y),
            -1,
            dtype=int,
        )

        model_fold_rows = []

        for fold_number, (
            train_index,
            test_index,
        ) in enumerate(
            outer_splits,
            start=1,
        ):
            X_train = X.iloc[train_index]
            X_test = X.iloc[test_index]

            y_train = y[train_index]
            y_test = y[test_index]

            training_counts = (
                pd.Series(y_train)
                .value_counts()
            )

            n_inner_folds = min(
                3,
                int(training_counts.min()),
            )

            if n_inner_folds < 2:
                raise ValueError(
                    "Insufficient minority-class observations "
                    "for inner cross-validation."
                )

            inner_cv = StratifiedKFold(
                n_splits=n_inner_folds,
                shuffle=True,
                random_state=(
                    RANDOM_STATE
                    + fold_number
                ),
            )

            search = GridSearchCV(
                estimator=specification["pipeline"],
                param_grid=specification[
                    "parameter_grid"
                ],
                scoring="roc_auc",
                cv=inner_cv,
                refit=True,
                n_jobs=-1,
            )

            search.fit(
                X_train,
                y_train,
            )

            best_model = search.best_estimator_

            prediction = best_model.predict(
                X_test
            )

            probability = (
                best_model.predict_proba(
                    X_test
                )[:, 1]
            )

            oof_prediction[test_index] = prediction
            oof_probability[test_index] = probability
            oof_fold[test_index] = fold_number

            fold_result = {
                "group": group_name,
                "target": target,
                "model": model_name,
                "fold": fold_number,
                "n_test_trials": len(test_index),
                "roc_auc": roc_auc_score(
                    y_test,
                    probability,
                ),
                "balanced_accuracy": (
                    balanced_accuracy_score(
                        y_test,
                        prediction,
                    )
                ),
                "average_precision": (
                    average_precision_score(
                        y_test,
                        probability,
                    )
                ),
                "log_loss": log_loss(
                    y_test,
                    probability,
                    labels=[0, 1],
                ),
                "brier_score": (
                    brier_score_loss(
                        y_test,
                        probability,
                    )
                ),
                "best_parameters": str(
                    search.best_params_
                ),
            }

            fold_rows.append(fold_result)
            model_fold_rows.append(fold_result)

            if specification["has_coefficients"]:
                coefficients = (
                    best_model
                    .named_steps["classifier"]
                    .coef_[0]
                )

                for feature, coefficient in zip(
                    pretrial_features,
                    coefficients,
                ):
                    coefficient_rows.append(
                        {
                            "group": group_name,
                            "target": target,
                            "model": model_name,
                            "fold": fold_number,
                            "feature": feature,
                            "coefficient": coefficient,
                            "absolute_coefficient": abs(
                                coefficient
                            ),
                            "selected_C": (
                                search.best_params_[
                                    "classifier__C"
                                ]
                            ),
                        }
                    )

        oof_prediction = oof_prediction.astype(int)
        model_fold_df = pd.DataFrame(
            model_fold_rows
        )

        pooled_result = {
            "group": group_name,
            "target": target,
            "model": model_name,
            "n_trials": len(y),
            "class_0": int((y == 0).sum()),
            "class_1": int((y == 1).sum()),
            "n_features": X.shape[1],
            "outer_folds": n_outer_folds,

            "oof_accuracy": accuracy_score(
                y,
                oof_prediction,
            ),

            "oof_balanced_accuracy": (
                balanced_accuracy_score(
                    y,
                    oof_prediction,
                )
            ),

            "oof_roc_auc": roc_auc_score(
                y,
                oof_probability,
            ),

            "oof_average_precision": (
                average_precision_score(
                    y,
                    oof_probability,
                )
            ),

            "oof_log_loss": log_loss(
                y,
                oof_probability,
                labels=[0, 1],
            ),

            "oof_brier_score": (
                brier_score_loss(
                    y,
                    oof_probability,
                )
            ),

            "fold_auc_mean": (
                model_fold_df["roc_auc"].mean()
            ),

            "fold_auc_sem": (
                model_fold_df["roc_auc"].sem()
            ),
        }

        result_rows.append(pooled_result)

        prediction_df = task_df[
            [
                "subject_name",
                "session_id",
                "trial_index",
            ]
        ].copy()

        prediction_df["group"] = group_name
        prediction_df["target"] = target
        prediction_df["model"] = model_name
        prediction_df["true_label"] = y
        prediction_df["predicted_label"] = (
            oof_prediction
        )
        prediction_df[
            "probability_class_1"
        ] = oof_probability
        prediction_df["outer_fold"] = oof_fold

        prediction_frames.append(
            prediction_df
        )

        print(f"\n{model_name}")
        print(
            f"OOF ROC AUC: "
            f"{pooled_result['oof_roc_auc']:.3f}"
        )
        print(
            f"OOF balanced accuracy: "
            f"{pooled_result['oof_balanced_accuracy']:.3f}"
        )
        print(
            f"Fold AUC: "
            f"{pooled_result['fold_auc_mean']:.3f} ± "
            f"{pooled_result['fold_auc_sem']:.3f} SEM"
        )

        print(
            classification_report(
                y,
                oof_prediction,
                digits=3,
                zero_division=0,
            )
        )

    return (
        result_rows,
        fold_rows,
        coefficient_rows,
        prediction_frames,
    )# ============================================================
# 7. Run n and p groups separately
# ============================================================

n_pretrial = pretrial_df[
    pretrial_df[
        "subject_name"
    ].str.startswith(
        "n",
        na=False,
    )
].copy()

p_pretrial = pretrial_df[
    pretrial_df[
        "subject_name"
    ].str.startswith(
        "p",
        na=False,
    )
].copy()

groups = {
    "n group": n_pretrial,
    "p group": p_pretrial,
}

targets = [
    "win",
    "HVL_Comp",
]

all_results = []
all_fold_results = []
all_coefficients = []
all_predictions = []

for group_name, group_df in groups.items():
    for target in targets:
        (
            results,
            folds,
            coefficients,
            predictions,
        ) = run_pretrial_dopamine_models(
            df=group_df,
            target=target,
            group_name=group_name,
        )

        all_results.extend(results)
        all_fold_results.extend(folds)
        all_coefficients.extend(coefficients)
        all_predictions.extend(predictions)


pretrial_results = pd.DataFrame(
    all_results
)

pretrial_fold_results = pd.DataFrame(
    all_fold_results
)

pretrial_coefficients = pd.DataFrame(
    all_coefficients
)

pretrial_predictions = pd.concat(
    all_predictions,
    ignore_index=True,
)
# ============================================================
# 8. Summarize results
# ============================================================

result_columns = [
    "group",
    "target",
    "model",
    "n_trials",
    "class_0",
    "class_1",
    "oof_roc_auc",
    "oof_balanced_accuracy",
    "oof_average_precision",
    "oof_log_loss",
    "oof_brier_score",
    "fold_auc_mean",
    "fold_auc_sem",
]

pretrial_results[
    result_columns
].sort_values(
    [
        "group",
        "target",
        "oof_roc_auc",
    ],
    ascending=[
        True,
        True,
        False,
    ],
)
# ============================================================
# 9. Plot cross-validated performance
# ============================================================

g = sns.catplot(
    data=pretrial_results,
    kind="bar",
    x="target",
    y="fold_auc_mean",
    hue="model",
    col="group",
    errorbar=None,
    height=5,
    aspect=1.1,
)

for group_index, group_name in enumerate(
    pretrial_results["group"].unique()
):
    ax = g.axes.flat[group_index]

    subset = pretrial_results[
        pretrial_results["group"] == group_name
    ]

    # Seaborn bar order follows target, then hue.
    target_order = list(
        subset["target"].unique()
    )
    model_order = list(
        subset["model"].unique()
    )

    # Add SEM manually if desired.
    for container in ax.containers:
        ax.bar_label(
            container,
            fmt="%.2f",
            padding=3,
        )

    ax.axhline(
        0.5,
        color="gray",
        linestyle="--",
    )
    ax.set_ylim(0, 1)

g.set_axis_labels(
    "Current-trial label",
    "Mean held-out fold ROC AUC",
)

g.fig.subplots_adjust(top=0.82)
g.fig.suptitle(
    "Current-trial behavior predicted only from −10 to 0 s dopamine"
)

plt.show()
output_folder = Path(__file__).resolve().parent / "baseline_model_results"
output_folder.mkdir(
    parents=True,
    exist_ok=True,
)

pretrial_results.to_csv(
    output_folder / "pretrial_model_results.csv",
    index=False,
)

pretrial_fold_results.to_csv(
    output_folder / "pretrial_fold_results.csv",
    index=False,
)

pretrial_coefficients.to_csv(
    output_folder / "pretrial_coefficients.csv",
    index=False,
)

pretrial_predictions.to_csv(
    output_folder / "pretrial_predictions.csv",
    index=False,
)

print(
    f"\nResults saved to: {output_folder}",
    flush=True,
)

output_folder = (
    Path(__file__).resolve().parent
    / "baseline_model_results"
)

output_folder.mkdir(
    parents=True,
    exist_ok=True,
)

plot_path = (
    output_folder
    / "pretrial_model_auc.png"
)

g.fig.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight",
)

print(
    f"Plot saved to: {plot_path}",
    flush=True,
)

# Keep the plot window open.
plt.show(block=True)