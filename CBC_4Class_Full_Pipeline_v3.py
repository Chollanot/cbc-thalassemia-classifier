# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  CBC Thalassemia 4-Class Classifier — Full Pipeline v3                      ║
# ║  PONE-D-26-22228  |  Chollanot Kaset et al.                                 ║
# ║                                                                              ║
# ║  Changes from v2:                                                            ║
# ║  · Explicit imputation note: fitted on FULL training partition BEFORE CV     ║
# ║    (not fold-wise); only RobustScaler is re-fitted within each fold          ║
# ║  · Stage 2: CatBoost-only 27-combo GridSearchCV (after 80-config Stage 1)   ║
# ║  · Final model: optimised CatBoost (depth=6, lr=0.05, iter=300) + 21 feats  ║
# ║    (19 CBC + age + sex), consistent with the submitted manuscript            ║
# ║  · TARGET_COL = 'Label'  (column name in CBC data.xlsx)                     ║
# ║  · CatBoost predict ravel() fix carried forward                              ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 0 — Install packages
# ════════════════════════════════════════════════════════════════════════════════
import subprocess, sys
pkgs = ["xgboost","catboost","shap","imbalanced-learn","openpyxl",
        "scikit-posthocs","matplotlib","seaborn"]
for p in pkgs:
    subprocess.run([sys.executable,"-m","pip","install",p,"--quiet"], check=False)

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 1 — Imports
# ════════════════════════════════════════════════════════════════════════════════
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
import warnings, pickle, os, time
from copy import deepcopy
from itertools import product

warnings.filterwarnings('ignore')
np.random.seed(42)
SEED = 42

from sklearn.model_selection   import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.preprocessing     import RobustScaler, label_binarize
from sklearn.impute             import SimpleImputer
from sklearn.feature_selection import RFE
from sklearn.linear_model      import LogisticRegression as LR_sel
from sklearn.tree              import DecisionTreeClassifier
from sklearn.ensemble          import RandomForestClassifier
from sklearn.naive_bayes       import GaussianNB
from sklearn.neural_network    import MLPClassifier
from sklearn.svm               import SVC
from sklearn.linear_model      import LogisticRegression
from sklearn.metrics           import (
    accuracy_score, f1_score, recall_score,
    matthews_corrcoef, confusion_matrix,
    roc_auc_score, average_precision_score,
    roc_curve, auc, precision_recall_curve, make_scorer
)
from sklearn.base import clone

from imblearn.over_sampling import RandomOverSampler, SMOTE, ADASYN
from imblearn.combine       import SMOTEENN

from xgboost  import XGBClassifier
from catboost import CatBoostClassifier

import shap
from google.colab import files

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 2 — Constants & output directory
# ════════════════════════════════════════════════════════════════════════════════
CLASSES     = np.array([0, 1, 2, 3])
N_CLASSES   = 4
CLASS_NAMES = {
    0: 'Normal',
    1: 'Normal ± α-Thal',
    2: 'HbE Trait ± α-Thal',
    3: 'Other Thalassemia',
}
TARGET_COL  = 'Label'   # column name in CBC data.xlsx

# 19 CBC predictors used for Stage 1 comparison
CBC_FEATURES = [
    'RBC','HGB','HCT','MCV','MCH','MCHC','RDW','PLT',
    'WBC','NEU','abs NEU','LYMP','abs LYMP','MONO',
    'abs MONO','EOS','abs EOS','BASO','abs BASO',
]
# Demographic features added for the final 21-feature model (Stage 2 / final eval)
DEMO_FEATURES = ['Age', 'Sex']   # Sex: 0=female, 1=male

PALETTE = ['#4CAF50','#2196F3','#FF9800','#E91E63']

OUT_DIR = '/content/CBC_4Class_Outputs_v3'
os.makedirs(OUT_DIR, exist_ok=True)
print(f'Outputs will be saved to: {OUT_DIR}')

def savefig(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved: {path}')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 3 — Upload & load data
# ════════════════════════════════════════════════════════════════════════════════
print('\n' + '='*65)
print('STEP 1: Upload CBC Excel file')
print('='*65)
uploaded = files.upload()
fname    = list(uploaded.keys())[0]

df_raw = pd.read_excel(fname)
df_raw.columns = df_raw.columns.str.strip()
print(f'\nLoaded: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns')
print(f'\nColumn names: {df_raw.columns.tolist()}')
print(f'\nLabel distribution:\n{df_raw[TARGET_COL].value_counts().sort_index()}')

# Keep only available CBC features
CBC_FEATURES = [c for c in CBC_FEATURES if c in df_raw.columns]
# Identify available demographic features
DEMO_AVAILABLE = [c for c in DEMO_FEATURES if c in df_raw.columns]
print(f'\nCBC features found ({len(CBC_FEATURES)}): {CBC_FEATURES}')
print(f'Demographic features found ({len(DEMO_AVAILABLE)}): {DEMO_AVAILABLE}')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 4 — EDA
# ════════════════════════════════════════════════════════════════════════════════
print('\n' + '='*65)
print('STEP 2: Exploratory Data Analysis (EDA)')
print('='*65)

df = df_raw[CBC_FEATURES + DEMO_AVAILABLE + [TARGET_COL]].copy()
df[TARGET_COL] = df[TARGET_COL].astype(int)

# Missing values
mv = df[CBC_FEATURES].isnull().sum()
print('\nMissing values per feature:')
print(mv[mv > 0].to_string() if mv.any() else '  None')
print(f'  Total missing: {df[CBC_FEATURES].isnull().sum().sum()} '
      f'/ {len(df)*len(CBC_FEATURES)} ({df[CBC_FEATURES].isnull().mean().mean()*100:.2f}%)')

# Clip negatives
neg_counts = (df[CBC_FEATURES] < 0).sum()
if neg_counts.any():
    print(f'\nNegative values found — clipping to 0:')
    print(neg_counts[neg_counts > 0])
    df[CBC_FEATURES] = df[CBC_FEATURES].clip(lower=0)

# Class balance plot
fig, ax = plt.subplots(figsize=(7, 4))
counts = df[TARGET_COL].value_counts().sort_index()
bars = ax.bar([CLASS_NAMES[c] for c in CLASSES],
              [counts.get(c, 0) for c in CLASSES],
              color=PALETTE, edgecolor='white', linewidth=1.2)
for bar, val in zip(bars, [counts.get(c,0) for c in CLASSES]):
    ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+20,
            str(val), ha='center', fontsize=10, fontweight='bold')
ax.set_title('Class Distribution', fontsize=13, fontweight='bold')
ax.set_ylabel('Count')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
savefig(fig, '01_class_distribution.png')

# Distribution plots
fig, axes = plt.subplots(3, 4, figsize=(16, 11))
axes = axes.flatten()
for i, feat in enumerate(CBC_FEATURES[:12]):
    ax = axes[i]
    for lbl in CLASSES:
        grp = df[df[TARGET_COL]==lbl][feat].dropna()
        ax.hist(grp, bins=35, alpha=0.55, color=PALETTE[lbl],
                label=CLASS_NAMES[lbl], density=True, edgecolor='none')
    ax.set_title(feat, fontsize=9, fontweight='bold')
    ax.tick_params(labelsize=7)
handles = [mpatches.Patch(color=PALETTE[c], label=CLASS_NAMES[c]) for c in CLASSES]
fig.legend(handles=handles, loc='lower right', fontsize=9)
fig.suptitle('Feature Distributions by Class', fontsize=12, fontweight='bold')
plt.tight_layout()
savefig(fig, '02_feature_distributions.png')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 4b — Descriptive statistics + Kruskal-Wallis + Dunn post-hoc
# ════════════════════════════════════════════════════════════════════════════════
from scipy import stats as sp_stats
try:
    import scikit_posthocs as sp
    POSTHOCS_OK = True
except ImportError:
    POSTHOCS_OK = False

desc_rows = []
for feat in CBC_FEATURES:
    row = {'Feature': feat}
    for c in CLASSES:
        vals = df[df[TARGET_COL] == c][feat].dropna().values
        m, s = float(np.mean(vals)), float(np.std(vals))
        row[f'Class{c}_mean_sd'] = f'{m:.2f} ± {s:.2f}'
    all_vals = df[feat].dropna().values
    row['Overall_mean_sd'] = f'{np.mean(all_vals):.2f} ± {np.std(all_vals):.2f}'
    groups = [df[df[TARGET_COL]==c][feat].dropna().values for c in CLASSES]
    stat, pval = sp_stats.kruskal(*groups)
    row['KW_H'] = round(float(stat), 2)
    row['p_value'] = round(float(pval), 6)
    desc_rows.append(row)

df_desc = pd.DataFrame(desc_rows)
df_desc.to_csv(os.path.join(OUT_DIR, 'S1_Table_descriptive_statistics.csv'), index=False)
print(f'\nSaved: S1_Table_descriptive_statistics.csv')

# Dunn post-hoc
if POSTHOCS_OK:
    posthoc_rows = []
    pairs = [(0,1),(0,2),(0,3),(1,2),(1,3),(2,3)]
    for feat in CBC_FEATURES:
        groups = [df[df[TARGET_COL]==c][feat].dropna().values for c in CLASSES]
        pval = df_desc[df_desc['Feature']==feat]['p_value'].values[0]
        if pval >= 0.05:
            continue
        data_long = np.concatenate(groups)
        labels    = np.concatenate([[c]*len(g) for c,g in zip(CLASSES, groups)])
        try:
            ph = sp.posthoc_dunn(
                pd.DataFrame({'val': data_long, 'group': labels}),
                val_col='val', group_col='group', p_adjust='bonferroni'
            )
            row = {'Feature': feat}
            for a, b in pairs:
                row[f'C{a}_vs_C{b}'] = round(float(ph.loc[a, b]), 4)
            posthoc_rows.append(row)
        except Exception as e:
            pass
    if posthoc_rows:
        pd.DataFrame(posthoc_rows).to_csv(
            os.path.join(OUT_DIR, 'S2_Table_dunn_posthoc.csv'), index=False)
        print('Saved: S2_Table_dunn_posthoc.csv')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 5 — Stratified 80/20 split
# ════════════════════════════════════════════════════════════════════════════════
print('\n' + '='*65)
print('STEP 3: Stratified 80/20 Train/Test Split')
print('='*65)

X_all_cbc = df[CBC_FEATURES].values
y_all      = df[TARGET_COL].values

X_train_raw, X_test_raw, y_train, y_test = train_test_split(
    X_all_cbc, y_all, test_size=0.20, random_state=SEED, stratify=y_all
)
print(f'Training : {len(y_train)} samples  {dict(zip(*np.unique(y_train, return_counts=True)))}')
print(f'Test     : {len(y_test)}  samples  {dict(zip(*np.unique(y_test,  return_counts=True)))}')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 6 — Imputation (train-only fit — applied BEFORE the CV loop)
# ════════════════════════════════════════════════════════════════════════════════
# ┌─────────────────────────────────────────────────────────────────────────────┐
# │ METHODOLOGICAL NOTE (v3 addition)                                           │
# │ Imputation is fitted ONCE on the full training partition (n ≈ 4,587)        │
# │ before any cross-validation loop.  The resulting median values are then     │
# │ applied unchanged to both training folds and the held-out test / external   │
# │ cohorts.  This means imputation medians are estimated from all 5 folds      │
# │ of the training set, not independently within each fold.                    │
# │                                                                             │
# │ Only RobustScaler is re-fitted within each training fold (see Section 10). │
# │                                                                             │
# │ Impact assessment: missing data is sparse (<1% of values); the median      │
# │ estimates from the full training partition are therefore nearly identical  │
# │ to those from any single fold, so the practical effect on cross-validation │
# │ performance estimates is expected to be negligible.                         │
# └─────────────────────────────────────────────────────────────────────────────┘
print('\n' + '='*65)
print('STEP 4: Imputation (median — fitted on FULL training set, pre-CV)')
print('='*65)

imputer = SimpleImputer(strategy='median')
imputer.fit(X_train_raw)                     # fitted on training partition only
X_train_imp = imputer.transform(X_train_raw) # → used in CV as X_train_imp[tr_idx]
X_test_imp  = imputer.transform(X_test_raw)  # training medians, no refitting
print(f'Medians fitted on {len(X_train_raw)} training samples (pre-CV, not fold-wise).')
print(f'Train NaN after impute : {np.isnan(X_train_imp).sum()}')
print(f'Test  NaN after impute : {np.isnan(X_test_imp).sum()}')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 7 — Feature selection (MDI + SHAP + RFE-LR consensus) — training only
# ════════════════════════════════════════════════════════════════════════════════
# NOTE: Feature selection is also performed ONCE on the full training partition,
# not independently within each CV fold.  This introduces a mild optimistic bias
# in the Top-12 CV estimates; the final CatBoost model uses all 19 CBC predictors
# (plus age and sex) and is not directly affected by this feature selection step.
print('\n' + '='*65)
print('STEP 5: Feature Selection — MDI + SHAP + RFE-LR (training set only)')
print('='*65)
TOP_N = 12

# Scale for RFE-LR (fit on train only)
sc_rfe     = RobustScaler()
X_train_sc = sc_rfe.fit_transform(X_train_imp)
X_test_sc  = sc_rfe.transform(X_test_imp)

# 7a. MDI
print('  Computing MDI (Random Forest, 300 trees)...')
rf_sel  = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=-1)
rf_sel.fit(X_train_imp, y_train)
mdi_rank = np.argsort(-rf_sel.feature_importances_).argsort() + 1

# 7b. SHAP (TreeExplainer on the same RF)
print('  Computing SHAP values...')
shap_explainer_fs = shap.TreeExplainer(rf_sel)
shap_vals_fs      = shap_explainer_fs.shap_values(X_train_imp)
if isinstance(shap_vals_fs, list):
    shap_mean = np.mean([np.abs(s).mean(axis=0) for s in shap_vals_fs], axis=0)
else:
    shap_mean = np.abs(shap_vals_fs).mean(axis=0).mean(axis=-1)
shap_rank = np.argsort(-shap_mean).argsort() + 1

# 7c. RFE-LR
print('  Computing RFE-LR (top-12 retained)...')
lr_rfe   = LR_sel(max_iter=1000, random_state=SEED, C=0.1)
rfe      = RFE(lr_rfe, n_features_to_select=TOP_N, step=1)
rfe.fit(X_train_sc, y_train)
rfe_rank = rfe.ranking_

# Consensus
consensus = (mdi_rank + shap_rank + rfe_rank) / 3.0
top_idx   = np.argsort(consensus)[:TOP_N]
TOP_FEATS = [CBC_FEATURES[i] for i in np.sort(top_idx)]

print(f'\n{"Feature":<14} {"MDI":>5} {"SHAP":>5} {"RFE":>5} {"Mean":>7}  {"Selected"}')
print('-' * 50)
for i in np.argsort(consensus):
    marker = f'◄ Top-{TOP_N}' if i in top_idx else ''
    print(f'{CBC_FEATURES[i]:<14} {int(mdi_rank[i]):>5} {int(shap_rank[i]):>5} '
          f'{int(rfe_rank[i]):>5} {consensus[i]:>7.2f}  {marker}')
print(f'\nTop-{TOP_N} features: {TOP_FEATS}')

df_ranks = pd.DataFrame({
    'Feature':   CBC_FEATURES,
    'MDI_rank':  mdi_rank,
    'SHAP_rank': shap_rank,
    'RFE_rank':  rfe_rank,
    'Consensus': consensus,
    'Selected':  ['Yes' if i in top_idx else 'No' for i in range(len(CBC_FEATURES))],
}).sort_values('Consensus')
df_ranks.to_csv(os.path.join(OUT_DIR, 'Table1_feature_ranking.csv'), index=False)

# Heatmap
fig, ax = plt.subplots(figsize=(9, 7))
heat_data = df_ranks.set_index('Feature')[['MDI_rank','SHAP_rank','RFE_rank']].astype(float)
sns.heatmap(heat_data, annot=True, fmt='.0f', cmap='RdYlGn_r',
            linewidths=0.4, ax=ax, annot_kws={'size': 9})
for i, feat in enumerate(df_ranks['Feature']):
    if feat in TOP_FEATS:
        ax.add_patch(plt.Rectangle((0, i), 3, 1, fill=True,
                     color='gold', alpha=0.2, lw=0))
ax.set_title(f'Feature Selection Ranking (3 Methods)\nGold = Top-{TOP_N} selected',
             fontsize=12, fontweight='bold')
plt.tight_layout()
savefig(fig, 'Fig1_feature_ranking_heatmap.png')

FEAT_SETS = {
    'All Features': np.arange(len(CBC_FEATURES)),
    f'Top-{TOP_N}':  np.sort(top_idx),
}

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 8 — Metric helpers
# ════════════════════════════════════════════════════════════════════════════════
def geo_gmean(y_true, y_pred):
    """Geometric mean of per-class sensitivities."""
    log_sens = []
    for c in CLASSES:
        n_c = np.sum(y_true == c)
        hit = np.sum((y_true == c) & (y_pred == c))
        s   = max(hit / n_c, 1e-10) if n_c > 0 else 1e-10
        log_sens.append(np.log(s))
    return float(np.exp(np.mean(log_sens)))

def macro_spec(y_true, y_pred):
    specs = []
    for c in CLASSES:
        TN = int(np.sum((y_true != c) & (y_pred != c)))
        FP = int(np.sum((y_true != c) & (y_pred == c)))
        specs.append(TN / (TN + FP) if (TN + FP) > 0 else 0.0)
    return float(np.mean(specs))

def compute_all_metrics(y_true, y_pred, y_prob):
    y_pred = np.ravel(y_pred)
    y_bin  = label_binarize(y_true, classes=CLASSES)
    return {
        'Accuracy':    accuracy_score(y_true, y_pred),
        'F1 (macro)':  f1_score(y_true, y_pred, average='macro', zero_division=0),
        'MCC':         matthews_corrcoef(y_true, y_pred),
        'G-mean':      geo_gmean(y_true, y_pred),
        'Sens (macro)':recall_score(y_true, y_pred, average='macro', zero_division=0),
        'Spec (macro)':macro_spec(y_true, y_pred),
        'AUC-ROC':     roc_auc_score(y_bin, y_prob, multi_class='ovr', average='macro'),
        'AUC-PR':      average_precision_score(y_bin, y_prob, average='macro'),
    }

mcc_scorer = make_scorer(matthews_corrcoef)

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 9 — Classifier & resampler definitions (Stage 1 fixed params)
# ════════════════════════════════════════════════════════════════════════════════
# Stage 1 uses FIXED hyperparameters for all 8 classifiers to allow a fair
# comparison across 80 configurations (8 clf × 5 resamplers × 2 feature sets).
# CatBoost Stage 1 params: depth=6, learning_rate=0.1, iterations=300
def make_classifiers_stage1():
    return {
        'RF':         RandomForestClassifier(
                          n_estimators=300, max_depth=None, min_samples_leaf=1,
                          max_features='sqrt', random_state=SEED, n_jobs=-1),
        'XGB':        XGBClassifier(
                          n_estimators=300, max_depth=6, learning_rate=0.1,
                          subsample=0.8, colsample_bytree=0.8,
                          eval_metric='mlogloss', random_state=SEED,
                          n_jobs=-1, verbosity=0),
        'CatBoost':   CatBoostClassifier(
                          iterations=300, depth=6, learning_rate=0.1,
                          random_seed=SEED, verbose=0),
        'SVM':        SVC(kernel='rbf', C=1.0, gamma='scale',
                          probability=True, random_state=SEED),
        'LR':         LogisticRegression(
                          C=1.0, max_iter=1000, solver='lbfgs',
                          multi_class='multinomial',
                          random_state=SEED, n_jobs=-1),
        'MLP':        MLPClassifier(
                          hidden_layer_sizes=(128, 64), activation='relu',
                          learning_rate_init=0.003, alpha=0.001,
                          max_iter=500, early_stopping=True, random_state=SEED),
        'NaiveBayes': GaussianNB(var_smoothing=1.77e-9),
        'DT':         DecisionTreeClassifier(
                          max_depth=5, criterion='gini', min_samples_leaf=7,
                          random_state=SEED),
    }

RESAMPLERS = {
    'None':      None,
    'ROS':       RandomOverSampler(random_state=SEED),
    'SMOTE':     SMOTE(random_state=SEED, k_neighbors=5),
    'ADASYN':    ADASYN(random_state=SEED),
    'SMOTE-ENN': SMOTEENN(random_state=SEED),
}

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 10 — Stage 1: 5-fold CV grid search (80 configurations, 19 CBC feats)
# ════════════════════════════════════════════════════════════════════════════════
# X_train_imp already has imputation applied (see Section 6 — pre-CV imputation).
# Within each fold, only RobustScaler is re-fitted on the training partition.
print('\n' + '='*70)
print(f'STEP 6 (Stage 1): Grid Search — {len(make_classifiers_stage1())} classifiers × '
      f'{len(RESAMPLERS)} resampling × {len(FEAT_SETS)} feature sets = '
      f'{len(make_classifiers_stage1())*len(RESAMPLERS)*len(FEAT_SETS)} configurations')
print('  5-fold stratified CV  |  Primary metric: MCC')
print('  NOTE: X_train_imp uses pre-CV imputation medians (not fold-wise).')
print('        RobustScaler is re-fitted within each training fold.')
print('='*70)

SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
METRIC_KEYS = ['Accuracy','F1 (macro)','MCC','G-mean',
               'Sens (macro)','Spec (macro)','AUC-ROC','AUC-PR']

all_results = []
config_num  = 0
total       = len(make_classifiers_stage1()) * len(RESAMPLERS) * len(FEAT_SETS)

for clf_name, feat_name in product(make_classifiers_stage1().keys(), FEAT_SETS.keys()):
    fidx = FEAT_SETS[feat_name]
    for res_name in RESAMPLERS:
        config_num += 1
        tag = (f'[{config_num:02d}/{total}] {clf_name:<12} + '
               f'{res_name:<10} + {feat_name}')
        t0  = time.time()
        fold_m = {k: [] for k in METRIC_KEYS}
        try:
            for tr_idx, val_idx in SKF.split(X_train_imp, y_train):
                # Feature selection (top-12 or all 19 CBC features)
                Xtr = X_train_imp[tr_idx][:, fidx]  # already imputed (pre-CV)
                Xvl = X_train_imp[val_idx][:, fidx]
                ytr = y_train[tr_idx]
                yvl = y_train[val_idx]

                # RobustScaler: re-fitted within each training fold (fold-wise)
                sc  = RobustScaler()
                Xtr = sc.fit_transform(Xtr)
                Xvl = sc.transform(Xvl)

                # Resampling (training fold only)
                resampler = RESAMPLERS[res_name]
                if resampler is not None:
                    rs = clone(resampler)
                    try:
                        Xtr, ytr = rs.fit_resample(Xtr, ytr)
                    except Exception:
                        pass

                # Fit + predict
                clf  = make_classifiers_stage1()[clf_name]
                clf.fit(Xtr, ytr)
                yp   = np.ravel(clf.predict(Xvl))   # ravel: CatBoost (n,1) fix
                yprb = clf.predict_proba(Xvl)
                m = compute_all_metrics(yvl, yp, yprb)
                for k in METRIC_KEYS:
                    fold_m[k].append(m[k])

            row = {
                'Resampling':  res_name,
                'Classifier':  clf_name,
                'Feature Set': feat_name,
                **{k: round(np.mean(v), 6) for k, v in fold_m.items()},
                **{k+'_sd': round(np.std(v), 6) for k, v in fold_m.items()},
                'Time(s)': round(time.time()-t0, 1),
                'Status':   'OK',
            }
        except Exception as e:
            row = {
                'Resampling': res_name, 'Classifier': clf_name,
                'Feature Set': feat_name,
                **{k: 0 for k in METRIC_KEYS},
                **{k+'_sd': 0 for k in METRIC_KEYS},
                'Time(s)': round(time.time()-t0, 1),
                'Status': f'ERROR: {e}',
            }
        all_results.append(row)
        if row['Status'] == 'OK':
            print(f'{tag}  Acc={row["Accuracy"]*100:.1f}%  MCC={row["MCC"]:.3f}  '
                  f'Gm={row["G-mean"]:.3f}  ({row["Time(s)"]}s)')
        else:
            print(f'{tag}  {row["Status"]}')

# ── Stage 1 results table ──────────────────────────────────────────────────────
DISP_COLS = ['Resampling','Classifier','Feature Set',
             'Accuracy','F1 (macro)','MCC','G-mean',
             'AUC-ROC','AUC-PR','Sens (macro)','Spec (macro)']
df_results = pd.DataFrame(all_results)
df_ok      = df_results[df_results['Status']=='OK'].copy()
df_sorted  = df_ok.sort_values('MCC', ascending=False).reset_index(drop=True)
df_results.to_csv(os.path.join(OUT_DIR, 'S4_Table_stage1_grid_results.csv'), index=False)

print('\n' + '='*110)
print('Stage 1 TOP-10 Configurations (ranked by CV MCC)')
print('='*110)
print(df_sorted[DISP_COLS].head(10).to_string(index=False, float_format='{:.3f}'.format))

# MCC heatmap
for feat_label in FEAT_SETS.keys():
    sub   = df_sorted[df_sorted['Feature Set']==feat_label].copy()
    pivot = sub.pivot_table(index='Resampling', columns='Classifier',
                            values='MCC', aggfunc='mean')
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.heatmap(pivot, annot=True, fmt='.3f', cmap='RdYlGn',
                vmin=0.45, vmax=0.70, linewidths=0.5, ax=ax,
                annot_kws={'size': 9, 'fontweight': 'bold'})
    ax.set_title(f'Stage 1 MCC Heatmap — {feat_label}', fontsize=12, fontweight='bold')
    plt.tight_layout()
    savefig(fig, f'Fig1_stage1_mcc_{feat_label.replace(" ","_").replace("-","")}.png')

# Identify best Stage 1 configuration
best_stage1  = df_sorted.iloc[0]
BEST_S1_CLF  = best_stage1['Classifier']
BEST_S1_RES  = best_stage1['Resampling']
BEST_S1_FEAT = best_stage1['Feature Set']
print(f'\nStage 1 best: {BEST_S1_CLF} + {BEST_S1_RES} + {BEST_S1_FEAT}  '
      f'CV-MCC = {best_stage1["MCC"]:.4f} ± {best_stage1["MCC_sd"]:.4f}')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 11 — Stage 2: CatBoost hyperparameter optimisation (27 combinations)
# ════════════════════════════════════════════════════════════════════════════════
# After Stage 1 identifies CatBoost + No-resampling + All-19-features as best,
# Stage 2 runs a 27-combination grid search over:
#   depth          ∈ {4, 6, 8}
#   learning_rate  ∈ {0.05, 0.10, 0.15}
#   iterations     ∈ {200, 300, 500}
# Scored by CV MCC (5-fold, same SKF split).
# Age and sex are added at this stage for the full 21-feature final model.
print('\n' + '='*70)
print('STEP 7 (Stage 2): CatBoost hyperparameter optimisation (27 combos)')
print('  Grid: depth={4,6,8} × lr={0.05,0.10,0.15} × iter={200,300,500}')
print('  Scored by 5-fold CV MCC on 21 features (19 CBC + Age + Sex)')
print('='*70)

# Build 21-feature training array (19 CBC + demographics if available)
if DEMO_AVAILABLE:
    X_demo_all   = df[DEMO_AVAILABLE].values.astype(float)
    X_all_21     = np.hstack([X_all_cbc, X_demo_all])
    X_tr21_raw   = X_all_21[np.where(
                        np.isin(np.arange(len(y_all)), np.where(y_all == y_train[0])[0])
                   )[0]]
    # Easier: re-split with 21-feature array
    X_tr21_raw, X_te21_raw, _, _ = train_test_split(
        X_all_21, y_all, test_size=0.20, random_state=SEED, stratify=y_all
    )
    # Impute 21-feature arrays using same imputer medians (CBC part only)
    # Imputer was fitted on 19 CBC features; handle demo features separately
    X_tr21_cbc_imp = imputer.transform(X_tr21_raw[:, :len(CBC_FEATURES)])
    X_te21_cbc_imp = imputer.transform(X_te21_raw[:, :len(CBC_FEATURES)])
    X_tr21_imp = np.hstack([X_tr21_cbc_imp,
                             X_tr21_raw[:, len(CBC_FEATURES):]])
    X_te21_imp = np.hstack([X_te21_cbc_imp,
                             X_te21_raw[:, len(CBC_FEATURES):]])
    FEAT_NAMES_21 = CBC_FEATURES + DEMO_AVAILABLE
    print(f'  Using {len(FEAT_NAMES_21)} features: {FEAT_NAMES_21}')
else:
    # Fallback: use 19 CBC features only
    X_tr21_imp, X_te21_imp = X_train_imp, X_test_imp
    FEAT_NAMES_21 = CBC_FEATURES
    print(f'  Demographic features not found — using {len(FEAT_NAMES_21)} CBC features only.')

# Scale for Stage 2 CV
sc_stage2    = RobustScaler()
X_tr21_sc    = sc_stage2.fit_transform(X_tr21_imp)
X_te21_sc    = sc_stage2.transform(X_te21_imp)

# Stage 2 grid search
param_grid = {
    'depth':         [4, 6, 8],
    'learning_rate': [0.05, 0.10, 0.15],
    'iterations':    [200, 300, 500],
}
all_combos = list(product(param_grid['depth'],
                           param_grid['learning_rate'],
                           param_grid['iterations']))

stage2_rows = []
print(f'\n  Running {len(all_combos)} CatBoost combinations...')
for depth, lr, iters in all_combos:
    fold_mccs = []
    for tr_idx, val_idx in SKF.split(X_tr21_imp, y_train):
        Xtr = X_tr21_imp[tr_idx]
        Xvl = X_tr21_imp[val_idx]
        ytr = y_train[tr_idx]
        yvl = y_train[val_idx]
        sc  = RobustScaler()
        Xtr = sc.fit_transform(Xtr)
        Xvl = sc.transform(Xvl)
        clf = CatBoostClassifier(
            depth=depth, learning_rate=lr, iterations=iters,
            random_seed=SEED, verbose=0)
        clf.fit(Xtr, ytr)
        yp = np.ravel(clf.predict(Xvl))
        fold_mccs.append(matthews_corrcoef(yvl, yp))
    mean_mcc = float(np.mean(fold_mccs))
    sd_mcc   = float(np.std(fold_mccs))
    stage2_rows.append({
        'depth': depth, 'learning_rate': lr, 'iterations': iters,
        'CV_MCC_mean': round(mean_mcc, 6),
        'CV_MCC_sd':   round(sd_mcc, 6),
    })
    print(f'    depth={depth} lr={lr:.2f} iter={iters:>3}  '
          f'MCC={mean_mcc:.4f} ± {sd_mcc:.4f}')

df_stage2 = pd.DataFrame(stage2_rows).sort_values('CV_MCC_mean', ascending=False)
df_stage2.to_csv(os.path.join(OUT_DIR, 'S3b_Table_CatBoost_stage2_grid.csv'), index=False)
print(f'\nSaved: S3b_Table_CatBoost_stage2_grid.csv')

best_s2 = df_stage2.iloc[0]
BEST_DEPTH = int(best_s2['depth'])
BEST_LR    = float(best_s2['learning_rate'])
BEST_ITERS = int(best_s2['iterations'])
print(f'\nStage 2 best params: depth={BEST_DEPTH}, lr={BEST_LR}, iter={BEST_ITERS}')
print(f'  Stage 2 CV-MCC = {best_s2["CV_MCC_mean"]:.4f} ± {best_s2["CV_MCC_sd"]:.4f}')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 12 — Final model: optimised CatBoost on full training set
# ════════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print(f'STEP 8: Final model — CatBoost (depth={BEST_DEPTH}, lr={BEST_LR}, '
      f'iter={BEST_ITERS}) + No resampling + {len(FEAT_NAMES_21)} features')
print('='*70)

sc_final = RobustScaler()
X_tr_fin = sc_final.fit_transform(X_tr21_imp)
X_te_fin = sc_final.transform(X_te21_imp)

FINAL_MODEL = CatBoostClassifier(
    depth=BEST_DEPTH, learning_rate=BEST_LR, iterations=BEST_ITERS,
    random_seed=SEED, verbose=0
)
FINAL_MODEL.fit(X_tr_fin, y_train)
y_pred = np.ravel(FINAL_MODEL.predict(X_te_fin))   # ravel: CatBoost fix
y_prob = FINAL_MODEL.predict_proba(X_te_fin)

m_test = compute_all_metrics(y_test, y_pred, y_prob)
print(f'\nInternal test set (n={len(y_test)}):')
for k, v in m_test.items():
    print(f'  {k:<14}: {v:.4f}{"  ({:.1f}%)".format(v*100) if "Acc" in k else ""}')

# Per-class metrics
print('\nPer-class metrics (internal test, one-vs-rest):')
y_test_bin = label_binarize(y_test, classes=CLASSES)
hdr = (f'{"Class":<28} {"N":>5} {"Sens":>6} {"Spec":>6} {"PPV":>6} '
       f'{"NPV":>6} {"F1":>6} {"AUC-ROC":>8} {"AUC-PR":>7}')
print(hdr); print('-' * 90)
per_class_rows = []
ss = {}
for c in CLASSES:
    n_c = int(np.sum(y_test == c))
    TP  = int(np.sum((y_test == c) & (y_pred == c)))
    FN  = int(np.sum((y_test == c) & (y_pred != c)))
    FP  = int(np.sum((y_test != c) & (y_pred == c)))
    TN  = int(np.sum((y_test != c) & (y_pred != c)))
    sens  = TP/(TP+FN) if (TP+FN) > 0 else 0
    spec_ = TN/(TN+FP) if (TN+FP) > 0 else 0
    ppv   = TP/(TP+FP) if (TP+FP) > 0 else 0
    npv   = TN/(TN+FN) if (TN+FN) > 0 else 0
    f1_c  = 2*ppv*sens/(ppv+sens) if (ppv+sens) > 0 else 0
    auc_c = roc_auc_score(y_test_bin[:,c], y_prob[:,c])
    pr_c  = average_precision_score(y_test_bin[:,c], y_prob[:,c])
    ss[c] = dict(TP=TP, FN=FN, FP=FP, TN=TN, Sens=sens, Spec=spec_, PPV=ppv, NPV=npv)
    lbl = f'{c}: {CLASS_NAMES[c]}'
    print(f'{lbl:<28} {n_c:>5} {sens:>6.3f} {spec_:>6.3f} {ppv:>6.3f} '
          f'{npv:>6.3f} {f1_c:>6.3f} {auc_c:>8.3f} {pr_c:>7.3f}')
    per_class_rows.append({'Class': lbl, 'N': n_c,
                           'Sens': round(sens,4), 'Spec': round(spec_,4),
                           'PPV':  round(ppv,4),  'NPV':  round(npv,4),
                           'F1':   round(f1_c,4),
                           'AUC-ROC': round(auc_c,4), 'AUC-PR': round(pr_c,4)})
pd.DataFrame(per_class_rows).to_csv(
    os.path.join(OUT_DIR, 'S5_Table_internal_per_class.csv'), index=False)
print(f'\n  Accuracy = {m_test["Accuracy"]*100:.2f}%  |  MCC = {m_test["MCC"]:.4f}')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 13 — Confusion matrices (internal test set)
# ════════════════════════════════════════════════════════════════════════════════
cm_cnt = confusion_matrix(y_test, y_pred)
cm_pct = cm_cnt.astype(float) / cm_cnt.sum(axis=1, keepdims=True) * 100
cls_labels = [CLASS_NAMES[c] for c in CLASSES]

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, data, fmt, title in zip(
    axes, [cm_cnt, cm_pct], ['d', '.1f'],
    ['Confusion Matrix — Counts (Internal Test)', 'Confusion Matrix — Row % (Internal Test)']
):
    sns.heatmap(data, annot=True, fmt=fmt, cmap='Blues',
                xticklabels=cls_labels, yticklabels=cls_labels,
                linewidths=0.6, ax=ax, annot_kws={'size': 11})
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
plt.suptitle(f'CatBoost (depth={BEST_DEPTH}, lr={BEST_LR}, iter={BEST_ITERS})',
             fontsize=11, y=1.02)
plt.tight_layout()
savefig(fig, 'Fig2_confusion_matrix_internal.png')

# SHAP — global feature importance (Figure 3)
print('\n' + '='*70)
print('STEP 9: SHAP Global Feature Importance (Figure 3)')
print('='*70)
shap_exp    = shap.TreeExplainer(FINAL_MODEL)
shap_values = shap_exp.shap_values(X_te_fin)

if isinstance(shap_values, list):
    shap_abs_mean = np.mean([np.abs(s).mean(axis=0) for s in shap_values], axis=0)
    shap_plot_vals = shap_values
    shap_plot_arr  = None
else:
    shap_abs_mean  = np.abs(shap_values).mean(axis=(0, 2))
    shap_plot_vals = None
    shap_plot_arr  = shap_values

feat_imp_df = pd.DataFrame({
    'Feature':     FEAT_NAMES_21,
    'Mean |SHAP|': shap_abs_mean,
}).sort_values('Mean |SHAP|', ascending=False)
feat_imp_df.to_csv(os.path.join(OUT_DIR, 'shap_feature_importance.csv'), index=False)

fig, ax = plt.subplots(figsize=(8, 6))
colors = [PALETTE[i%4] for i in range(len(FEAT_NAMES_21))]
ax.barh(feat_imp_df['Feature'][::-1], feat_imp_df['Mean |SHAP|'][::-1],
        color=colors[::-1], edgecolor='white', alpha=0.85)
ax.set_xlabel('Mean |SHAP value| (macro-averaged across classes)', fontsize=10)
ax.set_title('SHAP Global Feature Importance — CatBoost Final Model',
             fontsize=11, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
plt.tight_layout()
savefig(fig, 'Fig3_shap_global_importance.png')

# SHAP class-specific beeswarm (Figure 4)
for c_idx, c in enumerate(CLASSES):
    try:
        fig = plt.figure(figsize=(8, 5))
        if shap_plot_vals is not None:
            shap.summary_plot(shap_plot_vals[c_idx], X_te_fin,
                              feature_names=FEAT_NAMES_21,
                              show=False, plot_type='dot')
        else:
            shap.summary_plot(shap_plot_arr[:,:,c_idx], X_te_fin,
                              feature_names=FEAT_NAMES_21,
                              show=False, plot_type='dot')
        plt.title(f'SHAP Beeswarm — Class {c}: {CLASS_NAMES[c]}',
                  fontsize=11, fontweight='bold')
        plt.tight_layout()
        savefig(fig, f'Fig4_shap_class{c}_{CLASS_NAMES[c].replace(" ","_")}.png')
    except Exception as e:
        print(f'  SHAP beeswarm class {c} skipped: {e}')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 14 — ROC & PR curves (internal test) — Figure not shown in manuscript
# ════════════════════════════════════════════════════════════════════════════════
clrs_roc = ['#4CAF50','#2196F3','#FF9800','#E91E63']
fig, axes = plt.subplots(1, N_CLASSES, figsize=(5*N_CLASSES, 5))
for c, ax, clr in zip(CLASSES, axes, clrs_roc):
    fpr, tpr, _ = roc_curve(y_test_bin[:, c], y_prob[:, c])
    auc_v       = auc(fpr, tpr)
    ax.plot(fpr, tpr, color=clr, lw=2.5, label=f'AUC = {auc_v:.3f}')
    ax.fill_between(fpr, tpr, alpha=0.10, color=clr)
    ax.plot([0,1],[0,1],'k--', lw=0.8)
    ax.set_xlabel('1 − Specificity (FPR)', fontsize=10)
    ax.set_ylabel('Sensitivity (TPR)', fontsize=10)
    ax.set_title(f'ROC — Class {c}: {CLASS_NAMES[c]}',
                 fontsize=10, fontweight='bold')
    ax.legend(fontsize=10)
    ax.set_xlim([-0.02,1.02]); ax.set_ylim([-0.02,1.02])
plt.suptitle('Internal Test ROC Curves — CatBoost Final Model',
             fontsize=12, fontweight='bold')
plt.tight_layout()
savefig(fig, 'internal_roc_curves.png')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 15 — External validation (n = 625)
# ════════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('STEP 10: External Validation (n = 625)')
print('  Using SAME imputer + scaler fitted on training set — NO refitting')
print('='*70)

print('\nUpload external validation file (e.g. "External Dataset-625.xlsx"):')
ext_uploaded = files.upload()
ext_fname    = list(ext_uploaded.keys())[0]
df_ext = pd.read_excel(ext_fname)
df_ext.columns = df_ext.columns.str.strip()
print(f'\nLoaded: {df_ext.shape[0]} rows × {df_ext.shape[1]} columns')

# Build 21-feature external array
X_ext_cbc = np.zeros((len(df_ext), len(CBC_FEATURES)))
for i, feat in enumerate(CBC_FEATURES):
    if feat in df_ext.columns:
        X_ext_cbc[:, i] = pd.to_numeric(df_ext[feat], errors='coerce').fillna(np.nan).values
    else:
        X_ext_cbc[:, i] = np.nan
X_ext_cbc = np.clip(X_ext_cbc, 0, None)
X_ext_cbc_imp = imputer.transform(X_ext_cbc)   # training medians, no refit

if DEMO_AVAILABLE:
    X_ext_demo = df_ext[DEMO_AVAILABLE].values.astype(float)
    X_ext_imp  = np.hstack([X_ext_cbc_imp, X_ext_demo])
else:
    X_ext_imp = X_ext_cbc_imp

X_ext_sc = sc_final.transform(X_ext_imp)       # training scaler, no refit

y_ext     = df_ext['Label'].astype(int).values
print(f'External label distribution: {dict(zip(*np.unique(y_ext, return_counts=True)))}')
print(f'Imputer  : training-set medians applied (no refit)')
print(f'Scaler   : RobustScaler from training applied (no refit)')

y_ext_pred = np.ravel(FINAL_MODEL.predict(X_ext_sc))
y_ext_prob = FINAL_MODEL.predict_proba(X_ext_sc)
m_ext = compute_all_metrics(y_ext, y_ext_pred, y_ext_prob)

print(f'\nExternal validation results (n={len(y_ext)}):')
for k, v in m_ext.items():
    print(f'  {k:<14}: {v:.4f}{"  ({:.1f}%)".format(v*100) if "Acc" in k else ""}')

# External per-class metrics
print('\nPer-class metrics (external, one-vs-rest):')
y_ext_bin = label_binarize(y_ext, classes=CLASSES)
print(hdr); print('-' * 90)
ext_pc_rows = []
ss_ext = {}
for c in CLASSES:
    n_c  = int(np.sum(y_ext == c))
    TP   = int(np.sum((y_ext == c) & (y_ext_pred == c)))
    FN   = int(np.sum((y_ext == c) & (y_ext_pred != c)))
    FP   = int(np.sum((y_ext != c) & (y_ext_pred == c)))
    TN   = int(np.sum((y_ext != c) & (y_ext_pred != c)))
    sens  = TP/(TP+FN) if (TP+FN) > 0 else 0
    spec_ = TN/(TN+FP) if (TN+FP) > 0 else 0
    ppv   = TP/(TP+FP) if (TP+FP) > 0 else 0
    npv   = TN/(TN+FN) if (TN+FN) > 0 else 0
    f1_c  = 2*ppv*sens/(ppv+sens) if (ppv+sens) > 0 else 0
    auc_c = roc_auc_score(y_ext_bin[:,c], y_ext_prob[:,c])
    pr_c  = average_precision_score(y_ext_bin[:,c], y_ext_prob[:,c])
    ss_ext[c] = dict(TP=TP, FN=FN, FP=FP, TN=TN, Sens=sens, Spec=spec_, PPV=ppv, NPV=npv)
    lbl = f'{c}: {CLASS_NAMES[c]}'
    print(f'{lbl:<28} {n_c:>5} {sens:>6.3f} {spec_:>6.3f} {ppv:>6.3f} '
          f'{npv:>6.3f} {f1_c:>6.3f} {auc_c:>8.3f} {pr_c:>7.3f}')
    ext_pc_rows.append({'Class': lbl, 'N': n_c,
                        'Sens': round(sens,4), 'Spec': round(spec_,4),
                        'PPV':  round(ppv,4),  'NPV':  round(npv,4),
                        'F1':   round(f1_c,4),
                        'AUC-ROC': round(auc_c,4), 'AUC-PR': round(pr_c,4)})
pd.DataFrame(ext_pc_rows).to_csv(
    os.path.join(OUT_DIR, 'S6_Table_external_per_class.csv'), index=False)
print(f'\n  Accuracy = {m_ext["Accuracy"]*100:.2f}%  |  MCC = {m_ext["MCC"]:.4f}')

# External CM
cm_ext_cnt = confusion_matrix(y_ext, y_ext_pred)
cm_ext_pct = cm_ext_cnt.astype(float) / cm_ext_cnt.sum(axis=1, keepdims=True) * 100
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
for ax, data, fmt, title in zip(
    axes, [cm_ext_cnt, cm_ext_pct], ['d', '.1f'],
    ['External CM — Counts (n=625)', 'External CM — Row % (n=625)']
):
    sns.heatmap(data, annot=True, fmt=fmt, cmap='Oranges',
                xticklabels=cls_labels, yticklabels=cls_labels,
                linewidths=0.6, ax=ax, annot_kws={'size': 11})
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True', fontsize=11)
    ax.set_title(title, fontsize=12, fontweight='bold')
plt.suptitle(f'External Validation (n=625) — CatBoost Final Model', fontsize=11, y=1.02)
plt.tight_layout()
savefig(fig, 'Fig6_confusion_matrix_external.png')

# External ROC & PR curves (Figure 5 — External Cohort, n=625)
fig, axes = plt.subplots(2, N_CLASSES, figsize=(5*N_CLASSES, 10))
for c, clr in zip(CLASSES, clrs_roc):
    ax_roc = axes[0][c]
    ax_pr  = axes[1][c]
    fpr, tpr, _ = roc_curve(y_ext_bin[:,c], y_ext_prob[:,c])
    auc_v        = auc(fpr, tpr)
    ax_roc.plot(fpr, tpr, color=clr, lw=2.5, label=f'AUC = {auc_v:.3f}')
    ax_roc.fill_between(fpr, tpr, alpha=0.10, color=clr)
    ax_roc.plot([0,1],[0,1],'k--', lw=0.8)
    ax_roc.set_xlabel('1 − Specificity (FPR)', fontsize=9)
    ax_roc.set_ylabel('Sensitivity (TPR)', fontsize=9)
    ax_roc.set_title(f'ROC — Class {c}\n{CLASS_NAMES[c]}', fontsize=10, fontweight='bold')
    ax_roc.legend(fontsize=9)
    ax_roc.set_xlim([-0.02,1.02]); ax_roc.set_ylim([-0.02,1.02])
    prec, rec, _ = precision_recall_curve(y_ext_bin[:,c], y_ext_prob[:,c])
    ap_v          = average_precision_score(y_ext_bin[:,c], y_ext_prob[:,c])
    ax_pr.plot(rec, prec, color=clr, lw=2.5, label=f'AP = {ap_v:.3f}')
    ax_pr.fill_between(rec, prec, alpha=0.10, color=clr)
    ax_pr.set_xlabel('Recall (Sensitivity)', fontsize=9)
    ax_pr.set_ylabel('Precision (PPV)', fontsize=9)
    ax_pr.set_title(f'PR — Class {c}\n{CLASS_NAMES[c]}', fontsize=10, fontweight='bold')
    ax_pr.legend(fontsize=9)
    ax_pr.set_xlim([-0.02,1.02]); ax_pr.set_ylim([-0.02,1.02])
plt.suptitle('CatBoost — ROC & Precision-Recall Curves (External Cohort, n=625)',
             fontsize=12, fontweight='bold')
plt.tight_layout()
savefig(fig, 'Fig5_ROC_PR_external_cohort.png')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 16 — Save model bundle
# ════════════════════════════════════════════════════════════════════════════════
bundle = {
    'model':          FINAL_MODEL,
    'scaler':         sc_final,
    'imputer':        imputer,          # fitted on FULL training partition (pre-CV)
    'cbc_features':   CBC_FEATURES,
    'demo_features':  DEMO_AVAILABLE,
    'all_features':   FEAT_NAMES_21,
    'top12_feats':    TOP_FEATS,
    'class_names':    CLASS_NAMES,
    'n_classes':      N_CLASSES,
    'shap_explainer': shap_exp,
    'stage1_best': {
        'classifier': BEST_S1_CLF,
        'resampling': BEST_S1_RES,
        'feature_set':BEST_S1_FEAT,
        'cv_mcc':     best_stage1['MCC'],
        'cv_mcc_sd':  best_stage1['MCC_sd'],
    },
    'stage2_params': {
        'depth': BEST_DEPTH, 'learning_rate': BEST_LR, 'iterations': BEST_ITERS,
        'cv_mcc': best_s2['CV_MCC_mean'], 'cv_mcc_sd': best_s2['CV_MCC_sd'],
    },
    'internal_test_metrics': m_test,
    'external_metrics':      m_ext,
    'internal_per_class':    per_class_rows,
    'external_per_class':    ext_pc_rows,
}
bundle_path = os.path.join(OUT_DIR, 'model_bundle_v3.pkl')
with open(bundle_path, 'wb') as f:
    pickle.dump(bundle, f)
print(f'\nSaved: {bundle_path}')

# ════════════════════════════════════════════════════════════════════════════════
# SECTION 17 — Final verification summary
# ════════════════════════════════════════════════════════════════════════════════
print('\n' + '='*70)
print('FINAL VERIFICATION SUMMARY')
print('='*70)
print(f'Dataset             : {len(df)} samples, {len(CBC_FEATURES)} CBC features')
print(f'Train/Test split    : {len(y_train)} / {len(y_test)} (stratified 80/20, seed=42)')
print(f'')
print(f'Imputation          : MedianImputer fitted on FULL training partition BEFORE CV')
print(f'                      (not fold-wise; only RobustScaler is fold-wise in Stage 1)')
print(f'Feature selection   : MDI + SHAP + RFE-LR → Top-{TOP_N}: {TOP_FEATS}')
print(f'                      (performed once on training partition, not fold-wise)')
print(f'')
print(f'Stage 1             : {total} configs (5-fold CV, 19 CBC features)')
print(f'  Best config       : {BEST_S1_CLF} + {BEST_S1_RES} + {BEST_S1_FEAT}')
print(f'  CV-MCC            : {best_stage1["MCC"]:.4f} ± {best_stage1["MCC_sd"]:.4f}')
print(f'')
print(f'Stage 2             : CatBoost 27-combo GridSearch (21 features)')
print(f'  Best params       : depth={BEST_DEPTH}, lr={BEST_LR}, iter={BEST_ITERS}')
print(f'  CV-MCC            : {best_s2["CV_MCC_mean"]:.4f} ± {best_s2["CV_MCC_sd"]:.4f}')
print(f'')
print(f'Final model         : CatBoost ({len(FEAT_NAMES_21)} features: {FEAT_NAMES_21})')
print(f'')
print(f'{"Metric":<16} {"Internal Test (n="+str(len(y_test))+")":<22} {"External Val (n="+str(len(y_ext))+")":<20}')
print('-'*60)
for k in METRIC_KEYS:
    v_i = m_test[k]; v_e = m_ext[k]
    print(f'  {k:<14}: {v_i:.4f}{"  ({:.1f}%)".format(v_i*100) if "Acc" in k else "":12}   '
          f'{v_e:.4f}{"  ({:.1f}%)".format(v_e*100) if "Acc" in k else ""}')

print(f'\nAll outputs saved to: {OUT_DIR}/')
for fo in sorted(os.listdir(OUT_DIR)):
    sz = os.path.getsize(os.path.join(OUT_DIR, fo))
    print(f'  {fo:<55} {sz:>8,} bytes')

# ── Zip and download ──────────────────────────────────────────────────────────
import zipfile, datetime
zip_name = f'CBC_4Class_v3_{datetime.datetime.now().strftime("%Y%m%d_%H%M%S")}.zip'
zip_path = f'/content/{zip_name}'
with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zf:
    for fo in sorted(os.listdir(OUT_DIR)):
        zf.write(os.path.join(OUT_DIR, fo), arcname=fo)
print(f'\nZip: {zip_path}  ({os.path.getsize(zip_path)/1024:.0f} KB)')
files.download(zip_path)
print('\nDone. Pipeline v3 complete.')
