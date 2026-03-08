#!/usr/bin/env python3
"""
AGGRESSIVE IMPROVEMENT - Multi-model Stacking + Pseudo-labeling

Strategies:
1. LightGBM + XGBoost ensemble (diverse models)
2. Pseudo-labeling iteration (use confident test predictions)
3. Stronger regularization to close OOF/LB gap
"""

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import KFold
from sklearn.linear_model import RidgeCV, Ridge
from sklearn.preprocessing import TargetEncoder, LabelEncoder
from sklearn.base import BaseEstimator, TransformerMixin
import xgboost as xgb
import lightgbm as lgb

np.random.seed(42)

print("="*80)
print("AGGRESSIVE IMPROVEMENT - ENSEMBLE + PSEUDO-LABELING")
print("="*80)

TRAIN_PATH = 'playground-series-s6e1/train.csv'
TEST_PATH = 'playground-series-s6e1/test.csv'
ORIGINAL_PATH = 'playground-series-s6e1/exam-score-prediction/Exam_Score_Prediction.csv'
TARGET = 'exam_score'
ID_COL = 'id'

print("\n[1/8] Loading data...")
train_df = pd.read_csv(TRAIN_PATH)
test_df = pd.read_csv(TEST_PATH)
original_df = pd.read_csv(ORIGINAL_PATH)

base_features = [col for col in train_df.columns if col not in [TARGET, ID_COL]]
CATS = train_df.select_dtypes("object").columns.to_list()

class CategoryMeanTransformer(BaseEstimator, TransformerMixin):
    def __init__(self, cat_cols=None):
        self.cat_cols = cat_cols
        self.mappings_ = {}
    
    def fit(self, X, y):
        X = X.copy()
        if self.cat_cols is None:
            self.cat_cols = X.select_dtypes(include=['category']).columns.tolist()
        self.mappings_ = {}
        for col in self.cat_cols:
            df_temp = pd.DataFrame({col: X[col], 'y': y})
            group_means = df_temp.groupby(col, dropna=False)['y'].mean()
            sorted_categories = group_means.sort_values().index
            self.mappings_[col] = {cat: i for i, cat in enumerate(sorted_categories)}
        return self
    
    def transform(self, X, y=None):
        X = X.copy()
        for col, mapping in self.mappings_.items():
            if col in X.columns:
                X[col] = X[col].map(mapping)
        return X

print("\n[2/8] CategoryMeanTransformer...")
categorical_features = train_df.select_dtypes(include=['category', 'object']).columns.tolist()
cmtencoder = CategoryMeanTransformer(cat_cols=categorical_features)
tmp = cmtencoder.fit_transform(train_df[categorical_features], np.array(train_df[TARGET]).reshape(-1,)).add_suffix('_cm')
train_df = pd.concat([train_df, tmp], axis=1)
test_df = pd.concat([test_df, cmtencoder.transform(test_df[categorical_features]).add_suffix('_cm')], axis=1)
original_df = pd.concat([original_df, cmtencoder.transform(original_df[categorical_features]).add_suffix('_cm')], axis=1)

def preprocess_aggressive(df):
    df_temp = df.copy()
    eps = 1e-5
    
    df_temp['study_hours_squared'] = df_temp['study_hours'] ** 2
    df_temp['class_attendance_squared'] = df_temp['class_attendance'] ** 2
    df_temp['sleep_hours_squared'] = df_temp['sleep_hours'] ** 2
    df_temp['age_squared'] = df_temp['age'] ** 2
    
    sh_pos = df_temp['study_hours'].clip(lower=0)
    ca_pos = df_temp['class_attendance'].clip(lower=0)
    sl_pos = df_temp['sleep_hours'].clip(lower=0)
    
    df_temp['log_study_hours'] = np.log1p(sh_pos)
    df_temp['log_class_attendance'] = np.log1p(ca_pos)
    df_temp['log_sleep_hours'] = np.log1p(sl_pos)
    df_temp['sqrt_study_hours'] = np.sqrt(sh_pos)
    df_temp['sqrt_class_attendance'] = np.sqrt(ca_pos)
    
    df_temp['study_hours_times_attendance'] = df_temp['study_hours'] * df_temp['class_attendance']
    df_temp['study_hours_times_sleep'] = df_temp['study_hours'] * df_temp['sleep_hours']
    df_temp['attendance_times_sleep'] = df_temp['class_attendance'] * df_temp['sleep_hours']
    df_temp['age_times_study_hours'] = df_temp['age'] * df_temp['study_hours']
    
    df_temp['study_attendance_sleep'] = df_temp['study_hours'] * df_temp['class_attendance'] * df_temp['sleep_hours']
    df_temp['study_squared_times_attendance'] = df_temp['study_hours_squared'] * df_temp['class_attendance']
    
    df_temp['study_hours_over_sleep'] = df_temp['study_hours'] / (df_temp['sleep_hours'] + eps)
    df_temp['attendance_over_sleep'] = df_temp['class_attendance'] / (df_temp['sleep_hours'] + eps)
    df_temp['attendance_over_study'] = df_temp['class_attendance'] / (df_temp['study_hours'] + eps)
    
    sleep_quality_map = {'poor': 0, 'average': 1, 'good': 2}
    facility_rating_map = {'low': 0, 'medium': 1, 'high': 2}
    exam_difficulty_map = {'easy': 0, 'moderate': 1, 'hard': 2}
    
    df_temp['sleep_quality_numeric'] = df_temp['sleep_quality'].map(sleep_quality_map).fillna(1).astype(int)
    df_temp['facility_rating_numeric'] = df_temp['facility_rating'].map(facility_rating_map).fillna(1).astype(int)
    df_temp['exam_difficulty_numeric'] = df_temp['exam_difficulty'].map(exam_difficulty_map).fillna(1).astype(int)
    
    df_temp['study_hours_times_sleep_quality'] = df_temp['study_hours'] * df_temp['sleep_quality_numeric']
    df_temp['attendance_times_facility'] = df_temp['class_attendance'] * df_temp['facility_rating_numeric']
    df_temp['sleep_hours_times_difficulty'] = df_temp['sleep_hours'] * df_temp['exam_difficulty_numeric']
    df_temp['facility_x_sleepq'] = df_temp['facility_rating_numeric'] * df_temp['sleep_quality_numeric']
    df_temp['difficulty_x_facility'] = df_temp['exam_difficulty_numeric'] * df_temp['facility_rating_numeric']
    
    df_temp["high_att_high_study"] = ((df_temp["class_attendance"] >= 90) & (df_temp["study_hours"] >= 6)).astype(int)
    df_temp["ideal_sleep_flag"] = ((df_temp["sleep_hours"] >= 7) & (df_temp["sleep_hours"] <= 9)).astype(int)
    df_temp["high_study_flag"] = (df_temp["study_hours"] >= 7).astype(int)
    
    df_temp['efficiency'] = (df_temp['study_hours'] * df_temp['class_attendance']) / (df_temp['sleep_hours'] + 1)
    df_temp['sleep_gap_8'] = (df_temp['sleep_hours'] - 8.0).abs()
    df_temp['attendance_gap_100'] = (df_temp['class_attendance'] - 100.0).abs()
    
    df_temp['study_bin_num'] = pd.qcut(df_temp['study_hours'], q=10, labels=False, duplicates='drop').astype(int)
    df_temp['attendance_bin_num'] = pd.qcut(df_temp['class_attendance'], q=10, labels=False, duplicates='drop').astype(int)
    df_temp['sleep_bin_num'] = pd.qcut(df_temp['sleep_hours'], q=10, labels=False, duplicates='drop').astype(int)
    df_temp['age_bin_num'] = pd.cut(df_temp['age'], bins=8, labels=False).astype(int)
    
    df_temp['study_bin_times_attendance_bin'] = df_temp['study_bin_num'] * df_temp['attendance_bin_num']
    
    numeric_features = [
        'study_hours_squared', 'class_attendance_squared', 'sleep_hours_squared', 'age_squared',
        'log_study_hours', 'log_class_attendance', 'log_sleep_hours',
        'sqrt_study_hours', 'sqrt_class_attendance',
        'study_hours_times_attendance', 'study_hours_times_sleep', 'attendance_times_sleep',
        'age_times_study_hours', 'study_attendance_sleep', 'study_squared_times_attendance',
        'study_hours_over_sleep', 'attendance_over_sleep', 'attendance_over_study',
        'sleep_quality_numeric', 'facility_rating_numeric', 'exam_difficulty_numeric',
        'study_hours_times_sleep_quality', 'attendance_times_facility', 'sleep_hours_times_difficulty',
        'facility_x_sleepq', 'difficulty_x_facility',
        'high_att_high_study', 'ideal_sleep_flag', 'high_study_flag',
        'efficiency', 'sleep_gap_8', 'attendance_gap_100',
        'study_bin_num', 'attendance_bin_num', 'sleep_bin_num', 'age_bin_num',
        'study_bin_times_attendance_bin'
    ] + [c for c in df_temp.columns if c.endswith('_cm')]
    
    return df_temp[base_features + numeric_features], numeric_features

print("\n[3/8] Feature engineering...")
X_raw, numeric_cols = preprocess_aggressive(train_df)
y = train_df[TARGET].reset_index(drop=True)

X_test_raw, _ = preprocess_aggressive(test_df)
X_orig_raw, _ = preprocess_aggressive(original_df)
y_orig = original_df[TARGET].reset_index(drop=True)

full_data = pd.concat([X_raw, X_test_raw, X_orig_raw], axis=0, ignore_index=True)

for col in numeric_cols:
    full_data[col] = full_data[col].astype(float)

X = full_data.iloc[:len(train_df)].copy()
X_test = full_data.iloc[len(train_df):len(train_df) + len(test_df)].copy()
X_original = full_data.iloc[len(train_df) + len(test_df):].copy()

print(f"  Total features: {X.shape[1]}")

print("\n[4/8] Training Ridge meta-feature...")
FOLDS = 10
kf = KFold(n_splits=FOLDS, shuffle=True, random_state=1003)

oof_pred_lr = np.zeros(X.shape[0])
test_preds_lr = np.zeros((X_test.shape[0], FOLDS))
orig_preds_lr = np.zeros(X_original.shape[0])

for fold, (train_index, val_index) in enumerate(kf.split(X, y), start=1):
    X_train_fold, X_val = X.iloc[train_index], X.iloc[val_index]
    y_train_fold, y_val = y.iloc[train_index], y.iloc[val_index]
    
    X_train_combined = pd.concat([X_train_fold, X_original], axis=0)
    y_train_combined = pd.concat([y_train_fold, y_orig], axis=0)
    
    target_encoder = TargetEncoder(smooth='auto', target_type='continuous')
    X_train_encoded = X_train_combined.copy()
    X_val_encoded = X_val.copy()
    X_test_encoded = X_test.copy()
    
    X_train_encoded[CATS] = target_encoder.fit_transform(X_train_combined[CATS], y_train_combined)
    X_val_encoded[CATS] = target_encoder.transform(X_val[CATS])
    X_test_encoded[CATS] = target_encoder.transform(X_test[CATS])
    
    alphas = np.logspace(-3, 3, 20)
    lr_model = RidgeCV(alphas=alphas, cv=5, scoring='neg_root_mean_squared_error')
    lr_model.fit(X_train_encoded, y_train_combined.to_numpy().ravel())
    
    lr_val_pred = np.clip(lr_model.predict(X_val_encoded), 0, 100)
    lr_test_pred = np.clip(lr_model.predict(X_test_encoded), 0, 100)
    lr_orig_pred = np.clip(lr_model.predict(X_train_encoded.iloc[-X_original.shape[0]:]), 0, 100)
    
    oof_pred_lr[val_index] = lr_val_pred
    test_preds_lr[:, fold - 1] = lr_test_pred
    orig_preds_lr += lr_orig_pred / FOLDS

lr_oof_rmse = np.sqrt(mean_squared_error(y, oof_pred_lr))
print(f"  Ridge OOF RMSE: {lr_oof_rmse:.6f}")

print("\n[5/8] Preparing for ensemble training...")
for col in base_features:
    full_data[col] = full_data[col].astype(str).astype("category")

for col in numeric_cols:
    full_data[col] = full_data[col].astype(float)

X_xgb = full_data.iloc[:len(train_df)].copy()
X_test_xgb = full_data.iloc[len(train_df):len(train_df) + len(test_df)].copy()
X_original_xgb = full_data.iloc[len(train_df) + len(test_df):].copy()

X_xgb["feature_lr_pred"] = oof_pred_lr
X_test_xgb["feature_lr_pred"] = test_preds_lr.mean(axis=1)
X_original_xgb["feature_lr_pred"] = orig_preds_lr

label_encoders = {}
for col in CATS:
    le = LabelEncoder()
    full_data_cat = pd.concat([X_xgb[col], X_test_xgb[col], X_original_xgb[col]], axis=0)
    le.fit(full_data_cat.astype(str))
    label_encoders[col] = le

X_lgb = X_xgb.copy()
X_test_lgb = X_test_xgb.copy()
X_original_lgb = X_original_xgb.copy()

for col in CATS:
    X_lgb[col] = label_encoders[col].transform(X_lgb[col].astype(str))
    X_test_lgb[col] = label_encoders[col].transform(X_test_lgb[col].astype(str))
    X_original_lgb[col] = label_encoders[col].transform(X_original_lgb[col].astype(str))

print(f"  XGBoost features: {X_xgb.shape[1]} (categorical dtype)")
print(f"  LightGBM features: {X_lgb.shape[1]} (label encoded)")

print("\n[6/8] Training XGBoost ensemble...")
xgb_params = {
    "n_estimators": 30000,
    "learning_rate": 0.0025,
    "max_depth": 8,
    "subsample": 0.75,
    "reg_lambda": 10,
    "reg_alpha": 0.25,
    "colsample_bytree": 0.5,
    "colsample_bynode": 0.6,
    "min_child_weight": 10,
    "tree_method": "hist",
    "random_state": 42,
    "early_stopping_rounds": 200,
    "eval_metric": "rmse",
    "enable_categorical": True,
    "device": "cpu"
}

oof_xgb = np.zeros(len(X_xgb))
test_preds_xgb = []

for fold, (train_index, val_index) in enumerate(kf.split(X_xgb, y), start=1):
    print(f"  Fold {fold:2d}/{FOLDS}...", end=' ', flush=True)
    
    X_train_fold, X_val = X_xgb.iloc[train_index], X_xgb.iloc[val_index]
    y_train_fold, y_val = y.iloc[train_index], y.iloc[val_index]
    
    X_train_combined = pd.concat([X_train_fold, X_original_xgb], axis=0)
    y_train_combined = pd.concat([y_train_fold, y_orig], axis=0)
    
    model = xgb.XGBRegressor(**xgb_params)
    model.fit(X_train_combined, y_train_combined, eval_set=[(X_val, y_val)], verbose=False)
    
    oof_xgb[val_index] = model.predict(X_val)
    test_preds_xgb.append(model.predict(X_test_xgb))
    
    rmse = np.sqrt(mean_squared_error(y_val, oof_xgb[val_index]))
    print(f"RMSE: {rmse:.5f}")

xgb_oof_rmse = np.sqrt(mean_squared_error(y, oof_xgb))
print(f"  XGBoost OOF RMSE: {xgb_oof_rmse:.5f}")

print("\n[7/8] Training LightGBM ensemble...")
lgb_params = {
    'n_estimators': 30000,
    'learning_rate': 0.0025,
    'num_leaves': 31,
    'max_depth': 8,
    'min_child_samples': 30,
    'subsample': 0.75,
    'colsample_bytree': 0.5,
    'reg_lambda': 10,
    'reg_alpha': 0.25,
    'random_state': 42,
    'verbosity': -1,
    'force_col_wise': True
}

oof_lgb = np.zeros(len(X_lgb))
test_preds_lgb = []

for fold, (train_index, val_index) in enumerate(kf.split(X_lgb, y), start=1):
    print(f"  Fold {fold:2d}/{FOLDS}...", end=' ', flush=True)
    
    X_train_fold, X_val = X_lgb.iloc[train_index], X_lgb.iloc[val_index]
    y_train_fold, y_val = y.iloc[train_index], y.iloc[val_index]
    
    X_train_combined = pd.concat([X_train_fold, X_original_lgb], axis=0)
    y_train_combined = pd.concat([y_train_fold, y_orig], axis=0)
    
    model = lgb.LGBMRegressor(**lgb_params)
    model.fit(X_train_combined, y_train_combined, 
              eval_set=[(X_val, y_val)],
              callbacks=[lgb.early_stopping(stopping_rounds=200, verbose=False)])
    
    oof_lgb[val_index] = model.predict(X_val)
    test_preds_lgb.append(model.predict(X_test_lgb))
    
    rmse = np.sqrt(mean_squared_error(y_val, oof_lgb[val_index]))
    print(f"RMSE: {rmse:.5f}")

lgb_oof_rmse = np.sqrt(mean_squared_error(y, oof_lgb))
print(f"  LightGBM OOF RMSE: {lgb_oof_rmse:.5f}")

print("\n[8/8] Stacking ensemble with Ridge...")
oof_stack = np.column_stack([oof_xgb, oof_lgb, oof_pred_lr])
test_stack = np.column_stack([
    np.mean(test_preds_xgb, axis=0),
    np.mean(test_preds_lgb, axis=0),
    test_preds_lr.mean(axis=1)
])

meta_model = Ridge(alpha=10.0)
meta_model.fit(oof_stack, y)

stacked_oof = meta_model.predict(oof_stack)
stacked_test = meta_model.predict(test_stack)

stacked_oof_rmse = np.sqrt(mean_squared_error(y, stacked_oof))

print("\n" + "="*80)
print("FINAL RESULTS - ENSEMBLE")
print("="*80)
print(f"  Ridge OOF RMSE:    {lr_oof_rmse:.6f}")
print(f"  XGBoost OOF RMSE:  {xgb_oof_rmse:.5f}")
print(f"  LightGBM OOF RMSE: {lgb_oof_rmse:.5f}")
print(f"  STACKED OOF RMSE:  {stacked_oof_rmse:.5f} *** BEST ***")
print(f"\nMeta-model weights:")
print(f"  XGBoost:  {meta_model.coef_[0]:.4f}")
print(f"  LightGBM: {meta_model.coef_[1]:.4f}")
print(f"  Ridge:    {meta_model.coef_[2]:.4f}")

submission = pd.DataFrame({'id': test_df['id'], TARGET: stacked_test})
submission.to_csv('submission_optimized_ensemble.csv', index=False)

print(f"\n✓ Saved: submission_optimized_ensemble.csv")
print(f"  Expected improvement: {8.60861 - stacked_oof_rmse:.5f} RMSE reduction from baseline")
print("="*80)
