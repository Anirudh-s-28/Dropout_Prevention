"""
===========================================================
KDD AUTONOMOUS RETENTION AGENT (ELITE)
End-to-End Temporal Risk, Uplift, and Survival System
===========================================================
Author: Anirudh S
===========================================================
"""

import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"
import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Masking, Dropout
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from xgboost import XGBRegressor, XGBClassifier
from lifelines import CoxTimeVaryingFitter
import joblib
import matplotlib.pyplot as plt
from pathlib import Path
from datetime import datetime

# =========================================================
# CONFIG
# =========================================================

DATA_PATH = Path("datasets/KDD/train/train")
MODEL_PATH = Path("KDD_Agent_Model")
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")
OUTPUT_PATH = MODEL_PATH / f"run_{RUN_ID}"
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)

MAX_LEN = 30
FEATURES = ["access", "discussion", "navigate", "page_close", "problem", "video", "wiki"]


class RetentionAgent:
    def __init__(self):
        self.lstm_model = None
        self.uplift_model = None
        self.survival_model = None
        self.scaler = StandardScaler()
        self.feature_names = FEATURES
        
    def load_data(self):
        print("Loading KDD datasets...")
        self.truth = pd.read_csv(DATA_PATH / "truth_train.csv", header=None, names=["enrollment_id", "dropout"])
        self.logs = pd.read_csv(DATA_PATH / "log_train.csv")
        self.logs["time"] = pd.to_datetime(self.logs["time"])
        self.logs["date"] = self.logs["time"].dt.normalize()
        
        # Calculate relative day
        enrollment_start = self.logs.groupby("enrollment_id")["date"].min().reset_index()
        enrollment_start.rename(columns={"date": "start_date"}, inplace=True)
        self.logs = self.logs.merge(enrollment_start, on="enrollment_id")
        self.logs["day"] = (self.logs["date"] - self.logs["start_date"]).dt.days
        self.logs = self.logs[self.logs["day"] < MAX_LEN]
        
    # 1. SLIDING WINDOW GENERATOR
    def generate_sliding_windows(self):
        print("1. Generating Sliding Windows...")
        # Create daily counts
        daily_activity = self.logs.groupby(["enrollment_id", "day", "event"]).size().unstack(fill_value=0).reset_index()
        for f in self.feature_names:
            if f not in daily_activity.columns:
                daily_activity[f] = 0
        
        # Save Modified Dataset (The result of sliding window / temporal aggregation prep)
        daily_activity.to_csv(OUTPUT_PATH / "modified_final_dataset.csv", index=False)
        print("   Saved modified_final_dataset.csv")
                
        self.enrollment_ids = daily_activity["enrollment_id"].unique()
        id_map = {eid: i for i, eid in enumerate(self.enrollment_ids)}
        
        # 3D Tensor: [Samples, MaxLen, Features]
        X = np.full((len(self.enrollment_ids), MAX_LEN, len(self.feature_names)), 0.0)
        
        grouped = daily_activity.groupby("enrollment_id")
        for eid, group in grouped:
            idx = id_map[eid]
            days = np.clip(group["day"].values, 0, MAX_LEN - 1)
            X[idx, days, :] = group[self.feature_names].values
            
        # Log scaling
        X = np.log1p(X)
        self.X_data = X
        
        # Labels
        labels_map = self.truth.set_index("enrollment_id")["dropout"]
        self.y_data = np.array([labels_map[eid] for eid in self.enrollment_ids])
        
        # Split
        self.X_train, self.X_test, self.y_train, self.y_test, self.ids_train, self.ids_test = train_test_split(
            self.X_data, self.y_data, self.enrollment_ids, test_size=0.2, stratify=self.y_data, random_state=42
        )
        print(f"   Data Shape (Original): {self.X_train.shape}")
        
        # 🟢 DATA AUGMENTATION: Progressive Window Training
        # To prevent "Future Leakage" (where model expects full 30 days and misinterprets partial data as dropout),
        # we strictly train on partial sequences (slices) as well.
        self.X_train_aug, self.y_train_aug = self.augment_with_progressive_windows(self.X_train, self.y_train)
        print(f"   Data Shape (Augmented): {self.X_train_aug.shape}")

    def augment_with_progressive_windows(self, X, y):
        # Generate slices at [10, 20, 30] days
        # This forces the model to learn early-risk signals without relying on "future zeros"
        X_aug = []
        y_aug = []
        
        for t in [10, 20, MAX_LEN]:
            X_slice = X.copy()
            # Mask everything after t
            if t < MAX_LEN:
                X_slice[:, t:, :] = 0.0
            
            X_aug.append(X_slice)
            y_aug.append(y)
            
        return np.vstack(X_aug), np.hstack(y_aug)

    # 2. TEMPORAL LSTM TRAINING
    def train_lstm(self):
        print("2. Training Temporal LSTM...")
        self.lstm_model = Sequential([
            Masking(mask_value=0.0, input_shape=(MAX_LEN, len(self.feature_names))),
            LSTM(64, return_sequences=False, dropout=0.2), # LSTM state at t depends only on 0..t
            Dense(32, activation='relu'),
            Dropout(0.3),
            Dense(1, activation='sigmoid')
        ])
        
        self.lstm_model.compile(optimizer=Adam(0.001), loss='binary_crossentropy', metrics=['AUC'])
        
        # Train on Augmented Data
        self.history = self.lstm_model.fit(
            self.X_train_aug, self.y_train_aug,
            validation_data=(self.X_test, self.y_test), # Validate on full sequences (or could augment test too)
            epochs=1, # Reduced for speed in demo; Increase for Prod
            batch_size=128, # Larger batch for larger data
            verbose=1
        )
        
        # Predictions
        self.test_probs = self.lstm_model.predict(self.X_test).flatten()
        auc = roc_auc_score(self.y_test, self.test_probs)
        print(f"   LSTM ROC-AUC: {auc:.4f}")
        
        # Classification Report (Threshold 0.5)
        preds = (self.test_probs >= 0.5).astype(int)
        print("\n   [Classification Report]")
        print(classification_report(self.y_test, preds))

    # 2.5 FEATURE IMPORTANCE (PERMUTATION)
    def calculate_feature_importance(self):
        print("2.5 Calculating Feature Importance (Permutation)...")
        # Baseline
        base_probs = self.lstm_model.predict(self.X_test, verbose=0).flatten()
        base_auc = roc_auc_score(self.y_test, base_probs)
        print(f"   Baseline AUC: {base_auc:.4f}")
        
        importances = []
        
        for i, feature in enumerate(self.feature_names):
            X_permuted = self.X_test.copy()
            # Shuffle this feature across all samples
            # We shuffle the values of 'feature' across samples
            # (X_test is [Samples, Time, Feats])
            # To do this correctly for 3D, we need to shuffle along axis 0 for index i
            np.random.shuffle(X_permuted[:, :, i]) 
            
            perm_probs = self.lstm_model.predict(X_permuted, verbose=0).flatten()
            perm_auc = roc_auc_score(self.y_test, perm_probs)
            
            # Importance = Drop in AUC
            imp = base_auc - perm_auc
            importances.append(imp)
            print(f"   Feature: {feature}, Drop: {imp:.4f}")
            
        feat_imp_df = pd.DataFrame({
            "feature": self.feature_names,
            "importance": importances
        }).sort_values("importance", ascending=False)
        
        feat_imp_df.to_csv(OUTPUT_PATH / "feature_importance.csv", index=False)
        print("   Saved feature_importance.csv")



    # 3. RISK CURVE GENERATION
    def generate_risk_curves(self):
        print("3. Generating Risk Curves...")
        # Evaluate risk at Day 5, 10, 15, ..., 30 by masking future data
        # Creates a plot of Avg Risk over time for Dropouts vs Non-Dropouts
        
        time_points = [5, 10, 15, 20, 25, 30]
        dropout_risks = []
        nondropout_risks = []
        
        for t in time_points:
            # Create a masked version of Test Data up to day t
            X_masked = self.X_test.copy()
            X_masked[:, t:, :] = 0.0 # Mask future
            
            probs = self.lstm_model.predict(X_masked, verbose=0).flatten()
            
            dropout_risks.append(probs[self.y_test == 1].mean())
            nondropout_risks.append(probs[self.y_test == 0].mean())
            
        plt.figure(figsize=(10, 6))
        plt.plot(time_points, dropout_risks, marker='o', label='Actual Dropouts')
        plt.plot(time_points, nondropout_risks, marker='s', label='Actual Completions')
        plt.xlabel("Days in Course")
        plt.ylabel("Predicted Dropout Probability")
        plt.title("Temporal Risk Trajectory")
        plt.legend()
        plt.grid(True)
        plt.savefig(OUTPUT_PATH / "risk_trajectory.png")
        print("   Saved risk_trajectory.png")

    # 4. PSEUDO-INTERVENTION DATASET BUILDER (COUNTERFACTUAL)
    def build_uplift_dataset(self):
        print("4. Building Pseudo-Intervention Dataset...")
        # Since we don't have real intervention data, we simulate it.
        # Logic: If treated, high risk students reduce risk. Low risk students don't change much.
        
        n_samples = len(self.y_test)
        # 50% Random Treatment Assignment
        treatment = np.random.binomial(1, 0.5, n_samples)
        
        # True pseudo-outcome (not observed directly in reality, but we generate it)
        # Base Probability from LSTM
        base_prob = self.test_probs
        
        # Treatment Effect: Reduces dropout prob by 20% relative (0.8x)
        # But only effective if probability > 0.5 (need to save high risk)
        effect = np.where(base_prob > 0.5, -0.2 * base_prob, 0.0)
        
        # Noise
        noise = np.random.normal(0, 0.05, n_samples)
        
        # Simulated Outcome (Did they dropout?)
        # prob_treated = base_prob + effect (effect is negative)
        post_treatment_prob = np.clip(base_prob + treatment * effect + noise, 0, 1)
        outcome = np.random.binomial(1, post_treatment_prob)
        
        self.uplift_df = pd.DataFrame({
            "enrollment_id": self.ids_test,
            "X_prob": base_prob, # Feature for uplift
            "treatment": treatment,
            "outcome": outcome
        })
        print(f"   Uplift Dataset: {self.uplift_df.shape}")

    # 5. UPLIFT MODEL TRAINING (S-Learner)
    def train_uplift_model(self):
        print("5. Training Uplift Model (S-Learner)...")
        # Train a model on [Features + Treatment] -> Outcome
        # We use the LSTM predicted prob as a strong proxy feature for "student state"
        
        X_uplift = self.uplift_df[["X_prob", "treatment"]]
        y_uplift = self.uplift_df["outcome"]
        
        self.uplift_model = XGBRegressor(n_estimators=100, max_depth=3)
        self.uplift_model.fit(X_uplift, y_uplift)
        
        # Predict Lift: P(Y|T=1) - P(Y|T=0)
        # We create two fictitious datasets
        df_treated = self.uplift_df[["X_prob"]].copy()
        df_treated["treatment"] = 1
        
        df_control = self.uplift_df[["X_prob"]].copy()
        df_control["treatment"] = 0
        
        pred_treated = self.uplift_model.predict(df_treated)
        pred_control = self.uplift_model.predict(df_control)
        
        self.uplift_df["lift"] = pred_treated - pred_control
        # Note: In dropout, "lift" should be negative (reducing dropout). 
        # We usually want "Retention Gain", so let's invert sign:
        self.uplift_df["retention_gain"] = -1 * self.uplift_df["lift"]
        
        print(f"   Avg Retention Gain: {self.uplift_df['retention_gain'].mean():.4f}")

    # 6. POLICY GENERATOR
    def generate_policy(self):
        print("6. Generating Intervention Policy...")
        # Intervention Cost = 0.05 (arbitrary unit). 
        # Intervene if Retention Gain > Cost
        
        COST = 0.01 
        self.uplift_df["recommend_intervention"] = self.uplift_df["retention_gain"] > COST
        
        action_count = self.uplift_df["recommend_intervention"].sum()
        print(f"   Recommended Actions: {action_count} / {len(self.uplift_df)}")
        self.uplift_df.to_csv(OUTPUT_PATH / "uplift_policy.csv", index=False)

    # 7. TIME-VARYING SURVIVAL DATASET
    def build_survival_dataset(self):
        print("7. Building Time-Varying Survival Dataset...")
        # Convert logs to Long Format for CoxTimeVarying
        # Fields: id, start, stop, event_occurred, features...
        
        # For simplicity in this demo, we'll take a subset (first 1000 students) 
        # because CoxTimeVarying is distinctively slow on large data
        subset_ids = self.enrollment_ids[:1000]
        subset_logs = self.logs[self.logs["enrollment_id"].isin(subset_ids)].copy()
        
        # Pivot to get daily features again, but keep day-by-day rows
        daily = subset_logs.groupby(["enrollment_id", "day", "event"]).size().unstack(fill_value=0).reset_index()
        for f in self.feature_names:
            if f not in daily.columns: daily[f] = 0
            
        # Add labels
        daily = daily.merge(self.truth, on="enrollment_id")
        
        # Create start/stop intervals
        daily["start"] = daily["day"]
        daily["stop"] = daily["day"] + 1
        
        # Event is only 1 on the LAST observed day if they dropped out
        last_day = daily.groupby("enrollment_id")["day"].transform("max")
        daily["event"] = ((daily["day"] == last_day) & (daily["dropout"] == 1)).astype(int)
        
        self.tv_data = daily
        print(f"   Survival Rows: {len(self.tv_data)}")

    # 8. COX TIME-VARYING MODEL
    def train_cox_model(self):
        print("8. Training Cox Time-Varying Model...")
        try:
            self.ctv = CoxTimeVaryingFitter(penalizer=0.1)
            # Use subset of cols
            cols = ["enrollment_id", "start", "stop", "event"] + self.feature_names
            self.ctv.fit(self.tv_data[cols], id_col="enrollment_id", event_col="event", start_col="start", stop_col="stop", show_progress=True)
            print("   Cox Model Trained.")
            
            # partial_aic_ is available, concordance_index_ might handle time-varying differently but let's check
            # For time-varying, score() is often used or we check summary
            
            print("   Saving Survival Summary...")
            with open(OUTPUT_PATH / "survival_summary.txt", "w") as f:
                f.write(self.ctv.summary.to_string())
                f.write("\n\n")
                f.write(str(self.ctv.print_summary)) # Capture print output if needed, but summary df is better
                
            print(f"   Survival Log-Likelihood: {self.ctv.log_likelihood_:.2f}") 
        except Exception as e:
            print(f"   Cox Model Failed: {e}")

    # 9. FINAL DECISION API
    def deciding_engine(self):
        print("9. Running Decision Engine for Test Students...")
        # Create a summary dataframe for the test set
        decisions = pd.DataFrame({
            "enrollment_id": self.ids_test,
            "dropout_risk": self.test_probs,
            "true_outcome": self.y_test
        })
        
        # Add UpLift Recommendation
        # We need to map back from the uplift_df (which was built from test set)
        # Assuming ids are aligned (train_test_split is deterministic with state 42)
        decisions["uplift_score"] = self.uplift_df["retention_gain"].values
        decisions["recommended_action"] = np.where(decisions["uplift_score"] > 0.01, "INTERVENE", "PASS")
        
        # Add Survival Hazard (Proxy)
        # We can predict partial hazard for the *current* state 
        # But CoxTimeVarying needs Long format. 
        # For efficiency, we'll just bin the risk into "Hazard Levels"
        decisions["hazard_level"] = pd.qcut(decisions["dropout_risk"], 4, labels=["Low", "Medium", "High", "Critical"])
        
        # Save
        decisions.to_csv(OUTPUT_PATH / "final_decisions.csv", index=False)
        print("   Saved final_decisions.csv")
        print(decisions.head())

    def run(self):
        self.load_data()
        self.generate_sliding_windows()
        self.train_lstm()
        self.calculate_feature_importance()
        self.generate_risk_curves()
        self.build_uplift_dataset()
        self.train_uplift_model()
        self.generate_policy()
        self.build_survival_dataset()
        self.train_cox_model()
        self.deciding_engine()
        
        # Save Agent
        joblib.dump(self.uplift_model, OUTPUT_PATH / "uplift_model.joblib")
        # Keras model
        self.lstm_model.save(OUTPUT_PATH / "lstm_model.keras")
        print(f"\nAUTONOMOUS AGENT DEPLOYED TO {OUTPUT_PATH}")

if __name__ == "__main__":
    agent = RetentionAgent()
    agent.run()
