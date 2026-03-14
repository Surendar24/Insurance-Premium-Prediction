import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.naive_bayes import GaussianNB
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score
import optuna
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class InsuranceModelTrainer:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.best_score = 0
        self.best_params = {}  # Initialize best_params
        self.test_accuracy = 0  # Initialize test_accuracy
        self.feature_importance = None  # Initialize feature_importance
        self.training_history = {}
        self.RANDOM_STATE = 42  # Consistent random state
        
    def load_data(self, data_dir=None):
        """Load processed training data"""
        if data_dir is None:
            # Use absolute path to load from correct location
            current_dir = os.path.dirname(os.path.abspath(__file__))
            data_dir = os.path.join(current_dir, '..', 'data', 'processed')
        
        # Ensure data_dir is a string
        data_dir = str(data_dir)
        
        self.X_train = pd.read_csv(os.path.join(data_dir, 'train_data.csv'))
        self.X_val = pd.read_csv(os.path.join(data_dir, 'val_data.csv'))
        self.X_test = pd.read_csv(os.path.join(data_dir, 'test_data.csv'))
        
        # Separate features and targets
        self.y_train = self.X_train.pop('target')
        self.y_val = self.X_val.pop('target')
        self.y_test = self.X_test.pop('target')
        
        # Load label encoder
        label_encoder_path = os.path.join(current_dir, '..', 'models', 'label_encoder.joblib')
        self.label_encoder = joblib.load(label_encoder_path)
        
        print(f"Data loaded successfully:")
        print(f"Training set: {self.X_train.shape}")
        print(f"Validation set: {self.X_val.shape}")
        print(f"Test set: {self.X_test.shape}")
        
        return True, self.X_train, self.X_val, self.X_test, self.y_train, self.y_val, self.y_test
    
    def define_models(self):
        """Define baseline models to compare"""
        self.models = {
            'Logistic Regression': LogisticRegression(random_state=self.RANDOM_STATE, max_iter=1000),
            'Random Forest': RandomForestClassifier(random_state=self.RANDOM_STATE, n_estimators=100),
            'Gradient Boosting': GradientBoostingClassifier(random_state=self.RANDOM_STATE),
            'XGBoost': XGBClassifier(random_state=self.RANDOM_STATE, eval_metric='mlogloss'),
            'LightGBM': LGBMClassifier(random_state=self.RANDOM_STATE, verbose=-1),
            'SVM': SVC(random_state=self.RANDOM_STATE),
            'KNN': KNeighborsClassifier(),
            'Decision Tree': DecisionTreeClassifier(random_state=self.RANDOM_STATE),
            'Naive Bayes': GaussianNB()
        }
        
        print(f"Defined {len(self.models)} baseline models")
        return self.models
    
    def train_baseline_models(self):
        """Train all baseline models and compare performance"""
        print("\nTraining baseline models...")
        
        results = {}
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            try:
                # Train model
                model.fit(self.X_train, self.y_train)
                
                # Predictions
                y_train_pred = model.predict(self.X_train)
                y_val_pred = model.predict(self.X_val)
                
                # Calculate scores
                train_acc = accuracy_score(self.y_train, y_train_pred)
                val_acc = accuracy_score(self.y_val, y_val_pred)
                
                # Cross-validation
                cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=5, scoring='accuracy')
                cv_mean = cv_scores.mean()
                cv_std = cv_scores.std()
                
                results[name] = {
                    'model': model,
                    'train_accuracy': train_acc,
                    'val_accuracy': val_acc,
                    'cv_mean': cv_mean,
                    'cv_std': cv_std,
                    'overfitting': train_acc - val_acc
                }
                
                print(f"  Train Acc: {train_acc:.4f}")
                print(f"  Val Acc: {val_acc:.4f}")
                print(f"  CV Mean: {cv_mean:.4f} (+/- {cv_std*2:.4f})")
                
            except Exception as e:
                print(f"  Error training {name}: {str(e)}")
                continue
        
        # Display results summary
        self.display_baseline_results(results)
        
        # Store results
        self.training_history['baseline'] = results
        
        return results
    
    def display_baseline_results(self, results):
        """Display baseline model results"""
        print("\n" + "="*80)
        print("BASELINE MODEL RESULTS")
        print("="*80)
        
        # Sort by validation accuracy
        sorted_results = sorted(results.items(), key=lambda x: x[1]['val_accuracy'], reverse=True)
        
        print(f"{'Model':<20} {'Train Acc':<12} {'Val Acc':<12} {'CV Mean':<12} {'Overfitting':<12}")
        print("-" * 80)
        
        for name, result in sorted_results:
            print(f"{name:<20} {result['train_accuracy']:<12.4f} {result['val_accuracy']:<12.4f} "
                  f"{result['cv_mean']:<12.4f} {result['overfitting']:<12.4f}")
        
        # Update best model
        best_name, best_result = sorted_results[0]
        if best_result['val_accuracy'] > self.best_score:
            self.best_score = best_result['val_accuracy']
            self.best_model = best_result['model']
            self.best_model_name = best_name
            
        print(f"\nBest baseline model: {self.best_model_name} (Val Acc: {self.best_score:.4f})")
    
    def hyperparameter_tuning(self, model_name, n_trials=50):
        """Perform hyperparameter tuning for a specific model"""
        print(f"\nStarting hyperparameter tuning for {model_name}...")
        
        # Define objective function based on model type
        if model_name == 'XGBoost':
            def objective(trial):
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'random_state': self.RANDOM_STATE,
                    'eval_metric': 'mlogloss'
                }
                
                model = XGBClassifier(**params)
                cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=3, scoring='accuracy')
                return cv_scores.mean()
        
        elif model_name == 'LightGBM':
            def objective(trial):
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                    'max_depth': trial.suggest_int('max_depth', 3, 10),
                    'learning_rate': trial.suggest_float('learning_rate', 0.01, 0.3),
                    'subsample': trial.suggest_float('subsample', 0.6, 1.0),
                    'colsample_bytree': trial.suggest_float('colsample_bytree', 0.6, 1.0),
                    'random_state': self.RANDOM_STATE,
                    'verbose': -1
                }
                
                model = LGBMClassifier(**params)
                cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=3, scoring='accuracy')
                return cv_scores.mean()
        
        elif model_name == 'Random Forest':
            def objective(trial):
                params = {
                    'n_estimators': trial.suggest_int('n_estimators', 50, 300),
                    'max_depth': trial.suggest_int('max_depth', 3, 20),
                    'min_samples_split': trial.suggest_int('min_samples_split', 2, 20),
                    'min_samples_leaf': trial.suggest_int('min_samples_leaf', 1, 10),
                    'random_state': self.RANDOM_STATE
                }
                
                model = RandomForestClassifier(**params)
                cv_scores = cross_val_score(model, self.X_train, self.y_train, cv=3, scoring='accuracy')
                return cv_scores.mean()
        
        else:
            print(f"Hyperparameter tuning not implemented for {model_name}")
            return None
        
        # Create study and optimize
        study = optuna.create_study(direction='maximize')
        study.optimize(objective, n_trials=n_trials)
        
        # Get best parameters
        best_params = study.best_params
        best_score = study.best_value
        
        print(f"Best parameters: {best_params}")
        print(f"Best CV score: {best_score:.4f}")
        
        # Train model with best parameters
        if model_name == 'XGBoost':
            best_params['eval_metric'] = 'mlogloss'
            best_params['random_state'] = self.RANDOM_STATE
            tuned_model = XGBClassifier(**best_params)
        elif model_name == 'LightGBM':
            best_params['random_state'] = self.RANDOM_STATE
            best_params['verbose'] = -1
            tuned_model = LGBMClassifier(**best_params)
        elif model_name == 'Random Forest':
            best_params['random_state'] = self.RANDOM_STATE
            tuned_model = RandomForestClassifier(**best_params)
        
        # Train on full training data
        tuned_model.fit(self.X_train, self.y_train)
        
        # Evaluate
        y_val_pred = tuned_model.predict(self.X_val)
        val_acc = accuracy_score(self.y_val, y_val_pred)
        
        print(f"Tuned model validation accuracy: {val_acc:.4f}")
        
        # Update best model if better
        if val_acc > self.best_score:
            self.best_score = val_acc
            self.best_model = tuned_model
            self.best_model_name = f"{model_name} (Tuned)"
            self.best_params = best_params  # Store best parameters
            print(f"New best model: {self.best_model_name}")
        
        return tuned_model, best_params, best_score
    
    def evaluate_best_model(self):
        """Evaluate the best model on test set"""
        if self.best_model is None:
            print("No model trained yet!")
            return None
        
        print(f"\nEvaluating best model: {self.best_model_name}")
        
        # Predictions on all sets
        y_train_pred = self.best_model.predict(self.X_train)
        y_val_pred = self.best_model.predict(self.X_val)
        y_test_pred = self.best_model.predict(self.X_test)
        
        # Calculate accuracies
        train_acc = accuracy_score(self.y_train, y_train_pred)
        val_acc = accuracy_score(self.y_val, y_val_pred)
        test_acc = accuracy_score(self.y_test, y_test_pred)
        
        print(f"Train Accuracy: {train_acc:.4f}")
        print(f"Validation Accuracy: {val_acc:.4f}")
        print(f"Test Accuracy: {test_acc:.4f}")
        
        # Detailed classification report
        class_names = self.label_encoder.classes_
        
        print(f"\nTest Set Classification Report:")
        print(classification_report(self.y_test, y_test_pred, target_names=class_names))
        
        # Confusion matrix
        cm = confusion_matrix(self.y_test, y_test_pred)
        print(f"\nConfusion Matrix:")
        print(cm)
        
        # Store results
        self.training_history['best_model'] = {
            'model_name': self.best_model_name,
            'train_accuracy': train_acc,
            'val_accuracy': val_acc,
            'test_accuracy': test_acc,
            'classification_report': classification_report(self.y_test, y_test_pred, target_names=class_names),
            'confusion_matrix': cm
        }
        
        # Store test accuracy and feature importance for saving
        self.test_accuracy = test_acc
        self.feature_importance = self.get_feature_importance()
        
        return test_acc
    
    def save_best_model(self, save_path=None):
        """Save the best model"""
        if self.best_model is None:
            print("No model to save!")
            return False
        
        if save_path is None:
            # Use absolute path to save in correct location
            current_dir = os.path.dirname(os.path.abspath(__file__))
            save_path = os.path.join(current_dir, '..', 'models', 'best_model.joblib')
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(self.best_model, save_path)
        print(f"Best model saved to {save_path}")
        
        # Save model info
        model_info = {
            'best_model_name': self.best_model_name,
            'best_params': self.best_params,
            'test_accuracy': self.test_accuracy,
            'feature_importance': self.feature_importance
        }
        
        info_path = save_path.replace('.joblib', '_info.joblib')
        joblib.dump(model_info, info_path)
        print(f"Model info saved to {info_path}")
        
        return True
    
    def get_feature_importance(self):
        """Get feature importance from best model (if available)"""
        if self.best_model is None:
            print("No model trained yet!")
            return None
        
        if not hasattr(self.best_model, 'feature_importances_'):
            print("Model does not have feature importance!")
            return None
        
        # Use absolute path to load feature names
        current_dir = os.path.dirname(os.path.abspath(__file__))
        feature_names_path = os.path.join(current_dir, '..', 'models', 'feature_names.joblib')
        feature_names = joblib.load(feature_names_path)
        importances = self.best_model.feature_importances_
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        print("\nTop 10 Most Important Features:")
        print(importance_df.head(10))
        
        return importance_df
    
    def run_full_training_pipeline(self, tune_models=True, n_trials=50):
        """Run the complete model training pipeline"""
        print("Starting model training pipeline...")
        
        # Load data
        self.load_data()
        
        # Define models
        self.define_models()
        
        # Train baseline models
        baseline_results = self.train_baseline_models()
        
        # Hyperparameter tuning for top models
        if tune_models:
            top_models = ['XGBoost', 'LightGBM', 'Random Forest']
            
            for model_name in top_models:
                if model_name in self.models:
                    self.hyperparameter_tuning(model_name, n_trials)
        
        # Evaluate best model
        test_accuracy = self.evaluate_best_model()
        
        # Get feature importance
        feature_importance = self.get_feature_importance()
        
        # Save best model
        self.save_best_model()
        
        print(f"\nTraining pipeline completed!")
        print(f"Best model: {self.best_model_name}")
        print(f"Test accuracy: {test_accuracy:.4f}")
        
        return {
            'best_model': self.best_model,
            'best_model_name': self.best_model_name,
            'test_accuracy': test_accuracy,
            'feature_importance': feature_importance,
            'training_history': self.training_history
        }

def main():
    # Initialize trainer
    trainer = InsuranceModelTrainer()
    
    # Run full pipeline
    results = trainer.run_full_training_pipeline(tune_models=True, n_trials=30)
    
    return trainer, results

if __name__ == "__main__":
    trainer, results = main()
