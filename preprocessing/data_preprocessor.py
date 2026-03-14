import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
import joblib
import os

class InsuranceDataPreprocessor:
    def __init__(self, data_path):
        # Convert to string if it's a Path object
        data_path = str(data_path)
        if data_path.startswith('../'):
            # Convert relative path to absolute path
            current_dir = os.path.dirname(os.path.abspath(__file__))
            self.data_path = os.path.join(current_dir, data_path)
        else:
            self.data_path = data_path
        self.df = None
        self.X_train = None
        self.X_test = None
        self.X_val = None
        self.y_train = None
        self.y_test = None
        self.y_val = None
        self.preprocessor = None
        self.label_encoder = None
        self.feature_names = None
        
    def load_data(self):
        """Load and prepare the dataset"""
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset loaded with shape: {self.df.shape}")
        return self.df
    
    def engineer_features(self):
        """Create engineered features"""
        # BMI calculation
        self.df['BMI'] = self.df['weight'] / ((self.df['height']/100) ** 2)
        
        # Age groups
        self.df['age_group'] = pd.cut(self.df['age'], 
                                     bins=[0, 25, 35, 45, 55, 100], 
                                     labels=['18-25', '26-35', '36-45', '46-55', '55+'])
        
        # Income groups
        self.df['income_group'] = pd.cut(self.df['income_lpa'], 
                                        bins=[0, 10, 20, 30, 50, 100], 
                                        labels=['0-10L', '10-20L', '20-30L', '30-50L', '50L+'])
        
        # Income to age ratio
        self.df['income_age_ratio'] = self.df['income_lpa'] / self.df['age']
        
        # Health score (simplified)
        self.df['health_score'] = np.where(
            (self.df['BMI'] >= 18.5) & (self.df['BMI'] <= 24.9) & (self.df['smoker'] == False),
            1, 0
        )
        
        print("Features engineered successfully")
        return self.df
    
    def prepare_features_and_target(self):
        """Separate features and target"""
        # Define feature columns
        numerical_features = ['age', 'weight', 'height', 'income_lpa', 'BMI', 'income_age_ratio', 'health_score']
        categorical_features = ['smoker', 'city', 'occupation', 'age_group', 'income_group']
        
        # Combine all features
        feature_columns = numerical_features + categorical_features
        
        X = self.df[feature_columns]
        y = self.df['insurance_premium_category']
        
        print(f"Features prepared: {len(feature_columns)} features")
        print(f"Numerical features: {len(numerical_features)}")
        print(f"Categorical features: {len(categorical_features)}")
        
        return X, y, numerical_features, categorical_features
    
    def create_preprocessor(self, numerical_features, categorical_features):
        """Create preprocessing pipeline"""
        # Numerical preprocessing
        numerical_transformer = Pipeline(steps=[
            ('scaler', StandardScaler())
        ])
        
        # Categorical preprocessing
        categorical_transformer = Pipeline(steps=[
            ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
        ])
        
        # Combine preprocessors
        self.preprocessor = ColumnTransformer(
            transformers=[
                ('num', numerical_transformer, numerical_features),
                ('cat', categorical_transformer, categorical_features)
            ]
        )
        
        return self.preprocessor
    
    def encode_target(self, y):
        """Encode target variable"""
        self.label_encoder = LabelEncoder()
        y_encoded = self.label_encoder.fit_transform(y)
        
        print(f"Target classes: {list(self.label_encoder.classes_)}")
        print(f"Target mapping: {dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))}")
        
        return y_encoded
    
    def split_data(self, X, y):
        """Split data into train, validation, and test sets"""
        # Set random state for reproducibility
        RANDOM_STATE = 42
        
        # First split: separate test set (20%)
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=0.2, random_state=RANDOM_STATE, stratify=y
        )
        
        # Second split: separate train and validation from remaining data
        # Validation will be 10% of original data, train will be 70% of original data
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=0.125, random_state=RANDOM_STATE, stratify=y_temp
        )  # 0.125 * 0.8 = 0.1 (10% of original)
        
        self.X_train = X_train
        self.X_val = X_val
        self.X_test = X_test
        self.y_train = y_train
        self.y_val = y_val
        self.y_test = y_test
        
        print(f"Data split completed:")
        print(f"Training set: {X_train.shape}")
        print(f"Validation set: {X_val.shape}")
        print(f"Test set: {X_test.shape}")
        
        return X_train, X_val, X_test, y_train, y_val, y_test
    
    def fit_preprocessor(self):
        """Fit the preprocessor on training data"""
        self.preprocessor.fit(self.X_train)
        
        # Get feature names after preprocessing
        feature_names_out = self.preprocessor.get_feature_names_out()
        self.feature_names = feature_names_out.tolist()
        
        print(f"Preprocessor fitted. Total features after preprocessing: {len(self.feature_names)}")
        
        return self.preprocessor
    
    def transform_data(self):
        """Transform all datasets using fitted preprocessor"""
        X_train_transformed = self.preprocessor.transform(self.X_train)
        X_val_transformed = self.preprocessor.transform(self.X_val)
        X_test_transformed = self.preprocessor.transform(self.X_test)
        
        print(f"Data transformed successfully:")
        print(f"Training set shape: {X_train_transformed.shape}")
        print(f"Validation set shape: {X_val_transformed.shape}")
        print(f"Test set shape: {X_test_transformed.shape}")
        
        return X_train_transformed, X_val_transformed, X_test_transformed
    
    def save_preprocessor(self, save_path=None):
        """Save the fitted preprocessor"""
        if save_path is None:
            # Use absolute path to save in correct location
            current_dir = os.path.dirname(os.path.abspath(__file__))
            save_path = os.path.join(current_dir, '..', 'models', 'preprocessor.joblib')
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(self.preprocessor, save_path)
        print(f"Preprocessor saved to {save_path}")
    
    def save_label_encoder(self, save_path=None):
        """Save the label encoder"""
        if save_path is None:
            # Use absolute path to save in correct location
            current_dir = os.path.dirname(os.path.abspath(__file__))
            save_path = os.path.join(current_dir, '..', 'models', 'label_encoder.joblib')
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(self.label_encoder, save_path)
        print(f"Label encoder saved to {save_path}")
    
    def save_feature_names(self, save_path=None):
        """Save feature names"""
        if save_path is None:
            # Use absolute path to save in correct location
            current_dir = os.path.dirname(os.path.abspath(__file__))
            save_path = os.path.join(current_dir, '..', 'models', 'feature_names.joblib')
        
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        joblib.dump(self.feature_names, save_path)
        print(f"Feature names saved to {save_path}")
    
    def save_processed_data(self, save_dir=None):
        """Save processed datasets"""
        if save_dir is None:
            # Use absolute path to save in correct location
            current_dir = os.path.dirname(os.path.abspath(__file__))
            save_dir = os.path.join(current_dir, '..', 'data', 'processed')
        
        os.makedirs(save_dir, exist_ok=True)
        
        # Ensure save_dir ends with separator
        if not save_dir.endswith(os.sep):
            save_dir = save_dir + os.sep
        
        # Transform data
        X_train_transformed, X_val_transformed, X_test_transformed = self.transform_data()
        
        # Create DataFrames with feature names
        train_df = pd.DataFrame(X_train_transformed, columns=self.feature_names)
        train_df['target'] = self.y_train
        
        val_df = pd.DataFrame(X_val_transformed, columns=self.feature_names)
        val_df['target'] = self.y_val
        
        test_df = pd.DataFrame(X_test_transformed, columns=self.feature_names)
        test_df['target'] = self.y_test
        
        # Save datasets
        train_df.to_csv(os.path.join(save_dir, 'train_data.csv'), index=False)
        val_df.to_csv(os.path.join(save_dir, 'val_data.csv'), index=False)
        test_df.to_csv(os.path.join(save_dir, 'test_data.csv'), index=False)
        
        print(f"Processed data saved to {save_dir}")
        print(f"Train: {train_df.shape}, Val: {val_df.shape}, Test: {test_df.shape}")
        
        return train_df, val_df, test_df
    
    def get_data_summary(self):
        """Get summary of processed data"""
        summary = {
            'total_samples': len(self.df),
            'train_samples': len(self.X_train),
            'val_samples': len(self.X_val),
            'test_samples': len(self.X_test),
            'features_count': len(self.feature_names),
            'target_classes': list(self.label_encoder.classes_),
            'target_mapping': dict(zip(self.label_encoder.classes_, range(len(self.label_encoder.classes_))))
        }
        
        print("\n" + "="*50)
        print("DATA PROCESSING SUMMARY")
        print("="*50)
        for key, value in summary.items():
            print(f"{key}: {value}")
        
        return summary
    
    def run_full_pipeline(self):
        """Run the complete preprocessing pipeline"""
        print("Starting data preprocessing pipeline...")
        
        # Load and engineer features
        self.load_data()
        self.engineer_features()
        
        # Prepare features and target
        X, y, numerical_features, categorical_features = self.prepare_features_and_target()
        
        # Encode target
        y_encoded = self.encode_target(y)
        
        # Split data
        self.split_data(X, y_encoded)
        
        # Create and fit preprocessor
        self.create_preprocessor(numerical_features, categorical_features)
        self.fit_preprocessor()
        
        # Save artifacts
        self.save_preprocessor()
        self.save_label_encoder()
        self.save_feature_names()
        
        # Save processed data
        self.save_processed_data()
        
        # Get summary
        summary = self.get_data_summary()
        
        print("\nData preprocessing completed successfully!")
        return summary

def main():
    # Initialize preprocessor
    data_path = '../data/Indian_Insurance_Data.csv'
    preprocessor = InsuranceDataPreprocessor(data_path)
    
    # Run full pipeline
    summary = preprocessor.run_full_pipeline()
    
    return preprocessor, summary

if __name__ == "__main__":
    preprocessor, summary = main()
