#!/usr/bin/env python3
"""
Insurance Premium Prediction Pipeline
=====================================

This is the main script to run the complete insurance premium prediction pipeline.
It orchestrates the entire process from data loading to model training and evaluation.

Usage:
    python main.py

Pipeline Steps:
1. Exploratory Data Analysis (EDA)
2. Data Preprocessing and Feature Engineering
3. Model Training with Hyperparameter Tuning
4. Model Evaluation and Saving
5. Streamlit App Launch

Author: AI Assistant
Date: 2025
"""

import os
import sys
import argparse
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

from eda.eda_analysis import InsuranceEDA
from preprocessing.data_preprocessor import InsuranceDataPreprocessor
from models.model_trainer import InsuranceModelTrainer

def run_eda(data_path):
    """Run Exploratory Data Analysis"""
    print("="*60)
    print("STEP 1: EXPLORATORY DATA ANALYSIS")
    print("="*60)
    
    # Create plots directory
    plots_dir = project_root / 'eda' / 'plots'
    os.makedirs(plots_dir, exist_ok=True)
    print(f"Plots directory: {plots_dir}")
    
    try:
        # Initialize and run EDA
        eda = InsuranceEDA(data_path)
        eda.basic_info()
        eda.target_distribution()
        eda.numerical_features_analysis()
        eda.categorical_features_analysis()
        eda.correlation_analysis()
        eda.feature_engineering_insights()
        eda.generate_summary_report()
        print("✅ EDA completed successfully!")
        return True
    except Exception as e:
        print(f"❌ EDA failed: {e}")
        return False

def run_preprocessing(data_path):
    """Run Data Preprocessing"""
    print("\n" + "="*60)
    print("STEP 2: DATA PREPROCESSING")
    print("="*60)
    
    # Initialize preprocessor
    preprocessor = InsuranceDataPreprocessor(data_path)
    
    # Run full preprocessing pipeline
    summary = preprocessor.run_full_pipeline()
    
    print("\nPreprocessing completed successfully!")
    return preprocessor, summary

def run_model_training():
    """Run Model Training and Evaluation"""
    print("\n" + "="*60)
    print("STEP 3: MODEL TRAINING")
    print("="*60)
    
    # Initialize trainer
    trainer = InsuranceModelTrainer()
    
    # Run full training pipeline
    results = trainer.run_full_training_pipeline(tune_models=True, n_trials=30)
    
    print("\nModel training completed successfully!")
    return trainer, results

def launch_streamlit_app():
    """Launch Streamlit Application"""
    print("\n" + "="*60)
    print("STEP 4: LAUNCHING STREAMLIT APP")
    print("="*60)
    
    app_path = project_root / 'streamlit_app' / 'app.py'
    
    if not app_path.exists():
        print(f"Error: Streamlit app not found at {app_path}")
        return False
    
    print(f"Launching Streamlit app from: {app_path}")
    print("The app will open in your default browser...")
    print("Press Ctrl+C to stop the app")
    
    # Launch Streamlit
    import subprocess
    try:
        subprocess.run([
            'streamlit', 'run', str(app_path),
            '--server.port', '8501',
            '--server.address', 'localhost'
        ], check=True)
    except subprocess.CalledProcessError as e:
        print(f"Error launching Streamlit: {e}")
        return False
    except KeyboardInterrupt:
        print("\nStreamlit app stopped by user")
        return True
    
    return True

def main():
    """Main function to run the complete pipeline"""
    parser = argparse.ArgumentParser(description='Insurance Premium Prediction Pipeline')
    parser.add_argument('--data-path', type=str, 
                       default='data/Indian_Insurance_Data.csv',
                       help='Path to the dataset')
    parser.add_argument('--skip-eda', action='store_true',
                       help='Skip EDA step')
    parser.add_argument('--skip-preprocessing', action='store_true',
                       help='Skip preprocessing step')
    parser.add_argument('--skip-training', action='store_true',
                       help='Skip model training step')
    parser.add_argument('--skip-app', action='store_true',
                       help='Skip Streamlit app launch')
    parser.add_argument('--only-app', action='store_true',
                       help='Only launch Streamlit app')
    
    args = parser.parse_args()
    
    # Construct full data path
    data_path = project_root / args.data_path
    
    print("🏥 INSURANCE PREMIUM PREDICTION PIPELINE 🏥")
    print("="*60)
    
    # Check if data file exists
    if not data_path.exists():
        print(f"Error: Data file not found at {data_path}")
        return False
    
    # If only app is requested, launch it directly
    if args.only_app:
        return launch_streamlit_app()
    
    # Run EDA
    if not args.skip_eda:
        try:
            eda = run_eda(data_path)
        except Exception as e:
            print(f"Error in EDA: {e}")
            return False
    else:
        print("Skipping EDA step...")
    
    # Run Preprocessing
    if not args.skip_preprocessing:
        try:
            preprocessor, summary = run_preprocessing(data_path)
        except Exception as e:
            print(f"Error in preprocessing: {e}")
            return False
    else:
        print("Skipping preprocessing step...")
    
    # Run Model Training
    if not args.skip_training:
        try:
            trainer, results = run_model_training()
        except Exception as e:
            print(f"Error in model training: {e}")
            return False
    else:
        print("Skipping model training step...")
    
    # Launch Streamlit App
    if not args.skip_app:
        try:
            launch_streamlit_app()
        except Exception as e:
            print(f"Error launching app: {e}")
            return False
    else:
        print("Skipping Streamlit app launch...")
    
    print("\n" + "="*60)
    print("PIPELINE COMPLETED SUCCESSFULLY!")
    print("="*60)
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
