#!/usr/bin/env python3
"""
Simplified Insurance Premium Prediction Pipeline
This version skips EDA plotting and focuses on model training
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def run_simple_pipeline():
    """Run simplified pipeline without plotting"""
    print("🏥 SIMPLIFIED INSURANCE PREMIUM PREDICTION PIPELINE")
    print("=" * 60)
    
    # Step 1: Data Preprocessing
    print("\nSTEP 1: DATA PREPROCESSING")
    print("-" * 40)
    
    try:
        from preprocessing.data_preprocessor import InsuranceDataPreprocessor
        
        data_path = 'data/Indian_Insurance_Data.csv'
        preprocessor = InsuranceDataPreprocessor(data_path)
        
        # Run preprocessing pipeline
        summary = preprocessor.run_full_pipeline()
        print("✅ Preprocessing completed successfully!")
        
    except Exception as e:
        print(f"❌ Preprocessing failed: {e}")
        return False
    
    # Step 2: Model Training
    print("\nSTEP 2: MODEL TRAINING")
    print("-" * 40)
    
    try:
        from models.model_trainer import InsuranceModelTrainer
        
        trainer = InsuranceModelTrainer()
        
        # Run training pipeline with fewer trials for speed
        results = trainer.run_full_training_pipeline(tune_models=True, n_trials=10)
        print("✅ Model training completed successfully!")
        print(f"Best model: {results['best_model_name']}")
        print(f"Test accuracy: {results['test_accuracy']:.4f}")
        
    except Exception as e:
        print(f"❌ Model training failed: {e}")
        return False
    
    # Step 3: Launch Streamlit App
    print("\nSTEP 3: LAUNCHING STREAMLIT APP")
    print("-" * 40)
    
    try:
        import subprocess
        
        app_path = project_root / 'streamlit_app' / 'app.py'
        print(f"Launching Streamlit app...")
        print("The app will open in your browser at http://localhost:8501")
        print("Press Ctrl+C to stop the app")
        
        # Launch Streamlit
        subprocess.run([
            'streamlit', 'run', str(app_path),
            '--server.port', '8501',
            '--server.address', 'localhost'
        ], check=True)
        
    except KeyboardInterrupt:
        print("\n👋 Streamlit app stopped by user")
        return True
    except Exception as e:
        print(f"❌ App launch failed: {e}")
        print("You can manually run: streamlit run streamlit_app/app.py")
        return False
    
    print("\n🎉 Pipeline completed successfully!")
    return True

if __name__ == "__main__":
    success = run_simple_pipeline()
    sys.exit(0 if success else 1)
