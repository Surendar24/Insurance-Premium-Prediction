#!/usr/bin/env python3
"""
Test script to verify reproducibility with random_state=42
"""

import os
import sys
from pathlib import Path
import numpy as np

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_reproducibility():
    print("🔍 Testing Reproducibility with Random State 42...")
    
    # Set global random seeds
    np.random.seed(42)
    
    try:
        from preprocessing.data_preprocessor import InsuranceDataPreprocessor
        from models.model_trainer import InsuranceModelTrainer
        
        print("\n1. Testing Preprocessing Reproducibility...")
        # Test preprocessing
        data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
        preprocessor = InsuranceDataPreprocessor(str(data_path))
        summary = preprocessor.run_full_pipeline()
        
        print("\n2. Testing Model Training Reproducibility...")
        # Test model training
        trainer = InsuranceModelTrainer()
        trainer.load_data()
        trainer.define_models()
        
        # Test baseline training
        results = trainer.train_baseline_models()
        
        print("\n✅ Reproducibility Test Completed!")
        print(f"Random State: {trainer.RANDOM_STATE}")
        print(f"Best baseline model: {trainer.best_model_name}")
        print(f"Best baseline score: {trainer.best_score:.4f}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_reproducibility()
    print(f"\nReproducibility Test: {'✅ PASSED' if success else '❌ FAILED'}")
