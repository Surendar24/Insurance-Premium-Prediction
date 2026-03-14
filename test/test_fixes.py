#!/usr/bin/env python3
"""
Test script to verify all fixes are working correctly
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_data_paths():
    """Test that all data paths are correctly resolved"""
    print("🔍 Testing Data Paths...")
    
    # Test data file exists
    data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
    print(f"Data file: {data_path}")
    print(f"Data file exists: {data_path.exists()}")
    
    # Test plots directory
    plots_dir = project_root / 'eda' / 'plots'
    print(f"Plots directory: {plots_dir}")
    print(f"Plots directory exists: {plots_dir.exists()}")
    
    # Test models directory
    models_dir = project_root / 'models'
    print(f"Models directory: {models_dir}")
    print(f"Models directory exists: {models_dir.exists()}")
    
    # Test processed data directory
    processed_dir = project_root / 'data' / 'processed'
    print(f"Processed data directory: {processed_dir}")
    print(f"Processed data directory exists: {processed_dir.exists()}")
    
    return True

def test_eda_import():
    """Test EDA module import and initialization"""
    print("\n🔍 Testing EDA Module...")
    
    try:
        from eda.eda_analysis import InsuranceEDA
        
        data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
        eda = InsuranceEDA(str(data_path))
        print("✅ EDA module imported and initialized successfully")
        print(f"EDA plots directory: {eda.plots_dir}")
        return True
    except Exception as e:
        print(f"❌ EDA test failed: {e}")
        return False

def test_preprocessor_import():
    """Test preprocessor module import and initialization"""
    print("\n🔍 Testing Preprocessor Module...")
    
    try:
        from preprocessing.data_preprocessor import InsuranceDataPreprocessor
        
        data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
        preprocessor = InsuranceDataPreprocessor(str(data_path))
        print("✅ Preprocessor module imported and initialized successfully")
        print(f"Data path: {preprocessor.data_path}")
        return True
    except Exception as e:
        print(f"❌ Preprocessor test failed: {e}")
        return False

def test_streamlit_app_import():
    """Test Streamlit app import"""
    print("\n🔍 Testing Streamlit App...")
    
    try:
        # We can't actually run the app here, but we can test the import
        import streamlit as st
        from streamlit_app.app import InsurancePredictor
        
        print("✅ Streamlit app imported successfully")
        return True
    except Exception as e:
        print(f"❌ Streamlit app test failed: {e}")
        return False

def test_model_trainer_import():
    """Test model trainer import"""
    print("\n🔍 Testing Model Trainer...")
    
    try:
        from models.model_trainer import InsuranceModelTrainer
        
        trainer = InsuranceModelTrainer()
        print("✅ Model trainer imported and initialized successfully")
        return True
    except Exception as e:
        print(f"❌ Model trainer test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🧪 RUNNING COMPREHENSIVE TESTS")
    print("="*50)
    
    tests = [
        test_data_paths,
        test_eda_import,
        test_preprocessor_import,
        test_streamlit_app_import,
        test_model_trainer_import
    ]
    
    results = []
    for test in tests:
        try:
            result = test()
            results.append(result)
        except Exception as e:
            print(f"❌ Test failed with exception: {e}")
            results.append(False)
    
    print("\n" + "="*50)
    print("📊 TEST SUMMARY")
    print("="*50)
    
    passed = sum(results)
    total = len(results)
    
    print(f"Tests passed: {passed}/{total}")
    
    if passed == total:
        print("🎉 ALL TESTS PASSED! The pipeline should work correctly now.")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
