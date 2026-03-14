#!/usr/bin/env python3
"""
Test script to verify the insurance premium prediction pipeline
"""

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_data_loading():
    """Test if data can be loaded"""
    print("Testing data loading...")
    
    data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
    
    if not data_path.exists():
        print(f"❌ Data file not found: {data_path}")
        return False
    
    try:
        df = pd.read_csv(data_path)
        print(f"✅ Data loaded successfully: {df.shape}")
        print(f"   Columns: {list(df.columns)}")
        return True
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return False

def test_eda():
    """Test EDA functionality"""
    print("\nTesting EDA...")
    
    try:
        from eda.eda_analysis import InsuranceEDA
        
        data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
        eda = InsuranceEDA(str(data_path))
        
        # Test basic info
        basic_info = eda.basic_info()
        print("✅ EDA basic info test passed")
        
        return True
    except Exception as e:
        print(f"❌ EDA test failed: {e}")
        return False

def test_preprocessing():
    """Test preprocessing functionality"""
    print("\nTesting preprocessing...")
    
    try:
        from preprocessing.data_preprocessor import InsuranceDataPreprocessor
        
        data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
        preprocessor = InsuranceDataPreprocessor(str(data_path))
        
        # Test data loading and feature engineering
        preprocessor.load_data()
        preprocessor.engineer_features()
        
        print(f"✅ Preprocessing test passed")
        print(f"   Engineered features: BMI, age_group, income_group, etc.")
        
        return True
    except Exception as e:
        print(f"❌ Preprocessing test failed: {e}")
        return False

def test_model_training():
    """Test model training functionality"""
    print("\nTesting model training...")
    
    try:
        from models.model_trainer import InsuranceModelTrainer
        
        trainer = InsuranceModelTrainer()
        
        # Test model definition
        models = trainer.define_models()
        print(f"✅ Model training setup passed")
        print(f"   Defined {len(models)} models")
        
        return True
    except Exception as e:
        print(f"❌ Model training test failed: {e}")
        return False

def test_streamlit_app():
    """Test Streamlit app components"""
    print("\nTesting Streamlit app...")
    
    try:
        # Check if app file exists
        app_path = project_root / 'streamlit_app' / 'app.py'
        
        if not app_path.exists():
            print(f"❌ Streamlit app file not found: {app_path}")
            return False
        
        print("✅ Streamlit app file exists")
        
        # Try to import the predictor class
        sys.path.append(str(project_root / 'streamlit_app'))
        from app import InsurancePredictor
        
        print("✅ Streamlit app imports successfully")
        
        return True
    except Exception as e:
        print(f"❌ Streamlit app test failed: {e}")
        return False

def test_dependencies():
    """Test if all required dependencies are available"""
    print("\nTesting dependencies...")
    
    required_packages = [
        'pandas', 'numpy', 'matplotlib', 'seaborn', 'scikit-learn',
        'plotly', 'streamlit', 'joblib', 'xgboost', 'lightgbm', 'optuna'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            if package == 'scikit-learn':
                import sklearn
            elif package == 'plotly':
                import plotly
            else:
                __import__(package)
            print(f"✅ {package}")
        except ImportError:
            print(f"❌ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("Run: pip install -r requirements.txt")
        return False
    
    return True

def main():
    """Run all tests"""
    print("🧪 INSURANCE PREMIUM PREDICTION PIPELINE TESTS")
    print("=" * 60)
    
    tests = [
        ("Dependencies", test_dependencies),
        ("Data Loading", test_data_loading),
        ("EDA", test_eda),
        ("Preprocessing", test_preprocessing),
        ("Model Training", test_model_training),
        ("Streamlit App", test_streamlit_app)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("TEST SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{test_name:<20} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The pipeline is ready to use.")
        print("\nNext steps:")
        print("1. Install dependencies: pip install -r requirements.txt")
        print("2. Run the full pipeline: python main.py")
        print("3. Launch the app: python main.py --only-app")
    else:
        print("⚠️  Some tests failed. Please check the errors above.")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
