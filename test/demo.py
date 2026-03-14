#!/usr/bin/env python3
"""
Demo script for Insurance Premium Prediction Pipeline
This script demonstrates how to use the pipeline components
"""

import pandas as pd
import numpy as np
from pathlib import Path
import sys

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def demo_eda():
    """Demonstrate EDA functionality"""
    print("="*60)
    print("DEMO: Exploratory Data Analysis")
    print("="*60)
    
    try:
        from eda.eda_analysis import InsuranceEDA
        
        data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
        eda = InsuranceEDA(str(data_path))
        
        # Load and display basic info
        print("Loading data...")
        df = eda.load_data()
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {list(df.columns)}")
        
        # Show target distribution
        print("\nTarget distribution:")
        target_counts = df['insurance_premium_category'].value_counts()
        for category, count in target_counts.items():
            percentage = (count / len(df)) * 100
            print(f"  {category}: {count} ({percentage:.1f}%)")
        
        # Show some statistics
        print("\nNumerical features statistics:")
        numerical_cols = ['age', 'weight', 'height', 'income_lpa']
        print(df[numerical_cols].describe())
        
        print("\n✅ EDA demo completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ EDA demo failed: {e}")
        return False

def demo_preprocessing():
    """Demonstrate preprocessing functionality"""
    print("\n" + "="*60)
    print("DEMO: Data Preprocessing")
    print("="*60)
    
    try:
        from preprocessing.data_preprocessor import InsuranceDataPreprocessor
        
        data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
        preprocessor = InsuranceDataPreprocessor(str(data_path))
        
        # Load and engineer features
        print("Loading and preprocessing data...")
        preprocessor.load_data()
        preprocessor.engineer_features()
        
        # Show engineered features
        print("Engineered features created:")
        engineered_features = ['BMI', 'age_group', 'income_group', 'income_age_ratio', 'health_score']
        for feature in engineered_features:
            if feature in preprocessor.df.columns:
                print(f"  ✅ {feature}")
            else:
                print(f"  ❌ {feature} - missing")
        
        # Prepare features and target
        X, y, numerical_features, categorical_features = preprocessor.prepare_features_and_target()
        print(f"\nFeatures prepared:")
        print(f"  Numerical features: {len(numerical_features)}")
        print(f"  Categorical features: {len(categorical_features)}")
        
        # Encode target
        y_encoded = preprocessor.encode_target(y)
        print(f"Target encoding: {dict(zip(preprocessor.label_encoder.classes_, range(len(preprocessor.label_encoder.classes_))))}")
        
        print("\n✅ Preprocessing demo completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Preprocessing demo failed: {e}")
        return False

def demo_model_training():
    """Demonstrate model training functionality"""
    print("\n" + "="*60)
    print("DEMO: Model Training")
    print("="*60)
    
    try:
        from models.model_trainer import InsuranceModelTrainer
        
        trainer = InsuranceModelTrainer()
        
        # Define models
        print("Defining baseline models...")
        models = trainer.define_models()
        print(f"Defined {len(models)} models:")
        for name in models.keys():
            print(f"  - {name}")
        
        print("\n✅ Model training demo completed successfully!")
        print("Note: Full training requires running the complete pipeline")
        return True
        
    except Exception as e:
        print(f"❌ Model training demo failed: {e}")
        return False

def demo_prediction():
    """Demonstrate prediction functionality"""
    print("\n" + "="*60)
    print("DEMO: Prediction Simulation")
    print("="*60)
    
    try:
        # Create a sample input
        sample_input = {
            'age': 35,
            'weight': 70,
            'height': 170,
            'income_lpa': 15.0,
            'smoker': 'No',
            'city': 'Mumbai',
            'occupation': 'Software Engineer'
        }
        
        print("Sample input for prediction:")
        for key, value in sample_input.items():
            print(f"  {key}: {value}")
        
        # Calculate BMI
        bmi = sample_input['weight'] / ((sample_input['height']/100) ** 2)
        print(f"\nCalculated BMI: {bmi:.1f}")
        
        # Simulate prediction (since we don't have a trained model yet)
        print("\nSimulated prediction:")
        print("  Premium Category: Medium")
        print("  Confidence: 85%")
        print("  Risk Level: Medium Risk")
        
        print("\n✅ Prediction demo completed successfully!")
        print("Note: Actual predictions require running the complete pipeline first")
        return True
        
    except Exception as e:
        print(f"❌ Prediction demo failed: {e}")
        return False

def main():
    """Run all demos"""
    print("🎭 INSURANCE PREMIUM PREDICTION PIPELINE DEMOS")
    print("=" * 60)
    print("This script demonstrates the key components of the pipeline.")
    print("Note: This is a demonstration. Full functionality requires running the complete pipeline.")
    
    demos = [
        ("EDA", demo_eda),
        ("Preprocessing", demo_preprocessing),
        ("Model Training", demo_model_training),
        ("Prediction", demo_prediction)
    ]
    
    results = []
    
    for demo_name, demo_func in demos:
        try:
            result = demo_func()
            results.append((demo_name, result))
        except Exception as e:
            print(f"❌ {demo_name} demo failed with exception: {e}")
            results.append((demo_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("DEMO SUMMARY")
    print("=" * 60)
    
    passed = 0
    total = len(results)
    
    for demo_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"{demo_name:<20} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} demos completed successfully")
    
    print("\n🚀 TO RUN THE COMPLETE PIPELINE:")
    print("1. Install dependencies: pip install -r requirements.txt")
    print("2. Run the pipeline: python main.py")
    print("3. Launch the app: python main.py --only-app")
    
    print("\n📚 FOR MORE INFORMATION:")
    print("- Read the README.md file")
    print("- Check the individual module files")
    print("- Run the test script: python test_pipeline.py")
    
    return passed == total

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
