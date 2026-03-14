#!/usr/bin/env python3
"""
Debug preprocessing to find the issue
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_preprocessing():
    print("🔍 Testing Preprocessing...")
    
    try:
        from preprocessing.data_preprocessor import InsuranceDataPreprocessor
        
        # Test data path
        data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
        print(f"Data path: {data_path}")
        print(f"Data exists: {data_path.exists()}")
        
        # Initialize preprocessor
        preprocessor = InsuranceDataPreprocessor(str(data_path))
        print(f"Preprocessor data path: {preprocessor.data_path}")
        
        # Load data
        preprocessor.load_data()
        print(f"Data loaded: {preprocessor.df.shape}")
        
        # Test save directory
        current_dir = os.path.dirname(os.path.abspath(__file__))
        save_dir = os.path.join(current_dir, 'data', 'processed')
        print(f"Save directory: {save_dir}")
        print(f"Save directory exists: {os.path.exists(save_dir)}")
        
        # Create directory
        os.makedirs(save_dir, exist_ok=True)
        print(f"Directory created: {os.path.exists(save_dir)}")
        
        # Test file save
        test_file = os.path.join(save_dir, 'test.csv')
        preprocessor.df.head().to_csv(test_file, index=False)
        print(f"Test file saved: {os.path.exists(test_file)}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = test_preprocessing()
    print(f"Test {'✅ PASSED' if success else '❌ FAILED'}")
