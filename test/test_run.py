#!/usr/bin/env python3
"""
Simple test to run preprocessing
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def main():
    print("🔧 Testing preprocessing...")
    
    try:
        from preprocessing.data_preprocessor import InsuranceDataPreprocessor
        
        # Initialize
        data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
        print(f"Data path: {data_path}")
        print(f"Data exists: {data_path.exists()}")
        
        # Run preprocessing
        preprocessor = InsuranceDataPreprocessor(str(data_path))
        summary = preprocessor.run_full_pipeline()
        
        print("✅ Preprocessing completed!")
        print(f"Summary: {summary}")
        
        # Check if files were created
        processed_dir = project_root / 'data' / 'processed'
        print(f"Processed dir: {processed_dir}")
        print(f"Files in processed dir: {list(processed_dir.glob('*')) if processed_dir.exists() else 'Directory not found'}")
        
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
