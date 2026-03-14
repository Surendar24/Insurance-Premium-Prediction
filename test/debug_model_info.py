#!/usr/bin/env python3
"""
Debug script to check model info content
"""

import os
import sys
import joblib

def debug_model_info():
    print("🔍 Debugging Model Info...")
    
    try:
        models_dir = 'models'
        model_info_path = os.path.join(models_dir, 'best_model_info.joblib')
        
        print(f"Model info path: {model_info_path}")
        print(f"File exists: {os.path.exists(model_info_path)}")
        
        if os.path.exists(model_info_path):
            model_info = joblib.load(model_info_path)
            print(f"Model info type: {type(model_info)}")
            print(f"Model info keys: {list(model_info.keys())}")
            
            print("\nModel info content:")
            for key, value in model_info.items():
                print(f"  {key}: {value} (type: {type(value)})")
                
            # Check specifically for best_params
            if 'best_params' in model_info:
                print(f"\nBest params found: {model_info['best_params']}")
            else:
                print("\n❌ No 'best_params' key found!")
                
        else:
            print("❌ Model info file not found!")
            
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    debug_model_info()
