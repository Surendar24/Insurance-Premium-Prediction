#!/usr/bin/env python3
"""
Test Streamlit model loading
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def test_streamlit_loading():
    print("🔍 Testing Streamlit Model Loading...")
    
    try:
        from streamlit_app.app import InsurancePredictor
        
        # Initialize predictor
        predictor = InsurancePredictor()
        
        # Load models
        print("Loading models...")
        success = predictor.load_models()
        print(f"Models loaded: {success}")
        
        # Check model info
        print(f"Model info type: {type(predictor.model_info)}")
        if predictor.model_info:
            print(f"Model info keys: {list(predictor.model_info.keys())}")
            print(f"Best params: {predictor.model_info.get('best_params', 'NOT FOUND')}")
            print(f"Best model name: {predictor.model_info.get('best_model_name', 'NOT FOUND')}")
        else:
            print("❌ No model info loaded!")
            
        return True
        
    except Exception as e:
        print(f"❌ Error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    test_streamlit_loading()
