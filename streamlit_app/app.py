import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

# Set page configuration
st.set_page_config(
    page_title="Insurance Premium Predictor",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .prediction-result {
        padding: 1.5rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .high-risk {
        background-color: #ff6b6b;
        color: white;
    }
    .medium-risk {
        background-color: #ffa726;
        color: white;
    }
    .low-risk {
        background-color: #66bb6a;
        color: white;
    }
</style>
""", unsafe_allow_html=True)

class InsurancePredictor:
    def __init__(self):
        self.model = None
        self.preprocessor = None
        self.label_encoder = None
        self.feature_names = None
        self.model_info = None
        self.load_models()
    
    def load_models(self):
        """Load trained models and preprocessors"""
        try:
            # Use absolute paths to avoid relative path issues
            current_dir = os.path.dirname(os.path.abspath(__file__))
            models_dir = os.path.join(current_dir, '..', 'models')
            
            # Load model and artifacts
            self.model = joblib.load(os.path.join(models_dir, 'best_model.joblib'))
            self.preprocessor = joblib.load(os.path.join(models_dir, 'preprocessor.joblib'))
            self.label_encoder = joblib.load(os.path.join(models_dir, 'label_encoder.joblib'))
            self.feature_names = joblib.load(os.path.join(models_dir, 'feature_names.joblib'))
            self.model_info = joblib.load(os.path.join(models_dir, 'best_model_info.joblib'))
            
            print("Models loaded successfully!")
            return True
        except Exception as e:
            st.error(f"Error loading models: {str(e)}")
            return False
    
    def get_unique_values(self):
        """Get unique values for categorical features"""
        try:
            # Load original data to get unique values
            # Use absolute path to avoid relative path issues
            current_dir = os.path.dirname(os.path.abspath(__file__))
            data_path = os.path.join(current_dir, '..', 'data', 'Indian_Insurance_Data.csv')
            df = pd.read_csv(data_path)
            
            unique_values = {
                'city': sorted(df['city'].unique()),
                'occupation': sorted(df['occupation'].unique()),
                'smoker': ['No', 'Yes']
            }
            
            return unique_values
        except Exception as e:
            st.error(f"Error loading data: {str(e)}")
            return {}
    
    def preprocess_input(self, input_data):
        """Preprocess input data for prediction"""
        try:
            # Convert to DataFrame
            df = pd.DataFrame([input_data])
            
            # Engineer features
            df['BMI'] = df['weight'] / ((df['height']/100) ** 2)
            
            # Age groups
            df['age_group'] = pd.cut(df['age'], 
                                    bins=[0, 25, 35, 45, 55, 100], 
                                    labels=['18-25', '26-35', '36-45', '46-55', '55+'])
            
            # Income groups
            df['income_group'] = pd.cut(df['income_lpa'], 
                                       bins=[0, 10, 20, 30, 50, 100], 
                                       labels=['0-10L', '10-20L', '20-30L', '30-50L', '50L+'])
            
            # Income to age ratio
            df['income_age_ratio'] = df['income_lpa'] / df['age']
            
            # Health score
            df['health_score'] = np.where(
                (df['BMI'] >= 18.5) & (df['BMI'] <= 24.9) & (df['smoker'] == 'No'),
                1, 0
            )
            
            # Define feature columns in correct order
            feature_columns = ['age', 'weight', 'height', 'income_lpa', 'BMI', 
                             'income_age_ratio', 'health_score', 'smoker', 'city', 
                             'occupation', 'age_group', 'income_group']
            
            # Ensure all columns are present
            for col in feature_columns:
                if col not in df.columns:
                    df[col] = 0  # Default value for missing columns
            
            # Select features in correct order
            df_features = df[feature_columns]
            
            # Transform using preprocessor
            transformed_data = self.preprocessor.transform(df_features)
            
            return transformed_data
            
        except Exception as e:
            st.error(f"Error preprocessing input: {str(e)}")
            return None
    
    def predict(self, input_data):
        """Make prediction"""
        try:
            # Preprocess input
            processed_input = self.preprocess_input(input_data)
            
            if processed_input is None:
                return None, None
            
            # Make prediction
            prediction = self.model.predict(processed_input)[0]
            probabilities = self.model.predict_proba(processed_input)[0]
            
            # Convert prediction back to label
            prediction_label = self.label_encoder.inverse_transform([prediction])[0]
            
            # Get class probabilities
            class_probabilities = dict(zip(self.label_encoder.classes_, probabilities))
            
            return prediction_label, class_probabilities
            
        except Exception as e:
            st.error(f"Error making prediction: {str(e)}")
            return None, None
    
    def get_risk_assessment(self, prediction_label, probabilities):
        """Get risk assessment based on prediction"""
        risk_levels = {
            'Low': {'level': 'Low Risk', 'color': 'low-risk', 'icon': '✅'},
            'Medium': {'level': 'Medium Risk', 'color': 'medium-risk', 'icon': '⚠️'},
            'High': {'level': 'High Risk', 'color': 'high-risk', 'icon': '🔴'}
        }
        
        risk_info = risk_levels.get(prediction_label, risk_levels['Medium'])
        risk_info['probability'] = probabilities.get(prediction_label, 0)
        
        return risk_info

def main():
    # Initialize predictor
    predictor = InsurancePredictor()
    
    if not predictor.model:
        st.error("Unable to load models. Please ensure models are trained and saved correctly.")
        return
    
    # Get unique values for dropdowns
    unique_values = predictor.get_unique_values()
    
    # Main header
    st.markdown('<h1 class="main-header">🏥 Insurance Premium Predictor</h1>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    Welcome to the Insurance Premium Prediction System! 
    Enter your details below to get an instant prediction of your insurance premium category.
    """)
    
    # Sidebar for inputs
    st.sidebar.header("📋 Enter Your Details")
    
    # Create input form
    with st.sidebar.form("prediction_form"):
        # Personal Information
        st.subheader("Personal Information")
        age = st.slider("Age", 18, 100, 30)
        weight = st.slider("Weight (kg)", 30, 150, 70)
        height = st.slider("Height (cm)", 100, 220, 170)
        
        # Financial Information
        st.subheader("Financial Information")
        income_lpa = st.number_input("Annual Income (Lakhs)", min_value=0.0, max_value=100.0, 
                                    value=15.0, step=0.5)
        
        # Lifestyle
        st.subheader("Lifestyle")
        smoker = st.selectbox("Do you smoke?", unique_values.get('smoker', ['No', 'Yes']))
        
        # Location and Occupation
        st.subheader("Location & Occupation")
        city = st.selectbox("City", unique_values.get('city', []))
        occupation = st.selectbox("Occupation", unique_values.get('occupation', []))
        
        # Submit button
        submit_button = st.form_submit_button("🔮 Predict Premium", use_container_width=True)
    
    # Main content area
    if submit_button:
        # Prepare input data
        input_data = {
            'age': age,
            'weight': weight,
            'height': height,
            'income_lpa': income_lpa,
            'smoker': smoker,
            'city': city,
            'occupation': occupation
        }
        
        # Make prediction
        with st.spinner("Analyzing your profile..."):
            prediction_label, probabilities = predictor.predict(input_data)
        
        if prediction_label:
            # Display results
            col1, col2 = st.columns([2, 1])
            
            with col1:
                st.subheader("🎯 Prediction Result")
                
                # Risk assessment
                risk_info = predictor.get_risk_assessment(prediction_label, probabilities)
                
                st.markdown(f"""
                <div class="prediction-result {risk_info['color']}">
                    <h2>{risk_info['icon']} {risk_info['level']}</h2>
                    <p><strong>Premium Category:</strong> {prediction_label}</p>
                    <p><strong>Confidence:</strong> {risk_info['probability']:.1%}</p>
                </div>
                """, unsafe_allow_html=True)
                
                # Probability distribution
                st.subheader("📊 Probability Distribution")
                
                prob_df = pd.DataFrame(list(probabilities.items()), 
                                     columns=['Category', 'Probability'])
                
                fig = px.bar(prob_df, x='Category', y='Probability', 
                           color='Category', 
                           color_discrete_map={'Low': 'green', 'Medium': 'orange', 'High': 'red'})
                
                fig.update_layout(
                    title="Prediction Confidence by Category",
                    xaxis_title="Premium Category",
                    yaxis_title="Probability",
                    yaxis_tickformat='.1%',
                    height=400
                )
                
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                st.subheader("📋 Profile Summary")
                
                # Calculate BMI
                bmi = weight / ((height/100) ** 2)
                
                st.markdown(f"""
                **Personal Details:**
                - Age: {age} years
                - Weight: {weight} kg
                - Height: {height} cm
                - BMI: {bmi:.1f}
                
                **Financial:**
                - Income: ₹{income_lpa:.1f}L/year
                
                **Lifestyle:**
                - Smoker: {smoker}
                - City: {city}
                - Occupation: {occupation}
                """)
                
                # BMI indicator
                if bmi < 18.5:
                    bmi_status = "Underweight"
                    bmi_color = "🟡"
                elif bmi <= 24.9:
                    bmi_status = "Normal"
                    bmi_color = "🟢"
                elif bmi <= 29.9:
                    bmi_status = "Overweight"
                    bmi_color = "🟡"
                else:
                    bmi_status = "Obese"
                    bmi_color = "🔴"
                
                st.markdown(f"**BMI Status:** {bmi_color} {bmi_status}")
    
    # Additional Information
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.subheader("📈 Model Information")
        if predictor.model_info:
            st.write(f"**Model:** {predictor.model_info.get('best_model_name', 'Unknown')}")
            st.write(f"**Accuracy:** {predictor.model_info.get('test_accuracy', 0):.1%}")
            st.write(f"**Features:** {len(predictor.feature_names) if predictor.feature_names else 0}")
        else:
            st.write("Model information not available")
    
    with col2:
        st.subheader("🏥 Premium Categories")
        st.markdown("""
        - **Low**: Basic coverage, affordable premiums
        - **Medium**: Standard coverage, moderate premiums  
        - **High**: Comprehensive coverage, higher premiums
        """)
    
    with col3:
        st.subheader("💡 Tips")
        st.markdown("""
        - Maintain healthy BMI for lower premiums
        - Non-smokers get better rates
        - Higher income may affect premium category
        - Regular health check-ups help
        """)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    <div style='text-align: center; color: #666;'>
        <p>Insurance Premium Predictor | Machine Learning Model | Not for actual insurance decisions</p>
    </div>
    """, unsafe_allow_html=True)

if __name__ == "__main__":
    main()
