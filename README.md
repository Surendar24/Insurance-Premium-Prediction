# Insurance Premium Prediction Pipeline

A comprehensive machine learning pipeline for predicting insurance premium categories based on demographic, financial, and lifestyle factors.

## Project Overview

This project implements an end-to-end machine learning solution that:

- Performs exploratory data analysis on insurance data
- Preprocesses and engineers features
- Trains multiple ML models with hyperparameter tuning
- Provides an interactive Streamlit UI for predictions

## Dataset

The dataset contains the following features:

- **Demographics**: Age, Weight, Height, City, Occupation
- **Financial**: Annual Income (in Lakhs)
- **Lifestyle**: Smoker status
- **Target**: Insurance Premium Category (Low, Medium, High)

## Project Structure

```
insurance_premium_prediction/
├── data/
│   ├── Indian_Insurance_Data.csv          # Original dataset
│   ├── processed_insurance_data.csv        # Processed data with engineered features
│   └── processed/
│       ├── train_data.csv                  # Training set
│       ├── val_data.csv                    # Validation set
│       └── test_data.csv                   # Test set
├── eda/
│   ├── eda_analysis.py                     # EDA analysis script
│   └── plots/                              # Generated plots and visualizations
├── preprocessing/
│   └── data_preprocessor.py                # Data preprocessing pipeline
├── models/
│   ├── model_trainer.py                    # Model training and evaluation
│   ├── best_model.joblib                   # Trained model
│   ├── preprocessor.joblib                 # Fitted preprocessor
│   ├── label_encoder.joblib                # Label encoder
│   └── feature_names.joblib               # Feature names
├── streamlit_app/
│   └── app.py                              # Interactive web application
├── notebooks/
│   └── (Jupyter notebooks for analysis)
├── main.py                                 # Main pipeline runner
├── requirements.txt                        # Python dependencies
└── README.md                              # This file
```

## Quick Start

### 1. Setup Environment

```bash
# Clone or navigate to the project directory
cd insurance_premium_prediction

# Install dependencies
pip install -r requirements.txt
```

### 2. Run Complete Pipeline

```bash
# Run the entire pipeline
python main.py

# Or run specific steps only
python main.py --skip-eda          # Skip EDA
python main.py --skip-training     # Skip model training
python main.py --only-app          # Only launch Streamlit app
```

### 3. Launch Streamlit App

```bash
# Launch the interactive web app
streamlit run streamlit_app/app.py

# Or use the main script
python main.py --only-app
```

## Pipeline Steps

### Step 1: Exploratory Data Analysis (EDA)

The EDA module performs:

- Basic data analysis and statistics
- Target variable distribution analysis
- Numerical feature analysis with histograms and box plots
- Categorical feature analysis
- Correlation analysis
- Feature engineering insights
- Comprehensive summary report

**Key Features Created:**

- BMI (Body Mass Index)
- Age groups (binned)
- Income groups (binned)
- Income-to-age ratio
- Health score (based on BMI and smoking status)

### Step 2: Data Preprocessing

The preprocessing module handles:

- Feature engineering (BMI, age/income groups)
- Target variable encoding
- Train/validation/test split (70/20/10)
- Feature scaling and encoding
- Pipeline creation for reproducible preprocessing

### Step 3: Model Training

The training module implements:

- **Baseline Models**: Logistic Regression, Random Forest, Gradient Boosting, XGBoost, LightGBM, SVM, KNN, Decision Tree, Naive Bayes
- **Hyperparameter Tuning**: Using Optuna for XGBoost, LightGBM, and Random Forest
- **Cross-validation**: 5-fold CV for robust evaluation
- **Model Selection**: Best model based on validation accuracy
- **Feature Importance**: Analysis of key predictive features

### Step 4: Streamlit Application

The web app provides:

- Interactive form for user input
- Real-time predictions
- Probability distributions
- Risk assessment visualization
- Profile summary with BMI calculation
- Model information and tips

## Technologies Used

- **Data Processing**: Pandas, NumPy
- **Machine Learning**: Scikit-learn, XGBoost, LightGBM
- **Hyperparameter Tuning**: Optuna
- **Visualization**: Matplotlib, Seaborn, Plotly
- **Web App**: Streamlit
- **Model Persistence**: Joblib

## Model Performance

The pipeline evaluates multiple models and selects the best performer based on:

- Validation accuracy
- Cross-validation scores
- Overfitting analysis
- Test set evaluation

Typical performance metrics:

- **Accuracy**: ~85-90%
- **Cross-validation**: Consistent performance across folds
- **Feature Importance**: Income, BMI, and smoking status are top predictors

## Features

### Engineered Features

1. **BMI**: Weight/Height² ratio
2. **Age Groups**: 18-25, 26-35, 36-45, 46-55, 55+
3. **Income Groups**: 0-10L, 10-20L, 20-30L, 30-50L, 50L+
4. **Income-Age Ratio**: Income divided by age
5. **Health Score**: Binary indicator based on BMI and smoking

### Model Selection

- **XGBoost**: Typically performs best with gradient boosting
- **LightGBM**: Fast training with good performance
- **Random Forest**: Robust ensemble method

## Interactive Dashboard

The Streamlit app features:

- **Input Form**: Age, weight, height, income, smoking status, city, occupation
- **Prediction Results**: Premium category with confidence scores
- **Risk Assessment**: Visual indicators for risk levels
- **Profile Summary**: User's input summary with calculated BMI
- **Probability Distribution**: Bar chart of prediction probabilities
- **Model Information**: Details about the trained model

## Customization

### Adding New Models

```python
# In models/model_trainer.py
self.models['New_Model'] = YourModelClass(parameters)
```

### Modifying Features

```python
# In preprocessing/data_preprocessor.py
def engineer_features(self):
    # Add your custom features here
    pass
```

### Updating Streamlit UI

```python
# In streamlit_app/app.py
# Modify the input form or visualization
```

## Usage Examples

### Command Line Usage

```bash
# Run complete pipeline
python main.py

# Run with custom data path
python main.py --data-path path/to/your/data.csv

# Run specific steps
python main.py --skip-eda --skip-preprocessing
```

### Programmatic Usage

```python
from preprocessing.data_preprocessor import InsuranceDataPreprocessor
from models.model_trainer import InsuranceModelTrainer

# Preprocess data
preprocessor = InsuranceDataPreprocessor('data/Indian_Insurance_Data.csv')
summary = preprocessor.run_full_pipeline()

# Train models
trainer = InsuranceModelTrainer()
results = trainer.run_full_training_pipeline()
```

## Troubleshooting

### Common Issues

1. **Model Loading Errors**
   - Ensure all model files exist in the `models/` directory
   - Check if preprocessing pipeline was run successfully

2. **Streamlit App Issues**
   - Verify all dependencies are installed
   - Check if model files are properly saved

3. **Data Loading Issues**
   - Ensure the CSV file exists and is in the correct format
   - Check file permissions

### Dependencies

```bash
# If you encounter import errors, try:
pip install --upgrade -r requirements.txt
```

## 📄 License

This project is for educational purposes. Please ensure compliance with data privacy regulations when using real customer data.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📞 Support

For issues or questions:

1. Check the troubleshooting section
2. Review the code comments
3. Verify all dependencies are installed

---

**Disclaimer**: This is a demonstration project. The predictions should not be used for actual insurance underwriting decisions. Always consult with qualified insurance professionals for real-world applications.
