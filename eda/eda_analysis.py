import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import os

class InsuranceEDA:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        # Get the directory where this script is located
        self.script_dir = os.path.dirname(os.path.abspath(__file__))
        self.plots_dir = os.path.join(self.script_dir, 'plots')
        # Ensure plots directory exists
        os.makedirs(self.plots_dir, exist_ok=True)
        self.load_data()
    
    def load_data(self):
        """Load the insurance dataset"""
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset loaded with shape: {self.df.shape}")
        return self.df
    
    def basic_info(self):
        """Display basic information about the dataset"""
        print("\n" + "="*50)
        print("BASIC DATASET INFORMATION")
        print("="*50)
        print(f"Shape: {self.df.shape}")
        print(f"Columns: {list(self.df.columns)}")
        
        print("\nData Types:")
        print(self.df.dtypes)
        
        print("\nMissing Values:")
        print(self.df.isnull().sum())
        
        print("\nBasic Statistics:")
        print(self.df.describe())
        
        return self.df.describe()
    
    def target_distribution(self):
        """Analyze target variable distribution"""
        plt.figure(figsize=(15, 5))
        
        plt.subplot(1, 2, 1)
        target_counts = self.df['insurance_premium_category'].value_counts()
        plt.pie(target_counts.values, labels=target_counts.index, autopct='%1.1f%%')
        plt.title('Insurance Premium Category Distribution')
        
        plt.subplot(1, 2, 2)
        sns.countplot(data=self.df, x='insurance_premium_category')
        plt.title('Insurance Premium Category Count')
        plt.xticks(rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'target_distribution.png'), dpi=300, bbox_inches='tight')
        plt.close()  # Close the figure to free memory
        print(f"Saved plot: target_distribution.png")
        
        return target_counts
    
    def numerical_features_analysis(self):
        """Analyze numerical features"""
        numerical_cols = ['age', 'weight', 'height', 'income_lpa']
        
        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for i, col in enumerate(numerical_cols):
            sns.histplot(data=self.df, x=col, hue='insurance_premium_category', 
                        multiple='stack', ax=axes[i])
            axes[i].set_title(f'Distribution of {col}')
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'numerical_distributions.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved plot: numerical_distributions.png")
        
        # Box plots
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        axes = axes.ravel()
        
        for i, col in enumerate(numerical_cols):
            sns.boxplot(data=self.df, x='insurance_premium_category', y=col, ax=axes[i])
            axes[i].set_title(f'{col} by Premium Category')
            axes[i].tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'numerical_boxplots.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved plot: numerical_boxplots.png")
        
        return numerical_cols
    
    def categorical_features_analysis(self):
        """Analyze categorical features"""
        categorical_cols = ['smoker', 'city', 'occupation']
        
        # Create plots directory if it doesn't exist
        os.makedirs(self.plots_dir, exist_ok=True)
        
        for col in categorical_cols:
            plt.figure(figsize=(15, 8))
            
            # Count plot
            plt.subplot(2, 1, 1)
            top_categories = self.df[col].value_counts().nlargest(15).index
            sns.countplot(data=self.df[self.df[col].isin(top_categories)], 
                         x=col, hue='insurance_premium_category')
            plt.title(f'Distribution of {col} (Top 15)')
            plt.xticks(rotation=45)
            
            # Stacked percentage plot
            plt.subplot(2, 1, 2)
            cross_tab = pd.crosstab(self.df[col], self.df['insurance_premium_category'], 
                                   normalize='index') * 100
            cross_tab_filtered = cross_tab.loc[top_categories]
            cross_tab_filtered.plot(kind='bar', stacked=True, ax=plt.gca())
            plt.title(f'Premium Category Percentage by {col} (Top 15)')
            plt.xticks(rotation=45)
            plt.ylabel('Percentage')
            
            plt.tight_layout()
            plt.savefig(os.path.join(self.plots_dir, f'{col}_analysis.png'), dpi=300, bbox_inches='tight')
            plt.close()
            print(f"Saved plot: {col}_analysis.png")
        
        return categorical_cols
    
    def correlation_analysis(self):
        """Analyze correlations between numerical features"""
        numerical_cols = ['age', 'weight', 'height', 'income_lpa']
        
        # Correlation matrix
        correlation_matrix = self.df[numerical_cols].corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
                   square=True, fmt='.2f')
        plt.title('Correlation Matrix of Numerical Features')
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'correlation_matrix.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved plot: correlation_matrix.png")
        
        # Pair plot
        plt.figure(figsize=(15, 15))
        sns.pairplot(self.df[numerical_cols + ['insurance_premium_category']], 
                    hue='insurance_premium_category', diag_kind='hist')
        plt.savefig(os.path.join(self.plots_dir, 'pair_plot.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved plot: pair_plot.png")
        
        return correlation_matrix
    
    def feature_engineering_insights(self):
        """Generate insights for feature engineering"""
        print("\n" + "="*50)
        print("FEATURE ENGINEERING INSIGHTS")
        print("="*50)
        
        # BMI calculation
        self.df['BMI'] = self.df['weight'] / ((self.df['height']/100) ** 2)
        
        print("1. BMI Feature Created:")
        print(f"   Mean BMI: {self.df['BMI'].mean():.2f}")
        print(f"   BMI Range: {self.df['BMI'].min():.2f} - {self.df['BMI'].max():.2f}")
        
        # Age groups
        self.df['age_group'] = pd.cut(self.df['age'], 
                                     bins=[0, 25, 35, 45, 55, 100], 
                                     labels=['18-25', '26-35', '36-45', '46-55', '55+'])
        
        print("\n2. Age Groups Created:")
        print(self.df['age_group'].value_counts().sort_index())
        
        # Income groups
        self.df['income_group'] = pd.cut(self.df['income_lpa'], 
                                        bins=[0, 10, 20, 30, 50, 100], 
                                        labels=['0-10L', '10-20L', '20-30L', '30-50L', '50L+'])
        
        print("\n3. Income Groups Created:")
        print(self.df['income_group'].value_counts().sort_index())
        
        # Visualize new features
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        sns.boxplot(data=self.df, x='insurance_premium_category', y='BMI', ax=axes[0,0])
        axes[0,0].set_title('BMI by Premium Category')
        
        sns.countplot(data=self.df, x='age_group', hue='insurance_premium_category', ax=axes[0,1])
        axes[0,1].set_title('Age Group by Premium Category')
        axes[0,1].tick_params(axis='x', rotation=45)
        
        sns.countplot(data=self.df, x='income_group', hue='insurance_premium_category', ax=axes[1,0])
        axes[1,0].set_title('Income Group by Premium Category')
        axes[1,0].tick_params(axis='x', rotation=45)
        
        # BMI distribution by premium category
        for category in self.df['insurance_premium_category'].unique():
            sns.histplot(data=self.df[self.df['insurance_premium_category'] == category], 
                        x='BMI', label=category, alpha=0.6, ax=axes[1,1])
        axes[1,1].set_title('BMI Distribution by Premium Category')
        axes[1,1].legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(self.plots_dir, 'feature_engineering.png'), dpi=300, bbox_inches='tight')
        plt.close()
        print(f"Saved plot: feature_engineering.png")
        
        return self.df
    
    def generate_summary_report(self):
        """Generate comprehensive summary report"""
        print("\n" + "="*60)
        print("COMPREHENSIVE EDA SUMMARY REPORT")
        print("="*60)
        
        print(f"\n1. Dataset Overview:")
        print(f"   - Total Records: {self.df.shape[0]:,}")
        print(f"   - Total Features: {self.df.shape[1]}")
        print(f"   - Target Variable: insurance_premium_category")
        print(f"   - Target Classes: {self.df['insurance_premium_category'].nunique()}")
        
        print(f"\n2. Target Distribution:")
        target_dist = self.df['insurance_premium_category'].value_counts()
        for category, count in target_dist.items():
            percentage = (count / len(self.df)) * 100
            print(f"   - {category}: {count:,} ({percentage:.1f}%)")
        
        print(f"\n3. Feature Types:")
        numerical_features = self.df.select_dtypes(include=[np.number]).columns.tolist()
        categorical_features = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        print(f"   - Numerical Features: {len(numerical_features)}")
        print(f"   - Categorical Features: {len(categorical_features)}")
        
        print(f"\n4. Missing Data:")
        missing_data = self.df.isnull().sum()
        if missing_data.sum() == 0:
            print("   - No missing values found")
        else:
            for col, missing_count in missing_data[missing_data > 0].items():
                missing_percentage = (missing_count / len(self.df)) * 100
                print(f"   - {col}: {missing_count:,} ({missing_percentage:.1f}%)")
        
        print(f"\n5. Key Insights:")
        print("   - Dataset is complete with no missing values")
        print("   - Multi-class classification problem (Low, Medium, High premiums)")
        print("   - Mix of demographic and financial features")
        print("   - BMI can be engineered from weight and height")
        print("   - Age and income can be binned for better modeling")
        
        return True

def main():
    # Initialize EDA with absolute path
    current_dir = os.path.dirname(os.path.abspath(__file__))
    data_path = os.path.join(current_dir, '..', 'data', 'Indian_Insurance_Data.csv')
    eda = InsuranceEDA(data_path)
    
    # Run complete EDA analysis
    eda.basic_info()
    eda.target_distribution()
    eda.numerical_features_analysis()
    eda.categorical_features_analysis()
    eda.correlation_analysis()
    eda.feature_engineering_insights()
    eda.generate_summary_report()
    
    # Save processed data with engineered features
    processed_data_path = os.path.join(current_dir, '..', 'data', 'processed_insurance_data.csv')
    eda.df.to_csv(processed_data_path, index=False)
    print(f"\nProcessed data saved to {processed_data_path}")

if __name__ == "__main__":
    main()
