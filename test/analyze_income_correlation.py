#!/usr/bin/env python3
"""
Analyze correlation between income and insurance premium
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import sys

# Add project root to Python path
project_root = Path(__file__).parent
sys.path.append(str(project_root))

def analyze_income_correlation():
    print("🔍 Analyzing Income vs Insurance Premium Correlation...")
    
    # Load data
    data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
    df = pd.read_csv(data_path)
    
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    # Basic statistics
    print("\n" + "="*50)
    print("INCOME STATISTICS")
    print("="*50)
    print(f"Mean Income: {df['income_lpa'].mean():.2f} LPA")
    print(f"Median Income: {df['income_lpa'].median():.2f} LPA")
    print(f"Min Income: {df['income_lpa'].min():.2f} LPA")
    print(f"Max Income: {df['income_lpa'].max():.2f} LPA")
    print(f"Std Dev: {df['income_lpa'].std():.2f} LPA")
    
    print("\n" + "="*50)
    print("PREMIUM DISTRIBUTION")
    print("="*50)
    premium_counts = df['insurance_premium_category'].value_counts()
    for category, count in premium_counts.items():
        print(f"{category}: {count} ({count/len(df)*100:.1f}%)")
    
    # Income by premium category
    print("\n" + "="*50)
    print("INCOME BY PREMIUM CATEGORY")
    print("="*50)
    income_by_premium = df.groupby('insurance_premium_category')['income_lpa'].agg(['mean', 'median', 'std', 'count'])
    print(income_by_premium)
    
    # Statistical test - ANOVA
    from scipy import stats
    groups = [df[df['insurance_premium_category'] == cat]['income_lpa'] 
             for cat in df['insurance_premium_category'].unique()]
    f_stat, p_value = stats.f_oneway(*groups)
    
    print("\n" + "="*50)
    print("STATISTICAL TEST (ANOVA)")
    print("="*50)
    print(f"F-statistic: {f_stat:.4f}")
    print(f"P-value: {p_value:.10f}")
    print(f"Significance: {'Yes' if p_value < 0.05 else 'No'} (α=0.05)")
    
    # Correlation analysis (convert categories to numbers)
    print("\n" + "="*50)
    print("CORRELATION ANALYSIS")
    print("="*50)
    
    # Create ordinal encoding for premium categories
    premium_mapping = {'Low': 1, 'Medium': 2, 'High': 3}
    df['premium_numeric'] = df['insurance_premium_category'].map(premium_mapping)
    
    # Calculate correlation
    correlation = df['income_lpa'].corr(df['premium_numeric'])
    print(f"Pearson Correlation: {correlation:.4f}")
    
    # Interpretation
    print("\n" + "="*50)
    print("CORRELATION INTERPRETATION")
    print("="*50)
    
    abs_corr = abs(correlation)
    if abs_corr < 0.1:
        strength = "negligible"
    elif abs_corr < 0.3:
        strength = "weak"
    elif abs_corr < 0.5:
        strength = "moderate"
    elif abs_corr < 0.7:
        strength = "strong"
    else:
        strength = "very strong"
    
    print(f"Correlation Strength: {strength}")
    print(f"Direction: {'positive' if correlation > 0 else 'negative'}")
    
    if correlation > 0.3:
        print("\n✅ CONCLUSION: Income has a MODERATE to STRONG correlation with insurance premium!")
        print("   Higher income generally leads to higher premium categories.")
    elif correlation > 0.1:
        print("\n📊 CONCLUSION: Income has a WEAK correlation with insurance premium!")
        print("   There is some relationship, but other factors are more important.")
    else:
        print("\n❌ CONCLUSION: Income has negligible correlation with insurance premium!")
        print("   Other factors like age, health status, or smoking are more important.")
    
    # Create visualization
    plt.style.use('default')
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Box plot
    sns.boxplot(data=df, x='insurance_premium_category', y='income_lpa', ax=ax1)
    ax1.set_title('Income Distribution by Premium Category')
    ax1.set_xlabel('Premium Category')
    ax1.set_ylabel('Income (LPA)')
    ax1.tick_params(axis='x', rotation=45)
    
    # Scatter plot with jitter
    jitter = np.random.normal(0, 0.1, size=len(df))
    ax2.scatter(df['income_lpa'], df['premium_numeric'] + jitter, alpha=0.6, s=20)
    ax2.set_xlabel('Income (LPA)')
    ax2.set_ylabel('Premium Category')
    ax2.set_title('Income vs Premium Category')
    ax2.set_yticks([1, 2, 3])
    ax2.set_yticklabels(['Low', 'Medium', 'High'])
    
    plt.tight_layout()
    
    # Save plot
    plots_dir = project_root / 'eda' / 'plots'
    plots_dir.mkdir(exist_ok=True)
    plt.savefig(plots_dir / 'income_premium_correlation.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print(f"\n📊 Visualization saved to: {plots_dir / 'income_premium_correlation.png'}")
    
    return correlation, p_value

if __name__ == "__main__":
    correlation, p_value = analyze_income_correlation()
