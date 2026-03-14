import pandas as pd
import numpy as np

# Load data
df = pd.read_csv('data/Indian_Insurance_Data.csv')

print("=== INCOME vs INSURANCE PREMIUM ANALYSIS ===")
print()

# Basic income stats by premium category
print("Income Statistics by Premium Category:")
print(df.groupby('insurance_premium_category')['income_lpa'].describe())
print()

# Average income for each premium category
avg_income = df.groupby('insurance_premium_category')['income_lpa'].mean()
print("Average Income by Premium:")
for premium, income in avg_income.items():
    print(f"  {premium}: {income:.2f} LPA")

# Convert premium to numeric for correlation
premium_map = {'Low': 1, 'Medium': 2, 'High': 3}
df['premium_num'] = df['insurance_premium_category'].map(premium_map)

# Calculate correlation
correlation = df['income_lpa'].corr(df['premium_num'])
print(f"\nCorrelation coefficient: {correlation:.4f}")

# Interpretation
print("\n=== INTERPRETATION ===")
if abs(correlation) < 0.1:
    print("Income has NEGLIGIBLE correlation with insurance premium")
elif abs(correlation) < 0.3:
    print("Income has WEAK correlation with insurance premium")
elif abs(correlation) < 0.5:
    print("Income has MODERATE correlation with insurance premium")
else:
    print("Income has STRONG correlation with insurance premium")

print(f"Direction: {'Positive' if correlation > 0 else 'Negative'}")
print("Higher income → Higher premium category" if correlation > 0 else "Higher income → Lower premium category")
