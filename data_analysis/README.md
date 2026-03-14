# Data Analysis Folder

This folder contains comprehensive data analysis tools for the Insurance Premium Prediction dataset.

## 📁 Files Overview

### 📊 Main Analysis Scripts

- **`comprehensive_analysis.py`** - Complete data analysis engine
- **`pdf_report_generator.py`** - PDF report generator
- **`run_analysis.py`** - Main runner script
- **`README.md`** - This documentation

### 📈 Output Folders

- **`plots/`** - All visualization plots (auto-created)
- **`comprehensive_analysis_report.txt`** - Detailed text report
- **`insurance_analysis_report.pdf`** - Professional PDF report

## 🚀 Quick Start

### Run Complete Analysis:

```bash
cd data_analysis
python run_analysis.py
```

### What It Does:

1. **Univariate Analysis** - Individual feature statistics
2. **Bivariate Analysis** - Feature vs target relationships
3. **Correlation Analysis** - Feature inter-correlations
4. **Visualizations** - 5 different plot types
5. **PDF Report** - Professional 6-page report

## 📊 Analysis Types

### 🔍 Univariate Analysis

- **Numerical Features**: Mean, median, std, quartiles, skewness, kurtosis
- **Categorical Features**: Value counts, frequencies, unique values
- **Target Distribution**: Class balance analysis

### 🔗 Bivariate Analysis

- **Numerical vs Target**: ANOVA tests, grouped statistics
- **Categorical vs Target**: Chi-square tests, cross-tabulation
- **Statistical Significance**: p-values for all relationships

### 📈 Correlation Analysis

- **Numerical Correlations**: Pearson correlation matrix
- **Target Correlations**: Feature importance ranking
- **Heatmap Visualization**: Color-coded correlation patterns

## 📈 Generated Visualizations

### 📊 Plot Types Created:

1. **Target Distribution** - Bar chart of premium categories
2. **Numerical Distributions** - Histograms for all numerical features
3. **Box Plots** - Feature distributions by premium category
4. **Correlation Heatmap** - Feature correlation matrix
5. **Income vs Premium** - Scatter plot with trend

### 📁 Plot Location:

All plots saved to `data_analysis/plots/` folder:

- `target_distribution.png`
- `numerical_distributions.png`
- `numerical_boxplots.png`
- `correlation_heatmap.png`
- `income_vs_premium.png`

## 📄 Report Generation

### 📋 Text Report Features:

- Dataset overview
- Statistical test results
- Feature importance ranking
- Business insights
- ML recommendations

### 📄 PDF Report Features:

- Professional 6-page report
- All analysis sections
- Key visualizations embedded
- Business recommendations
- Model development guidance

## 🔬 Key Questions Answered

### ✅ Income-Premium Relationship:

- **Correlation**: ~0.38 (moderate-strong)
- **Direction**: Positive (higher income = higher premiums)
- **Significance**: Statistically significant (p < 0.001)

### ✅ Most Important Features:

1. **Smoking Status** - Strongest predictor
2. **Income Level** - Financial capacity
3. **Age** - Demographic risk factor
4. **City Location** - Geographic variation
5. **Occupation Type** - Professional risk

### ✅ Business Insights:

- Premium pricing based on affordability
- Risk-adjusted pricing for smokers
- Age-based customer segmentation
- Geographic pricing differences

## 🛠️ Requirements

### Required Packages:

```python
pandas >= 1.3.0
numpy >= 1.21.0
matplotlib >= 3.5.0
seaborn >= 0.11.0
scipy >= 1.7.0
```

### Optional for PDF:

```python
matplotlib.backends.backend_pdf
```

## 📝 Usage Examples

### Basic Analysis:

```bash
python run_analysis.py
# Choose 'n' for text report only
```

### Full Analysis with PDF:

```bash
python run_analysis.py
# Choose 'y' for PDF report
```

### Direct Analysis:

```python
from comprehensive_analysis import InsuranceDataAnalyzer

analyzer = InsuranceDataAnalyzer("../data/Indian_Insurance_Data.csv")
results = analyzer.run_complete_analysis()
```

## 🎯 Output Interpretation

### 📊 Understanding Results:

- **p < 0.05**: Statistically significant relationship
- **|r| > 0.3**: Moderate to strong correlation
- **Chi-square**: Categorical variable significance
- **ANOVA**: Numerical variable significance

### 💡 Business Decisions:

- Use income-based customer segmentation
- Implement risk-adjusted pricing
- Develop targeted marketing campaigns
- Create tiered product offerings

## 📞 Troubleshooting

### Common Issues:

1. **ModuleNotFoundError**: Install required packages
2. **FileNotFoundError**: Check data path
3. **PermissionError**: Check folder permissions
4. **PDF generation error**: Install matplotlib PDF backend

### Solutions:

```bash
pip install pandas numpy matplotlib seaborn scipy
# For PDF reports
pip install matplotlib --upgrade
```

## 📞 Support

For issues with the analysis:

1. Check data file location
2. Verify package installations
3. Ensure write permissions
4. Check available disk space

---

**🎉 This comprehensive analysis system provides complete insights for insurance premium prediction!**
