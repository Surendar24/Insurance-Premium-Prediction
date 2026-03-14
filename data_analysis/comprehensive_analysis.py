#!/usr/bin/env python3
"""
Comprehensive Data Analysis for Insurance Premium Prediction
Generates complete analysis with PDF report
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
warnings.filterwarnings('ignore')

# Set matplotlib backend for non-interactive use
plt.style.use('default')
plt.rcParams['figure.max_open_warning'] = 0

class InsuranceDataAnalyzer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        self.numerical_features = ['age', 'weight', 'height', 'income_lpa']
        self.categorical_features = ['smoker', 'city', 'occupation']
        self.target_feature = 'insurance_premium_category'
        
    def load_data(self):
        """Load the dataset"""
        self.df = pd.read_csv(self.data_path)
        print(f"Dataset loaded: {self.df.shape}")
        return self.df
    
    def univariate_analysis(self):
        """Perform univariate analysis on all features"""
        print("\n" + "="*60)
        print("UNIVARIATE ANALYSIS")
        print("="*60)
        
        results = {}
        
        # Numerical features analysis
        for feature in self.numerical_features:
            print(f"\n--- {feature.upper()} ---")
            data = self.df[feature]
            
            stats = {
                'count': len(data),
                'mean': data.mean(),
                'median': data.median(),
                'std': data.std(),
                'min': data.min(),
                'max': data.max(),
                'q25': data.quantile(0.25),
                'q75': data.quantile(0.75),
                'skewness': stats.skew(data),
                'kurtosis': stats.kurtosis(data)
            }
            
            for key, value in stats.items():
                print(f"{key}: {value:.4f}")
            
            results[feature] = stats
        
        # Categorical features analysis
        for feature in self.categorical_features + [self.target_feature]:
            print(f"\n--- {feature.upper()} ---")
            data = self.df[feature]
            value_counts = data.value_counts()
            
            print(f"Unique values: {len(value_counts)}")
            print("Value counts:")
            for category, count in value_counts.head(10).items():
                print(f"  {category}: {count} ({count/len(data)*100:.1f}%)")
            
            results[feature] = {
                'unique_count': len(value_counts),
                'value_counts': value_counts.to_dict()
            }
        
        return results
    
    def bivariate_analysis(self):
        """Perform bivariate analysis between features and target"""
        print("\n" + "="*60)
        print("BIVARIATE ANALYSIS")
        print("="*60)
        
        results = {}
        
        # Numerical vs Target
        for feature in self.numerical_features:
            print(f"\n--- {feature.upper()} vs {self.target_feature.upper()} ---")
            
            # Group by target
            grouped = self.df.groupby(self.target_feature)[feature].describe()
            print(grouped)
            
            # ANOVA test
            groups = [self.df[self.df[self.target_feature] == cat][feature] 
                     for cat in self.df[self.target_feature].unique()]
            f_stat, p_value = stats.f_oneway(*groups)
            
            print(f"ANOVA F-statistic: {f_stat:.4f}")
            print(f"P-value: {p_value:.6f}")
            print(f"Significant: {'Yes' if p_value < 0.05 else 'No'}")
            
            results[f"{feature}_vs_target"] = {
                'grouped_stats': grouped.to_dict(),
                'anova_f': f_stat,
                'anova_p': p_value,
                'significant': p_value < 0.05
            }
        
        # Categorical vs Target
        for feature in self.categorical_features:
            print(f"\n--- {feature.upper()} vs {self.target_feature.upper()} ---")
            
            # Cross-tabulation
            crosstab = pd.crosstab(self.df[feature], self.df[self.target_feature])
            print("Cross-tabulation:")
            print(crosstab)
            
            # Chi-square test
            chi2, p_value, dof, expected = stats.chi2_contingency(crosstab)
            
            print(f"Chi-square statistic: {chi2:.4f}")
            print(f"P-value: {p_value:.6f}")
            print(f"Significant: {'Yes' if p_value < 0.05 else 'No'}")
            
            results[f"{feature}_vs_target"] = {
                'crosstab': crosstab.to_dict(),
                'chi2': chi2,
                'p_value': p_value,
                'significant': p_value < 0.05
            }
        
        return results
    
    def correlation_analysis(self):
        """Perform correlation analysis"""
        print("\n" + "="*60)
        print("CORRELATION ANALYSIS")
        print("="*60)
        
        # Create correlation matrix for numerical features
        numerical_df = self.df[self.numerical_features]
        corr_matrix = numerical_df.corr()
        
        print("Numerical Features Correlation Matrix:")
        print(corr_matrix.round(4))
        
        # Target correlation (convert to numeric)
        target_map = {'Low': 1, 'Medium': 2, 'High': 3}
        df_with_target = self.df.copy()
        df_with_target['target_numeric'] = df_with_target[self.target_feature].map(target_map)
        
        target_corr = {}
        for feature in self.numerical_features:
            corr = df_with_target[feature].corr(df_with_target['target_numeric'])
            target_corr[feature] = corr
            print(f"{feature} vs target: {corr:.4f}")
        
        return {
            'numerical_correlation': corr_matrix.to_dict(),
            'target_correlation': target_corr
        }
    
    def create_visualizations(self):
        """Create all visualization plots"""
        print("\n" + "="*60)
        print("CREATING VISUALIZATIONS")
        print("="*60)
        
        plots_dir = "data_analysis/plots"
        import os
        os.makedirs(plots_dir, exist_ok=True)
        
        plots_created = []
        
        # 1. Target distribution
        plt.figure(figsize=(12, 8))
        self.df[self.target_feature].value_counts().plot(kind='bar')
        plt.title('Target Distribution')
        plt.xlabel('Premium Category')
        plt.ylabel('Count')
        plt.xticks(rotation=45)
        plt.tight_layout()
        plot_path = f"{plots_dir}/target_distribution.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        plots_created.append(plot_path)
        
        # 2. Numerical features distributions
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, feature in enumerate(self.numerical_features):
            if i < len(axes):
                self.df[feature].hist(bins=30, ax=axes[i])
                axes[i].set_title(f'{feature} Distribution')
                axes[i].set_xlabel(feature)
                axes[i].set_ylabel('Frequency')
        
        plt.tight_layout()
        plot_path = f"{plots_dir}/numerical_distributions.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        plots_created.append(plot_path)
        
        # 3. Numerical features box plots by target
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        axes = axes.ravel()
        
        for i, feature in enumerate(self.numerical_features):
            if i < len(axes):
                self.df.boxplot(column=feature, by=self.target_feature, ax=axes[i])
                axes[i].set_title(f'{feature} by Premium Category')
        
        plt.tight_layout()
        plot_path = f"{plots_dir}/numerical_boxplots.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        plots_created.append(plot_path)
        
        # 4. Correlation heatmap
        numerical_df = self.df[self.numerical_features]
        corr_matrix = numerical_df.corr()
        
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr_matrix, annot=True, cmap='coolwarm', center=0, 
                   square=True, fmt='.3f')
        plt.title('Numerical Features Correlation Heatmap')
        plt.tight_layout()
        plot_path = f"{plots_dir}/correlation_heatmap.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        plots_created.append(plot_path)
        
        # 5. Income vs Premium scatter plot
        target_map = {'Low': 1, 'Medium': 2, 'High': 3}
        df_with_target = self.df.copy()
        df_with_target['target_numeric'] = df_with_target[self.target_feature].map(target_map)
        
        plt.figure(figsize=(12, 8))
        plt.scatter(df_with_target['income_lpa'], df_with_target['target_numeric'], 
                   alpha=0.6, s=30)
        plt.xlabel('Income (LPA)')
        plt.ylabel('Premium Category')
        plt.title('Income vs Insurance Premium Category')
        plt.yticks([1, 2, 3], ['Low', 'Medium', 'High'])
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plot_path = f"{plots_dir}/income_vs_premium.png"
        plt.savefig(plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        plots_created.append(plot_path)
        
        print(f"Created {len(plots_created)} visualization plots")
        return plots_created
    
    def generate_summary_report(self, univariate_results, bivariate_results, correlation_results):
        """Generate comprehensive summary report"""
        print("\n" + "="*60)
        print("GENERATING SUMMARY REPORT")
        print("="*60)
        
        report = []
        report.append("# INSURANCE PREMIUM DATASET - COMPREHENSIVE ANALYSIS REPORT")
        report.append("=" * 60)
        report.append("")
        
        # Dataset Overview
        report.append("## 1. DATASET OVERVIEW")
        report.append(f"- **Total Samples**: {len(self.df):,}")
        report.append(f"- **Features**: {len(self.df.columns)}")
        report.append(f"- **Numerical Features**: {len(self.numerical_features)}")
        report.append(f"- **Categorical Features**: {len(self.categorical_features)}")
        report.append(f"- **Target Variable**: {self.target_feature}")
        report.append("")
        
        # Key Findings
        report.append("## 2. KEY FINDINGS")
        
        # Income-Premium relationship
        target_corr = correlation_results['target_correlation']['income_lpa']
        report.append(f"### Income vs Premium Correlation: {target_corr:.4f}")
        if abs(target_corr) < 0.1:
            strength = "negligible"
        elif abs(target_corr) < 0.3:
            strength = "weak"
        elif abs(target_corr) < 0.5:
            strength = "moderate"
        else:
            strength = "strong"
        
        report.append(f"- **Correlation Strength**: {strength}")
        report.append(f"- **Direction**: {'positive' if target_corr > 0 else 'negative'}")
        report.append("")
        
        # Most significant features
        significant_features = []
        for key, result in bivariate_results.items():
            if result.get('significant', False):
                feature_name = key.split('_vs_target')[0]
                significant_features.append(feature_name)
        
        report.append(f"### Statistically Significant Features: {len(significant_features)}")
        for feature in significant_features:
            report.append(f"- {feature}")
        report.append("")
        
        # Feature importance summary
        report.append("## 3. FEATURE IMPORTANCE SUMMARY")
        report.append("Based on statistical tests and correlation analysis:")
        
        # Rank features by correlation with target
        target_correlations = correlation_results['target_correlation']
        ranked_features = sorted(target_correlations.items(), key=lambda x: abs(x[1]), reverse=True)
        
        report.append("### Feature Ranking (by absolute correlation):")
        for i, (feature, corr) in enumerate(ranked_features, 1):
            report.append(f"{i}. {feature}: {corr:.4f}")
        report.append("")
        
        # Business Insights
        report.append("## 4. BUSINESS INSIGHTS")
        report.append("### Income-Premium Relationship:")
        if target_corr > 0.3:
            report.append("- Higher income strongly correlates with higher premium categories")
            report.append("- Suggests premium pricing based on affordability")
        elif target_corr > 0.1:
            report.append("- Income moderately influences premium categories")
            report.append("- Other factors also play important roles")
        else:
            report.append("- Income has minimal impact on premium categories")
            report.append("- Risk factors may be more important")
        
        report.append("")
        report.append("### Risk Factors:")
        
        # Check smoking impact
        smoking_result = bivariate_results.get('smoker_vs_target', {})
        if smoking_result.get('significant', False):
            report.append("- Smoking status significantly impacts premium categories")
        else:
            report.append("- Smoking status does not significantly impact premiums")
        
        report.append("")
        report.append("## 5. RECOMMENDATIONS")
        report.append("### For Model Development:")
        report.append("- Include engineered features (BMI, income ratios)")
        report.append("- Use appropriate encoding for categorical variables")
        report.append("- Consider feature scaling for numerical variables")
        report.append("")
        
        report.append("### For Business Strategy:")
        if target_corr > 0.3:
            report.append("- Develop tiered products based on income segments")
            report.append("- Create premium plans for different income levels")
        else:
            report.append("- Focus on risk-based pricing rather than income")
        
        return "\n".join(report)
    
    def run_complete_analysis(self):
        """Run complete analysis pipeline"""
        print("🔍 STARTING COMPREHENSIVE DATA ANALYSIS")
        print("=" * 60)
        
        # Load data
        self.load_data()
        
        # Run all analyses
        univariate_results = self.univariate_analysis()
        bivariate_results = self.bivariate_analysis()
        correlation_results = self.correlation_analysis()
        plots_created = self.create_visualizations()
        
        # Generate report
        report = self.generate_summary_report(univariate_results, bivariate_results, correlation_results)
        
        # Save report
        report_path = "data_analysis/comprehensive_analysis_report.txt"
        with open(report_path, 'w') as f:
            f.write(report)
        
        print(f"\n✅ Analysis Complete!")
        print(f"📊 Report saved: {report_path}")
        print(f"📈 Plots created: {len(plots_created)}")
        
        return {
            'univariate': univariate_results,
            'bivariate': bivariate_results,
            'correlation': correlation_results,
            'plots': plots_created,
            'report': report
        }

def main():
    """Main function to run analysis"""
    # Initialize analyzer
    data_path = "../data/Indian_Insurance_Data.csv"
    analyzer = InsuranceDataAnalyzer(data_path)
    
    # Run complete analysis
    results = analyzer.run_complete_analysis()
    
    print("\n🎉 COMPREHENSIVE ANALYSIS COMPLETED!")
    print("Check data_analysis/ folder for:")
    print("- comprehensive_analysis_report.txt")
    print("- plots/ folder with all visualizations")

if __name__ == "__main__":
    main()
