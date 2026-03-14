#!/usr/bin/env python3
"""
Main runner for comprehensive data analysis
"""

import os
import sys
from pathlib import Path

# Add project root to Python path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

def main():
    """Run complete data analysis pipeline"""
    print("🔍 INSURANCE PREMIUM - COMPREHENSIVE DATA ANALYSIS")
    print("=" * 60)
    
    # Check if data file exists
    data_path = project_root / 'data' / 'Indian_Insurance_Data.csv'
    if not data_path.exists():
        print(f"❌ Data file not found: {data_path}")
        return False
    
    print(f"📁 Data file: {data_path}")
    print(f"📁 Output directory: {Path(__file__).parent}")
    
    try:
        # Import and run analysis
        from comprehensive_analysis import InsuranceDataAnalyzer
        
        # Initialize analyzer
        analyzer = InsuranceDataAnalyzer(str(data_path))
        
        # Run complete analysis
        results = analyzer.run_complete_analysis()
        
        print("\n" + "="*60)
        print("📊 ANALYSIS SUMMARY")
        print("="*60)
        print(f"✅ Univariate Analysis: Completed")
        print(f"✅ Bivariate Analysis: Completed")
        print(f"✅ Correlation Analysis: Completed")
        print(f"✅ Visualizations: {len(results['plots'])} plots created")
        print(f"✅ Text Report: data_analysis/comprehensive_analysis_report.txt")
        
        # Ask if user wants PDF
        print("\n" + "="*60)
        print("📄 PDF REPORT GENERATION")
        print("="*60)
        print("Do you want to generate PDF report? (y/n)")
        
        choice = input().strip().lower()
        if choice in ['y', 'yes']:
            print("📄 Generating PDF report...")
            from pdf_report_generator import PDFReportGenerator
            pdf_generator = PDFReportGenerator(results)
            pdf_path = pdf_generator.create_pdf_report()
            print(f"✅ PDF Report: {pdf_path}")
        else:
            print("📋 Text report available at: data_analysis/comprehensive_analysis_report.txt")
            print("📈 Plots available at: data_analysis/plots/")
        
        print("\n🎉 ANALYSIS COMPLETE!")
        return True
        
    except ImportError as e:
        print(f"❌ Import error: {e}")
        print("Make sure all required packages are installed:")
        print("- pandas, numpy, matplotlib, seaborn, scipy")
        return False
    except Exception as e:
        print(f"❌ Analysis error: {e}")
        import traceback
        traceback.print_exc()
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)
