"""
PART 1: Hospital Length of Stay Dataset Exploration & Preprocessing

This script performs comprehensive exploratory data analysis on the 
Hospital Length of Stay dataset from Kaggle.

Objectives:
- Load and inspect the dataset
- Clean missing/invalid values
- Analyze length-of-stay distributions
- Generate summary statistics and visualizations
- Prepare data for synthetic patient generation

Author: Smart Hospital Bed Allocation System
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Import utility functions
import sys
sys.path.append('.')
from utils import (
    setup_directories, 
    load_los_data, 
    plot_distribution, 
    generate_summary_stats,
    print_section_header,
    save_dataframe
)

# Set visualization style
sns.set_style("whitegrid")
sns.set_palette("husl")


def explore_dataset_structure(df):
    """
    Explore basic dataset structure and information
    """
    print_section_header("DATASET STRUCTURE")
    
    print("Dataset Shape:", df.shape)
    print(f"\nRows: {df.shape[0]:,}")
    print(f"Columns: {df.shape[1]}")
    
    print("\n" + "-"*80)
    print("Column Information:")
    print("-"*80)
    print(df.info())
    
    print("\n" + "-"*80)
    print("First 5 Rows:")
    print("-"*80)
    print(df.head())
    
    print("\n" + "-"*80)
    print("Data Types:")
    print("-"*80)
    print(df.dtypes)


def analyze_missing_values(df):
    """
    Analyze and visualize missing values in the dataset
    """
    print_section_header("MISSING VALUE ANALYSIS")
    
    missing_counts = df.isnull().sum()
    missing_pct = (missing_counts / len(df) * 100).round(2)
    
    missing_df = pd.DataFrame({
        'Column': missing_counts.index,
        'Missing_Count': missing_counts.values,
        'Missing_Percentage': missing_pct.values
    })
    
    missing_df = missing_df[missing_df['Missing_Count'] > 0].sort_values('Missing_Count', ascending=False)
    
    if len(missing_df) > 0:
        print("Columns with Missing Values:")
        print(missing_df.to_string(index=False))
        
        # Visualization
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(missing_df['Column'], missing_df['Missing_Percentage'], color='coral')
        ax.set_xlabel('Missing Percentage (%)', fontsize=12)
        ax.set_title('Missing Values by Column', fontsize=14, fontweight='bold')
        ax.grid(axis='x', alpha=0.3)
        plt.tight_layout()
        plt.savefig('outputs/plots/missing_values.png', dpi=300, bbox_inches='tight')
        plt.show()
        print("\n✅ Missing values plot saved to outputs/plots/missing_values.png")
    else:
        print("✅ No missing values found in the dataset!")
    
    return missing_df


def clean_dataset(df):
    """
    Clean the dataset by handling missing values and invalid entries
    
    Assumptions:
    - If 'lengthofstay' column has missing values, we'll drop those rows
    - If other columns have missing values, we'll handle based on data type
    - Remove any duplicate records
    - Remove any negative or zero length of stay values
    """
    print_section_header("DATA CLEANING")
    
    original_rows = len(df)
    print(f"Original number of rows: {original_rows:,}")
    
    # Create a copy to avoid modifying original
    df_clean = df.copy()
    
    # Identify the length of stay column (may vary in dataset)
    los_columns = [col for col in df_clean.columns if 'stay' in col.lower() or 'los' in col.lower()]
    
    if los_columns:
        los_col = los_columns[0]
        print(f"\n📊 Length of Stay column identified: '{los_col}'")
        
        # Remove rows with missing LOS
        before_drop = len(df_clean)
        df_clean = df_clean.dropna(subset=[los_col])
        dropped_los = before_drop - len(df_clean)
        print(f"   Dropped {dropped_los} rows with missing LOS")
        
        # Remove negative or zero LOS values
        before_filter = len(df_clean)
        df_clean = df_clean[df_clean[los_col] > 0]
        dropped_invalid = before_filter - len(df_clean)
        print(f"   Dropped {dropped_invalid} rows with invalid LOS (≤ 0)")
        
        # Remove outliers (optional - keeping LOS up to 99th percentile)
        upper_bound = df_clean[los_col].quantile(0.99)
        before_outlier = len(df_clean)
        df_clean = df_clean[df_clean[los_col] <= upper_bound]
        dropped_outliers = before_outlier - len(df_clean)
        print(f"   Dropped {dropped_outliers} outlier rows (LOS > {upper_bound:.1f} days)")
    
    # Remove duplicates
    before_dup = len(df_clean)
    df_clean = df_clean.drop_duplicates()
    dropped_dup = before_dup - len(df_clean)
    print(f"\n🔄 Dropped {dropped_dup} duplicate rows")
    
    # Fill missing values in categorical columns with 'Unknown'
    categorical_cols = df_clean.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        missing_count = df_clean[col].isnull().sum()
        if missing_count > 0:
            df_clean[col].fillna('Unknown', inplace=True)
            print(f"   Filled {missing_count} missing values in '{col}' with 'Unknown'")
    
    # Fill missing values in numeric columns with median
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        missing_count = df_clean[col].isnull().sum()
        if missing_count > 0:
            median_val = df_clean[col].median()
            df_clean[col].fillna(median_val, inplace=True)
            print(f"   Filled {missing_count} missing values in '{col}' with median ({median_val:.2f})")
    
    final_rows = len(df_clean)
    total_removed = original_rows - final_rows
    removal_pct = (total_removed / original_rows * 100)
    
    print(f"\n✅ Final number of rows: {final_rows:,}")
    print(f"   Total removed: {total_removed:,} ({removal_pct:.2f}%)")
    print(f"   Data retained: {(100 - removal_pct):.2f}%")
    
    return df_clean


def analyze_los_distribution(df):
    """
    Comprehensive analysis of Length of Stay distribution
    """
    print_section_header("LENGTH OF STAY DISTRIBUTION ANALYSIS")
    
    # Identify LOS column
    los_columns = [col for col in df.columns if 'stay' in col.lower() or 'los' in col.lower()]
    
    if not los_columns:
        print("❌ No LOS column found in dataset")
        return
    
    los_col = los_columns[0]
    los_data = df[los_col]
    
    # Summary statistics
    print("Summary Statistics:")
    print("-" * 80)
    stats = {
        'Count': len(los_data),
        'Mean': los_data.mean(),
        'Median': los_data.median(),
        'Mode': los_data.mode()[0] if len(los_data.mode()) > 0 else np.nan,
        'Std Dev': los_data.std(),
        'Min': los_data.min(),
        'Q1 (25%)': los_data.quantile(0.25),
        'Q2 (50%)': los_data.quantile(0.50),
        'Q3 (75%)': los_data.quantile(0.75),
        'Q95 (95%)': los_data.quantile(0.95),
        'Max': los_data.max()
    }
    
    for key, value in stats.items():
        print(f"{key:.<20} {value:>15.2f}")
    
    # Distribution by categories
    print("\n" + "-" * 80)
    print("Distribution by Stay Duration:")
    print("-" * 80)
    
    bins = [0, 1, 3, 7, 14, 30, float('inf')]
    labels = ['< 1 day', '1-3 days', '4-7 days', '8-14 days', '15-30 days', '> 30 days']
    
    df['LOS_Category'] = pd.cut(los_data, bins=bins, labels=labels, include_lowest=True)
    category_dist = df['LOS_Category'].value_counts().sort_index()
    category_pct = (category_dist / len(df) * 100).round(2)
    
    category_df = pd.DataFrame({
        'Category': category_dist.index,
        'Count': category_dist.values,
        'Percentage': category_pct.values
    })
    
    print(category_df.to_string(index=False))
    
    # Visualizations
    create_los_visualizations(los_data, los_col, category_dist)
    
    return los_data, stats


def create_los_visualizations(los_data, los_col, category_dist):
    """
    Create comprehensive visualizations for LOS analysis
    """
    print("\n📊 Generating visualizations...")
    
    # Create a figure with multiple subplots
    fig = plt.figure(figsize=(16, 10))
    
    # 1. Histogram with KDE
    ax1 = plt.subplot(2, 3, 1)
    ax1.hist(los_data, bins=50, edgecolor='black', alpha=0.7, color='steelblue', density=True)
    los_data.plot(kind='kde', ax=ax1, color='red', linewidth=2)
    ax1.axvline(los_data.mean(), color='green', linestyle='--', linewidth=2, label=f'Mean: {los_data.mean():.1f}')
    ax1.axvline(los_data.median(), color='orange', linestyle='--', linewidth=2, label=f'Median: {los_data.median():.1f}')
    ax1.set_xlabel('Length of Stay (days)', fontsize=11)
    ax1.set_ylabel('Density', fontsize=11)
    ax1.set_title('LOS Distribution with KDE', fontsize=12, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    
    # 2. Box Plot
    ax2 = plt.subplot(2, 3, 2)
    box = ax2.boxplot(los_data, vert=True, patch_artist=True)
    box['boxes'][0].set_facecolor('lightblue')
    ax2.set_ylabel('Length of Stay (days)', fontsize=11)
    ax2.set_title('LOS Box Plot', fontsize=12, fontweight='bold')
    ax2.grid(True, alpha=0.3)
    
    # 3. Category Distribution
    ax3 = plt.subplot(2, 3, 3)
    colors = plt.cm.Set3(range(len(category_dist)))
    category_dist.plot(kind='bar', ax=ax3, color=colors, edgecolor='black')
    ax3.set_xlabel('Stay Duration Category', fontsize=11)
    ax3.set_ylabel('Count', fontsize=11)
    ax3.set_title('Distribution by Stay Duration', fontsize=12, fontweight='bold')
    ax3.tick_params(axis='x', rotation=45)
    ax3.grid(True, alpha=0.3, axis='y')
    
    # 4. Cumulative Distribution
    ax4 = plt.subplot(2, 3, 4)
    sorted_los = np.sort(los_data)
    cumulative = np.arange(1, len(sorted_los) + 1) / len(sorted_los) * 100
    ax4.plot(sorted_los, cumulative, linewidth=2, color='darkgreen')
    ax4.set_xlabel('Length of Stay (days)', fontsize=11)
    ax4.set_ylabel('Cumulative Percentage (%)', fontsize=11)
    ax4.set_title('Cumulative Distribution Function', fontsize=12, fontweight='bold')
    ax4.grid(True, alpha=0.3)
    ax4.axhline(y=50, color='red', linestyle='--', alpha=0.5, label='50th percentile')
    ax4.axhline(y=95, color='orange', linestyle='--', alpha=0.5, label='95th percentile')
    ax4.legend()
    
    # 5. Violin Plot
    ax5 = plt.subplot(2, 3, 5)
    parts = ax5.violinplot([los_data], positions=[1], showmeans=True, showmedians=True)
    for pc in parts['bodies']:
        pc.set_facecolor('lightcoral')
        pc.set_alpha(0.7)
    ax5.set_ylabel('Length of Stay (days)', fontsize=11)
    ax5.set_title('LOS Violin Plot', fontsize=12, fontweight='bold')
    ax5.set_xticks([1])
    ax5.set_xticklabels(['All Patients'])
    ax5.grid(True, alpha=0.3, axis='y')
    
    # 6. Percentile Analysis
    ax6 = plt.subplot(2, 3, 6)
    percentiles = range(0, 101, 5)
    percentile_values = [np.percentile(los_data, p) for p in percentiles]
    ax6.plot(percentiles, percentile_values, marker='o', linewidth=2, markersize=4, color='purple')
    ax6.set_xlabel('Percentile', fontsize=11)
    ax6.set_ylabel('Length of Stay (days)', fontsize=11)
    ax6.set_title('LOS by Percentile', fontsize=12, fontweight='bold')
    ax6.grid(True, alpha=0.3)
    ax6.axhline(y=los_data.median(), color='red', linestyle='--', alpha=0.5, label='Median')
    ax6.legend()
    
    plt.tight_layout()
    plt.savefig('outputs/plots/los_comprehensive_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    print("✅ Comprehensive LOS analysis plot saved to outputs/plots/los_comprehensive_analysis.png")


def analyze_categorical_features(df):
    """
    Analyze categorical features if present in the dataset
    """
    print_section_header("CATEGORICAL FEATURES ANALYSIS")
    
    categorical_cols = df.select_dtypes(include=['object']).columns.tolist()
    
    if not categorical_cols:
        print("ℹ️  No categorical columns found in dataset")
        return
    
    print(f"Found {len(categorical_cols)} categorical columns: {categorical_cols}\n")
    
    for col in categorical_cols[:5]:  # Analyze first 5 categorical columns
        print(f"\n{col}:")
        print("-" * 80)
        value_counts = df[col].value_counts().head(10)
        value_pcts = (value_counts / len(df) * 100).round(2)
        
        cat_df = pd.DataFrame({
            'Value': value_counts.index,
            'Count': value_counts.values,
            'Percentage': value_pcts.values
        })
        
        print(cat_df.to_string(index=False))


def generate_insights_report(df, los_data, stats):
    """
    Generate a comprehensive insights report
    """
    print_section_header("KEY INSIGHTS & RECOMMENDATIONS")
    
    print("📋 Dataset Quality:")
    print(f"   • Total records analyzed: {len(df):,}")
    print(f"   • Data completeness: {((1 - df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100):.2f}%")
    
    print("\n📊 Length of Stay Patterns:")
    print(f"   • Average stay: {stats['Mean']:.1f} days")
    print(f"   • Median stay: {stats['Median']:.1f} days")
    print(f"   • Most common stay: {stats['Mode']:.1f} days")
    print(f"   • 95% of patients stay ≤ {stats['Q95 (95%)']:.1f} days")
    
    print("\n💡 Operational Insights:")
    
    short_stay_pct = (los_data <= 3).sum() / len(los_data) * 100
    medium_stay_pct = ((los_data > 3) & (los_data <= 7)).sum() / len(los_data) * 100
    long_stay_pct = (los_data > 7).sum() / len(los_data) * 100
    
    print(f"   • Short stays (≤3 days): {short_stay_pct:.1f}%")
    print(f"   • Medium stays (4-7 days): {medium_stay_pct:.1f}%")
    print(f"   • Long stays (>7 days): {long_stay_pct:.1f}%")
    
    print("\n🎯 Recommendations for Bed Allocation:")
    print("   • Plan for majority of patients requiring < 1 week stay")
    print("   • Maintain flexible capacity for long-stay patients")
    print(f"   • Design system to handle peak load at {stats['Q95 (95%)']:.0f}-day capacity")
    
    # Save insights to file
    with open('outputs/reports/data_exploration_insights.txt', 'w') as f:
        f.write("="*80 + "\n")
        f.write("HOSPITAL LENGTH OF STAY - DATA EXPLORATION INSIGHTS\n")
        f.write("="*80 + "\n\n")
        
        f.write("DATASET SUMMARY\n")
        f.write("-"*80 + "\n")
        f.write(f"Total Records: {len(df):,}\n")
        f.write(f"Columns: {df.shape[1]}\n\n")
        
        f.write("LENGTH OF STAY STATISTICS\n")
        f.write("-"*80 + "\n")
        for key, value in stats.items():
            f.write(f"{key:.<30} {value:>15.2f}\n")
        
        f.write("\n" + "="*80 + "\n")
    
    print("\n✅ Detailed insights saved to outputs/reports/data_exploration_insights.txt")


def main():
    """
    Main execution function for data exploration
    """
    print("\n" + "="*80)
    print("  HOSPITAL BED ALLOCATION SYSTEM - PART 1: DATA EXPLORATION")
    print("="*80 + "\n")
    
    # Setup directories
    setup_directories()
    
    # Load dataset
    df = load_los_data('data/raw/LengthOfStay.csv')
    
    if df is None:
        print("\n❌ Cannot proceed without dataset. Please ensure LengthOfStay.csv is in data/raw/")
        return
    
    # Explore structure
    explore_dataset_structure(df)
    
    # Analyze missing values
    analyze_missing_values(df)
    
    # Clean dataset
    df_clean = clean_dataset(df)
    
    # Analyze LOS distribution
    los_data, stats = analyze_los_distribution(df_clean)
    
    # Analyze categorical features
    analyze_categorical_features(df_clean)
    
    # Generate insights
    generate_insights_report(df_clean, los_data, stats)
    
    # Save cleaned dataset
    save_dataframe(df_clean, 'data/processed/los_cleaned.csv')
    
    print("\n" + "="*80)
    print("  ✅ DATA EXPLORATION COMPLETE!")
    print("="*80)
    print("\nNext Steps:")
    print("  1. Review the generated plots in outputs/plots/")
    print("  2. Check insights report in outputs/reports/")
    print("  3. Run 02_patient_generator.py to generate synthetic patient data")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
