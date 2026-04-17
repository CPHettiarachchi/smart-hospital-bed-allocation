"""
Utility Functions for Hospital Bed Allocation System
Contains reusable functions for data processing, visualization, and file handling
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# Set visualization style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)


def setup_directories():
    """
    Create necessary directory structure for the project
    """
    directories = [
        'data/raw',
        'data/processed',
        'data/models',
        'outputs/plots',
        'outputs/reports'
    ]
    
    for directory in directories:
        Path(directory).mkdir(parents=True, exist_ok=True)
    
    print("✅ Directory structure created successfully")


def load_los_data(filepath='data/raw/LengthOfStay.csv'):
    """
    Load the Length of Stay dataset
    
    Args:
        filepath: Path to the LOS CSV file
    
    Returns:
        DataFrame with LOS data
    """
    try:
        df = pd.read_csv(filepath)
        print(f"✅ Loaded {len(df)} records from {filepath}")
        return df
    except FileNotFoundError:
        print(f"❌ Error: File not found at {filepath}")
        print("Please ensure the Kaggle dataset is downloaded to data/raw/")
        return None


def save_dataframe(df, filepath, index=False):
    """
    Save DataFrame to CSV with confirmation
    
    Args:
        df: DataFrame to save
        filepath: Destination path
        index: Whether to save index
    """
    df.to_csv(filepath, index=index)
    print(f"✅ Saved {len(df)} records to {filepath}")


def plot_distribution(data, column, title, xlabel, bins=30, save_path=None):
    """
    Create distribution plot with statistics
    
    Args:
        data: Series or array of values
        column: Column name for labeling
        title: Plot title
        xlabel: X-axis label
        bins: Number of bins for histogram
        save_path: Optional path to save plot
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Create histogram
    ax.hist(data.dropna(), bins=bins, edgecolor='black', alpha=0.7, color='steelblue')
    
    # Add statistics
    mean_val = data.mean()
    median_val = data.median()
    
    ax.axvline(mean_val, color='red', linestyle='--', linewidth=2, label=f'Mean: {mean_val:.2f}')
    ax.axvline(median_val, color='green', linestyle='--', linewidth=2, label=f'Median: {median_val:.2f}')
    
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xlabel(xlabel, fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✅ Plot saved to {save_path}")
    
    plt.show()


def generate_summary_stats(df, numeric_columns):
    """
    Generate comprehensive summary statistics
    
    Args:
        df: DataFrame
        numeric_columns: List of numeric columns to analyze
    
    Returns:
        DataFrame with summary statistics
    """
    summary = pd.DataFrame({
        'Count': df[numeric_columns].count(),
        'Mean': df[numeric_columns].mean(),
        'Median': df[numeric_columns].median(),
        'Std Dev': df[numeric_columns].std(),
        'Min': df[numeric_columns].min(),
        'Q1': df[numeric_columns].quantile(0.25),
        'Q3': df[numeric_columns].quantile(0.75),
        'Max': df[numeric_columns].max(),
        'Missing': df[numeric_columns].isnull().sum()
    })
    
    return summary.round(2)


def get_severity_distribution():
    """
    Return realistic severity distribution for patient generation
    Based on typical emergency department statistics
    """
    return {
        'Critical': 0.15,   # 15% critical (ICU-level care)
        'Moderate': 0.45,   # 45% moderate (requires hospitalization)
        'Mild': 0.40        # 40% mild (observation/short stay)
    }


def get_ward_mapping():
    """
    Return ward type mapping and requirements
    """
    return {
        'ICU': {
            'severity': ['Critical'],
            'capacity_multiplier': 0.15  # ICU is typically 15% of total beds
        },
        'General': {
            'severity': ['Moderate', 'Mild'],
            'capacity_multiplier': 0.70  # General wards are 70% of total beds
        },
        'Isolation': {
            'severity': ['Critical', 'Moderate', 'Mild'],  # Any severity if isolation needed
            'capacity_multiplier': 0.15  # Isolation is 15% of total beds
        }
    }


def calculate_occupancy_rate(allocated, total):
    """
    Calculate occupancy rate with color coding
    
    Args:
        allocated: Number of allocated beds
        total: Total bed capacity
    
    Returns:
        Tuple of (occupancy_rate, status_color, status_text)
    """
    if total == 0:
        return 0, 'gray', 'N/A'
    
    rate = (allocated / total) * 100
    
    if rate < 70:
        return rate, 'green', 'Good'
    elif rate < 90:
        return rate, 'yellow', 'Moderate'
    else:
        return rate, 'red', 'Critical'


def print_section_header(title):
    """
    Print formatted section header for console output
    """
    print("\n" + "="*80)
    print(f"  {title}")
    print("="*80 + "\n")


def validate_dataframe(df, required_columns):
    """
    Validate that DataFrame contains required columns
    
    Args:
        df: DataFrame to validate
        required_columns: List of required column names
    
    Returns:
        Boolean indicating if validation passed
    """
    missing_columns = set(required_columns) - set(df.columns)
    
    if missing_columns:
        print(f"❌ Missing columns: {missing_columns}")
        return False
    
    print("✅ All required columns present")
    return True


if __name__ == "__main__":
    print("Utility Functions Module")
    print("This module provides helper functions for the Hospital Bed Allocation System")
    print("\nRun individual scripts (01_data_exploration.py, etc.) to execute the project")
