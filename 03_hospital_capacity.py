"""
PART 3: Hospital Bed Capacity Configuration

This script creates realistic hospital bed capacity data for a public hospital.
Defines ward types, total beds, and initial occupancy.

Ward Types:
- ICU (Intensive Care Unit)
- General (General Medical/Surgical Ward)
- Isolation (Infectious Disease Isolation)

Author: Smart Hospital Bed Allocation System
"""

import pandas as pd
import numpy as np
import warnings
warnings.filterwarnings('ignore')

# Import utility functions
import sys
sys.path.append('.')
from utils import (
    print_section_header,
    save_dataframe
)


class HospitalCapacityConfigurator:
    """
    Configure hospital bed capacity based on public hospital standards
    """
    
    def __init__(self, hospital_size='medium'):
        """
        Initialize hospital capacity configurator
        
        Args:
            hospital_size: Size of hospital ('small', 'medium', 'large')
        """
        self.hospital_size = hospital_size
        
        # Define capacity based on hospital size
        # Based on WHO recommendations and typical public hospital configurations
        self.size_configs = {
            'small': {
                'total_beds': 150,
                'icu_ratio': 0.10,      # 10% ICU beds
                'general_ratio': 0.75,  # 75% General beds
                'isolation_ratio': 0.15 # 15% Isolation beds
            },
            'medium': {
                'total_beds': 400,
                'icu_ratio': 0.12,      # 12% ICU beds
                'general_ratio': 0.73,  # 73% General beds
                'isolation_ratio': 0.15 # 15% Isolation beds
            },
            'large': {
                'total_beds': 800,
                'icu_ratio': 0.15,      # 15% ICU beds
                'general_ratio': 0.70,  # 70% General beds
                'isolation_ratio': 0.15 # 15% Isolation beds
            }
        }
        
        # Initial occupancy rates (percentage of beds occupied at simulation start)
        # Based on typical public hospital occupancy rates
        self.initial_occupancy_rates = {
            'ICU': 0.75,       # ICU typically runs at 75-85% capacity
            'General': 0.70,   # General wards at 70-80% capacity
            'Isolation': 0.30  # Isolation wards kept at lower occupancy for flexibility
        }
    
    
    def calculate_bed_distribution(self):
        """
        Calculate bed distribution across wards
        
        Returns:
            Dictionary with bed counts per ward
        """
        config = self.size_configs[self.hospital_size]
        total_beds = config['total_beds']
        
        bed_distribution = {
            'ICU': int(total_beds * config['icu_ratio']),
            'General': int(total_beds * config['general_ratio']),
            'Isolation': int(total_beds * config['isolation_ratio'])
        }
        
        # Ensure total adds up (adjust General ward if needed due to rounding)
        actual_total = sum(bed_distribution.values())
        if actual_total != total_beds:
            bed_distribution['General'] += (total_beds - actual_total)
        
        return bed_distribution, total_beds
    
    
    def calculate_initial_occupancy(self, bed_distribution):
        """
        Calculate initial occupied beds based on occupancy rates
        
        Args:
            bed_distribution: Dictionary with total beds per ward
        
        Returns:
            Dictionary with initially occupied beds per ward
        """
        initial_occupied = {}
        
        for ward, total_beds in bed_distribution.items():
            occupancy_rate = self.initial_occupancy_rates[ward]
            occupied = int(total_beds * occupancy_rate)
            initial_occupied[ward] = occupied
        
        return initial_occupied
    
    
    def generate_capacity_dataframe(self):
        """
        Generate complete hospital capacity DataFrame
        
        Returns:
            DataFrame with hospital capacity information
        """
        print_section_header("GENERATING HOSPITAL CAPACITY CONFIGURATION")
        
        print(f"Hospital Size: {self.hospital_size.upper()}")
        
        # Calculate bed distribution
        bed_distribution, total_beds = self.calculate_bed_distribution()
        initial_occupied = self.calculate_initial_occupancy(bed_distribution)
        
        print(f"\nTotal Hospital Beds: {total_beds}")
        
        # Create DataFrame
        wards = []
        for ward_type in ['ICU', 'General', 'Isolation']:
            total = bed_distribution[ward_type]
            occupied = initial_occupied[ward_type]
            available = total - occupied
            occupancy_pct = (occupied / total * 100) if total > 0 else 0
            
            wards.append({
                'ward_type': ward_type,
                'total_beds': total,
                'initially_occupied': occupied,
                'initially_available': available,
                'initial_occupancy_rate': round(occupancy_pct, 2),
                'bed_priority': self._get_ward_priority(ward_type),
                'description': self._get_ward_description(ward_type)
            })
        
        df_capacity = pd.DataFrame(wards)
        
        return df_capacity
    
    
    def _get_ward_priority(self, ward_type):
        """
        Assign priority for bed allocation (1 = highest priority)
        
        Args:
            ward_type: Type of ward
        
        Returns:
            Integer priority value
        """
        priorities = {
            'ICU': 1,        # Highest priority - critical patients
            'Isolation': 2,  # Second priority - infection control
            'General': 3     # Third priority - standard care
        }
        return priorities.get(ward_type, 99)
    
    
    def _get_ward_description(self, ward_type):
        """
        Get description for ward type
        
        Args:
            ward_type: Type of ward
        
        Returns:
            String description
        """
        descriptions = {
            'ICU': 'Intensive Care Unit - Critical patient care with advanced life support',
            'General': 'General Medical/Surgical Ward - Standard inpatient care',
            'Isolation': 'Isolation Ward - Infectious disease control and quarantine'
        }
        return descriptions.get(ward_type, 'Unknown ward type')


def display_capacity_summary(df):
    """
    Display comprehensive capacity summary
    """
    print_section_header("HOSPITAL CAPACITY SUMMARY")
    
    # Overall statistics
    total_beds = df['total_beds'].sum()
    total_occupied = df['initially_occupied'].sum()
    total_available = df['initially_available'].sum()
    overall_occupancy = (total_occupied / total_beds * 100) if total_beds > 0 else 0
    
    print("Overall Hospital Statistics:")
    print("-" * 80)
    print(f"  Total Bed Capacity:        {total_beds:>6}")
    print(f"  Initially Occupied:        {total_occupied:>6} ({overall_occupancy:>5.1f}%)")
    print(f"  Initially Available:       {total_available:>6} ({(total_available/total_beds*100):>5.1f}%)")
    
    print("\n" + "-" * 80)
    print("Ward-Level Breakdown:")
    print("-" * 80)
    
    # Display ward details
    for _, row in df.iterrows():
        print(f"\n{row['ward_type']} Ward:")
        print(f"  Total Beds:              {row['total_beds']:>6}")
        print(f"  Initially Occupied:      {row['initially_occupied']:>6} ({row['initial_occupancy_rate']:>5.1f}%)")
        print(f"  Initially Available:     {row['initially_available']:>6}")
        print(f"  Priority Level:          {row['bed_priority']:>6}")
        print(f"  Description: {row['description']}")
    
    # Capacity analysis
    print("\n" + "=" * 80)
    print("CAPACITY ANALYSIS")
    print("=" * 80)
    
    # Calculate capacity buffer
    capacity_buffer = (total_available / total_beds * 100)
    
    if capacity_buffer >= 30:
        status = "✅ GOOD - Sufficient capacity buffer"
        color_code = "GREEN"
    elif capacity_buffer >= 15:
        status = "⚠️  MODERATE - Adequate capacity but monitor closely"
        color_code = "YELLOW"
    else:
        status = "🔴 CRITICAL - Low capacity buffer, high risk of overflow"
        color_code = "RED"
    
    print(f"\nCapacity Status: {status}")
    print(f"Alert Level: {color_code}")
    print(f"\nCapacity Buffer: {capacity_buffer:.1f}%")
    
    # Recommendations
    print("\n" + "-" * 80)
    print("OPERATIONAL RECOMMENDATIONS:")
    print("-" * 80)
    
    recommendations = []
    
    if df[df['ward_type'] == 'ICU']['initially_available'].values[0] < 5:
        recommendations.append("⚠️  ICU capacity is tight - consider discharge planning for stable ICU patients")
    
    if df[df['ward_type'] == 'General']['initial_occupancy_rate'].values[0] > 85:
        recommendations.append("⚠️  General ward occupancy high - prepare overflow protocols")
    
    if df[df['ward_type'] == 'Isolation']['initially_available'].values[0] < 10:
        recommendations.append("⚠️  Isolation capacity limited - monitor for infectious disease outbreaks")
    
    if overall_occupancy > 90:
        recommendations.append("🔴 Overall occupancy critical - activate surge capacity plan")
        recommendations.append("🔴 Consider diversion protocols for non-emergency admissions")
    
    if not recommendations:
        recommendations.append("✅ All wards operating within normal parameters")
        recommendations.append("✅ Continue monitoring daily bed status")
    
    for rec in recommendations:
        print(f"  {rec}")


def create_additional_ward_metadata():
    """
    Create additional metadata for ward operations
    
    Returns:
        DataFrame with operational parameters
    """
    metadata = pd.DataFrame({
        'ward_type': ['ICU', 'General', 'Isolation'],
        'avg_staffing_ratio': [2.0, 6.0, 4.0],  # Patients per nurse
        'cost_per_day_usd': [2500, 800, 1200],   # Approximate daily cost
        'typical_equipment': [
            'Ventilators, Cardiac Monitors, Advanced Life Support',
            'Standard Monitoring, Basic Equipment',
            'Negative Pressure Rooms, PPE, Decontamination'
        ],
        'discharge_planning_days': [7, 3, 5]  # Typical advance notice for discharge
    })
    
    return metadata


def main():
    """
    Main execution function for hospital capacity configuration
    """
    print("\n" + "="*80)
    print("  HOSPITAL BED ALLOCATION SYSTEM - PART 3: CAPACITY CONFIGURATION")
    print("="*80 + "\n")
    
    # Configure hospital
    # You can change hospital_size to 'small', 'medium', or 'large'
    configurator = HospitalCapacityConfigurator(hospital_size='medium')
    
    # Generate capacity data
    df_capacity = configurator.generate_capacity_dataframe()
    
    # Display summary
    display_capacity_summary(df_capacity)
    
    # Generate metadata
    df_metadata = create_additional_ward_metadata()
    
    # Save to CSV
    save_dataframe(df_capacity, 'data/processed/hospital_beds.csv')
    save_dataframe(df_metadata, 'data/processed/ward_metadata.csv')
    
    print("\n" + "="*80)
    print("  ✅ HOSPITAL CAPACITY CONFIGURATION COMPLETE!")
    print("="*80)
    print("\nGenerated Files:")
    print("  • data/processed/hospital_beds.csv")
    print("  • data/processed/ward_metadata.csv")
    print("\nNext Steps:")
    print("  1. Review capacity configuration in data/processed/hospital_beds.csv")
    print("  2. Run 04_bed_allocation.py to optimize bed assignments using Linear Programming")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
