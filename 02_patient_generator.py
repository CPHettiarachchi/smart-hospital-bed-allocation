"""
PART 2: Synthetic Patient Arrival Generator

This script generates realistic synthetic patient data for hospital bed allocation.
Uses learned distributions from the LOS dataset to create authentic patient profiles.

Generated Features:
- Patient ID
- Arrival datetime
- Severity level (Critical/Moderate/Mild)
- Required ward (ICU/General/Isolation)
- Expected length of stay
- Emergency flag
- Additional clinical indicators

Author: Smart Hospital Bed Allocation System
"""

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Import utility functions
import sys
sys.path.append('.')
from utils import (
    print_section_header,
    save_dataframe,
    get_severity_distribution
)


class PatientGenerator:
    """
    Generate synthetic patient arrival data with realistic distributions
    """
    
    def __init__(self, los_data_path='data/processed/los_cleaned.csv', random_seed=42):
        """
        Initialize the patient generator
        
        Args:
            los_data_path: Path to cleaned LOS dataset
            random_seed: Random seed for reproducibility
        """
        self.random_seed = random_seed
        np.random.seed(random_seed)
        
        # Load LOS distribution if available
        self.los_distribution = None
        try:
            df_los = pd.read_csv(los_data_path)
            los_columns = [col for col in df_los.columns if 'stay' in col.lower() or 'los' in col.lower()]
            if los_columns:
                self.los_distribution = df_los[los_columns[0]].values
                print(f"✅ Loaded LOS distribution from {los_data_path}")
                print(f"   Mean LOS: {np.mean(self.los_distribution):.2f} days")
        except:
            print("⚠️  Could not load LOS data. Using default distributions.")
        
        # Define severity-based LOS multipliers
        self.severity_los_params = {
            'Critical': {'mean': 12, 'std': 6, 'min': 3, 'max': 30},
            'Moderate': {'mean': 5, 'std': 3, 'min': 2, 'max': 14},
            'Mild': {'mean': 2, 'std': 1, 'min': 1, 'max': 7}
        }
        
        # Ward isolation probability (percentage needing isolation)
        self.isolation_probability = 0.10  # 10% of patients need isolation
        
    
    def generate_arrival_times(self, num_patients, start_date, num_days):
        """
        Generate realistic patient arrival times
        
        Assumptions:
        - Higher arrivals during day shift (7 AM - 7 PM)
        - Lower arrivals during night shift (7 PM - 7 AM)
        - Slight increase on weekends (accidents, etc.)
        
        Args:
            num_patients: Number of patients to generate
            start_date: Start date for arrivals
            num_days: Number of days to simulate
        
        Returns:
            Array of datetime objects
        """
        arrival_times = []
        
        # Convert start_date to datetime if string
        if isinstance(start_date, str):
            start_date = datetime.strptime(start_date, '%Y-%m-%d')
        
        for _ in range(num_patients):
            # Random day within the period
            day_offset = np.random.uniform(0, num_days)
            arrival_date = start_date + timedelta(days=day_offset)
            
            # Time of day (weighted toward daytime arrivals)
            # 70% chance of day arrival (7 AM - 7 PM), 30% night
            if np.random.random() < 0.70:
                # Day shift: 7 AM to 7 PM
                hour = np.random.uniform(7, 19)
            else:
                # Night shift: 7 PM to 7 AM
                hour = np.random.uniform(19, 31) % 24
            
            # Add hour and random minutes
            arrival_time = arrival_date.replace(
                hour=int(hour),
                minute=int((hour % 1) * 60),
                second=np.random.randint(0, 60)
            )
            
            arrival_times.append(arrival_time)
        
        # Sort by arrival time
        arrival_times.sort()
        
        return arrival_times
    
    
    def assign_severity(self, num_patients):
        """
        Assign severity levels based on realistic distribution
        
        Returns:
            Array of severity levels
        """
        severity_dist = get_severity_distribution()
        
        severities = np.random.choice(
            list(severity_dist.keys()),
            size=num_patients,
            p=list(severity_dist.values())
        )
        
        return severities
    
    
    def assign_ward(self, severities):
        """
        Assign required ward based on severity and isolation needs
        
        Logic:
        - Critical patients → ICU (unless isolation needed)
        - Moderate/Mild → General Ward (unless isolation needed)
        - Random 10% of all patients need Isolation ward
        
        Args:
            severities: Array of severity levels
        
        Returns:
            Array of ward assignments
        """
        wards = []
        
        for severity in severities:
            # Check if isolation is needed (10% probability)
            needs_isolation = np.random.random() < self.isolation_probability
            
            if needs_isolation:
                ward = 'Isolation'
            elif severity == 'Critical':
                ward = 'ICU'
            else:
                ward = 'General'
            
            wards.append(ward)
        
        return np.array(wards)
    
    
    def assign_length_of_stay(self, severities):
        """
        Assign expected length of stay based on severity
        
        Uses learned distribution if available, otherwise uses
        severity-based normal distributions
        
        Args:
            severities: Array of severity levels
        
        Returns:
            Array of LOS values (in days)
        """
        los_values = []
        
        for severity in severities:
            params = self.severity_los_params[severity]
            
            # If we have actual LOS distribution, sample from it with severity weighting
            if self.los_distribution is not None:
                # Use percentiles based on severity
                if severity == 'Critical':
                    # Critical patients: sample from upper percentiles (60-100%)
                    percentile = np.random.uniform(60, 100)
                elif severity == 'Moderate':
                    # Moderate patients: sample from middle percentiles (30-70%)
                    percentile = np.random.uniform(30, 70)
                else:  # Mild
                    # Mild patients: sample from lower percentiles (0-40%)
                    percentile = np.random.uniform(0, 40)
                
                los = np.percentile(self.los_distribution, percentile)
            else:
                # Use normal distribution with severity-based parameters
                los = np.random.normal(params['mean'], params['std'])
            
            # Clip to realistic bounds
            los = np.clip(los, params['min'], params['max'])
            los = max(1, round(los))  # At least 1 day, rounded to integer
            
            los_values.append(los)
        
        return np.array(los_values)
    
    
    def assign_emergency_status(self, severities):
        """
        Assign emergency flag based on severity
        
        Assumptions:
        - Critical: 90% are emergencies
        - Moderate: 40% are emergencies
        - Mild: 10% are emergencies
        
        Args:
            severities: Array of severity levels
        
        Returns:
            Array of boolean emergency flags
        """
        emergency_probs = {
            'Critical': 0.90,
            'Moderate': 0.40,
            'Mild': 0.10
        }
        
        emergency_flags = []
        
        for severity in severities:
            is_emergency = np.random.random() < emergency_probs[severity]
            emergency_flags.append(is_emergency)
        
        return np.array(emergency_flags)
    
    
    def assign_age_gender(self, num_patients):
        """
        Assign realistic age and gender distribution
        
        Returns:
            Tuple of (ages, genders)
        """
        # Age distribution (roughly follows healthcare utilization patterns)
        # Higher utilization for elderly (65+) and infants/children
        age_groups = [
            (0, 18, 0.15),    # Pediatric: 15%
            (19, 35, 0.20),   # Young adults: 20%
            (36, 55, 0.25),   # Middle-aged: 25%
            (56, 75, 0.25),   # Senior: 25%
            (76, 95, 0.15)    # Elderly: 15%
        ]
        
        ages = []
        for _ in range(num_patients):
            # Select age group
            group_idx = np.random.choice(
                len(age_groups),
                p=[g[2] for g in age_groups]
            )
            min_age, max_age, _ = age_groups[group_idx]
            age = np.random.randint(min_age, max_age + 1)
            ages.append(age)
        
        # Gender distribution (roughly 50-50 with slight female bias in healthcare)
        genders = np.random.choice(
            ['Male', 'Female'],
            size=num_patients,
            p=[0.48, 0.52]
        )
        
        return np.array(ages), genders
    
    
    def generate_patients(self, num_patients=500, start_date='2026-01-01', num_days=30):
        """
        Generate complete synthetic patient dataset
        
        Args:
            num_patients: Number of patients to generate
            start_date: Start date for patient arrivals
            num_days: Number of days to simulate arrivals over
        
        Returns:
            DataFrame with patient data
        """
        print_section_header("GENERATING SYNTHETIC PATIENT DATA")
        
        print(f"Parameters:")
        print(f"  • Number of patients: {num_patients}")
        print(f"  • Simulation start: {start_date}")
        print(f"  • Simulation period: {num_days} days")
        print(f"  • Random seed: {self.random_seed}")
        
        # Generate all patient attributes
        print("\n📊 Generating patient attributes...")
        
        patient_ids = [f"PAT{str(i+1).zfill(6)}" for i in range(num_patients)]
        arrival_times = self.generate_arrival_times(num_patients, start_date, num_days)
        severities = self.assign_severity(num_patients)
        wards = self.assign_ward(severities)
        los_values = self.assign_length_of_stay(severities)
        emergency_flags = self.assign_emergency_status(severities)
        ages, genders = self.assign_age_gender(num_patients)
        
        # Calculate expected discharge times
        discharge_times = [
            arrival + timedelta(days=int(los))
            for arrival, los in zip(arrival_times, los_values)
        ]
        
        # Create DataFrame
        df_patients = pd.DataFrame({
            'patient_id': patient_ids,
            'arrival_datetime': arrival_times,
            'age': ages,
            'gender': genders,
            'severity': severities,
            'required_ward': wards,
            'expected_los_days': los_values,
            'expected_discharge': discharge_times,
            'is_emergency': emergency_flags,
            'status': 'Waiting'  # Initial status: all patients waiting for bed assignment
        })
        
        print("✅ Patient data generated successfully!")
        
        return df_patients


def analyze_generated_data(df):
    """
    Analyze and visualize the generated patient data
    """
    print_section_header("SYNTHETIC PATIENT DATA ANALYSIS")
    
    print("Dataset Overview:")
    print("-" * 80)
    print(f"Total Patients: {len(df):,}")
    print(f"Simulation Period: {df['arrival_datetime'].min().date()} to {df['arrival_datetime'].max().date()}")
    print(f"Total Days: {(df['arrival_datetime'].max() - df['arrival_datetime'].min()).days + 1}")
    
    print("\n" + "-" * 80)
    print("Severity Distribution:")
    print("-" * 80)
    severity_dist = df['severity'].value_counts()
    for severity, count in severity_dist.items():
        pct = (count / len(df) * 100)
        print(f"  {severity:.<15} {count:>5} ({pct:>5.1f}%)")
    
    print("\n" + "-" * 80)
    print("Ward Requirements:")
    print("-" * 80)
    ward_dist = df['required_ward'].value_counts()
    for ward, count in ward_dist.items():
        pct = (count / len(df) * 100)
        print(f"  {ward:.<15} {count:>5} ({pct:>5.1f}%)")
    
    print("\n" + "-" * 80)
    print("Emergency Status:")
    print("-" * 80)
    emergency_count = df['is_emergency'].sum()
    non_emergency_count = len(df) - emergency_count
    print(f"  Emergency:      {emergency_count:>5} ({emergency_count/len(df)*100:>5.1f}%)")
    print(f"  Non-Emergency:  {non_emergency_count:>5} ({non_emergency_count/len(df)*100:>5.1f}%)")
    
    print("\n" + "-" * 80)
    print("Length of Stay Statistics:")
    print("-" * 80)
    print(f"  Mean LOS:       {df['expected_los_days'].mean():>8.2f} days")
    print(f"  Median LOS:     {df['expected_los_days'].median():>8.2f} days")
    print(f"  Min LOS:        {df['expected_los_days'].min():>8.0f} days")
    print(f"  Max LOS:        {df['expected_los_days'].max():>8.0f} days")
    print(f"  Std Dev:        {df['expected_los_days'].std():>8.2f} days")
    
    print("\n" + "-" * 80)
    print("Age & Gender Distribution:")
    print("-" * 80)
    print(f"  Mean Age:       {df['age'].mean():>8.1f} years")
    print(f"  Median Age:     {df['age'].median():>8.0f} years")
    print(f"  Age Range:      {df['age'].min():>3.0f} - {df['age'].max():>3.0f} years")
    
    gender_dist = df['gender'].value_counts()
    for gender, count in gender_dist.items():
        pct = (count / len(df) * 100)
        print(f"  {gender:.<15} {count:>5} ({pct:>5.1f}%)")
    
    # LOS by Severity
    print("\n" + "-" * 80)
    print("Average LOS by Severity:")
    print("-" * 80)
    los_by_severity = df.groupby('severity')['expected_los_days'].agg(['mean', 'median', 'std'])
    print(los_by_severity.round(2).to_string())
    
    # Daily arrival pattern
    print("\n" + "-" * 80)
    print("Patient Arrival Pattern:")
    print("-" * 80)
    df['arrival_date'] = df['arrival_datetime'].dt.date
    daily_arrivals = df.groupby('arrival_date').size()
    print(f"  Average daily arrivals: {daily_arrivals.mean():.1f} patients")
    print(f"  Min daily arrivals:     {daily_arrivals.min():.0f} patients")
    print(f"  Max daily arrivals:     {daily_arrivals.max():.0f} patients")


def display_sample_data(df, n=10):
    """
    Display sample patient records
    """
    print_section_header("SAMPLE PATIENT RECORDS")
    
    print(f"First {n} patients:")
    print("-" * 80)
    
    # Select relevant columns for display
    display_cols = [
        'patient_id', 'arrival_datetime', 'age', 'gender',
        'severity', 'required_ward', 'expected_los_days', 'is_emergency'
    ]
    
    print(df[display_cols].head(n).to_string(index=False))


def main():
    """
    Main execution function for patient data generation
    """
    print("\n" + "="*80)
    print("  HOSPITAL BED ALLOCATION SYSTEM - PART 2: PATIENT GENERATION")
    print("="*80 + "\n")
    
    # Initialize generator
    generator = PatientGenerator(
        los_data_path='data/processed/los_cleaned.csv',
        random_seed=42
    )
    
    # Generate patients
    # Adjust these parameters as needed:
    # - num_patients: Total number of patients to generate
    # - start_date: First day of simulation
    # - num_days: How many days to spread arrivals over
    
    df_patients = generator.generate_patients(
        num_patients=500,
        start_date='2026-01-01',
        num_days=30
    )
    
    # Analyze generated data
    analyze_generated_data(df_patients)
    
    # Display sample records
    display_sample_data(df_patients, n=15)
    
    # Save to CSV
    save_dataframe(df_patients, 'data/processed/patients.csv')
    
    print("\n" + "="*80)
    print("  ✅ PATIENT DATA GENERATION COMPLETE!")
    print("="*80)
    print("\nGenerated Files:")
    print("  • data/processed/patients.csv")
    print("\nNext Steps:")
    print("  1. Review the patient data in data/processed/patients.csv")
    print("  2. Run 03_hospital_capacity.py to define hospital bed capacity")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
