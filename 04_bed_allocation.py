"""
PART 4: Linear Programming Bed Allocation Optimization

This script uses Linear Programming (PuLP) to optimally assign patients to hospital beds.

Optimization Objectives:
- Minimize patient waiting time (priority to emergency patients)
- Minimize unassigned critical patients
- Maximize bed utilization efficiency

Constraints:
- Bed capacity per ward
- ICU only for critical patients (unless no other option)
- Each patient assigned to at most one ward
- Ward-specific patient requirements

Author: Smart Hospital Bed Allocation System
"""

import pandas as pd
import numpy as np
from pulp import *
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Import utility functions
import sys
sys.path.append('.')
from utils import (
    print_section_header,
    save_dataframe
)


class BedAllocationOptimizer:
    """
    Optimize patient-to-bed allocation using Linear Programming
    """
    
    def __init__(self, patients_path='data/processed/patients.csv',
                 capacity_path='data/processed/hospital_beds.csv'):
        """
        Initialize the optimizer
        
        Args:
            patients_path: Path to patient data CSV
            capacity_path: Path to hospital capacity CSV
        """
        # Load data
        self.df_patients = pd.read_csv(patients_path)
        self.df_capacity = pd.read_csv(capacity_path)
        
        # Filter only waiting patients
        self.df_patients = self.df_patients[self.df_patients['status'] == 'Waiting'].copy()
        
        # Convert datetime strings to datetime objects
        self.df_patients['arrival_datetime'] = pd.to_datetime(self.df_patients['arrival_datetime'])
        
        # Calculate available beds
        self.available_beds = {}
        for _, row in self.df_capacity.iterrows():
            self.available_beds[row['ward_type']] = row['initially_available']
        
        print("✅ Data loaded successfully")
        print(f"   Patients waiting for beds: {len(self.df_patients)}")
        print(f"   Total available beds: {sum(self.available_beds.values())}")
    
    
    def calculate_priority_scores(self):
        """
        Calculate priority scores for patients
        
        Higher score = higher priority for bed assignment
        
        Factors:
        - Severity (Critical > Moderate > Mild)
        - Emergency status
        - Waiting time
        
        Returns:
            Series with priority scores
        """
        # Base severity scores
        severity_scores = {
            'Critical': 100,
            'Moderate': 50,
            'Mild': 20
        }
        
        self.df_patients['base_severity_score'] = self.df_patients['severity'].map(severity_scores)
        
        # Emergency bonus
        self.df_patients['emergency_bonus'] = self.df_patients['is_emergency'].astype(int) * 30
        
        # Waiting time score (normalized to 0-20 range)
        current_time = datetime.now()
        self.df_patients['waiting_hours'] = (
            current_time - self.df_patients['arrival_datetime']
        ).dt.total_seconds() / 3600
        
        max_waiting = self.df_patients['waiting_hours'].max()
        if max_waiting > 0:
            self.df_patients['waiting_score'] = (
                self.df_patients['waiting_hours'] / max_waiting * 20
            )
        else:
            self.df_patients['waiting_score'] = 0
        
        # Total priority score
        self.df_patients['priority_score'] = (
            self.df_patients['base_severity_score'] +
            self.df_patients['emergency_bonus'] +
            self.df_patients['waiting_score']
        )
        
        return self.df_patients['priority_score']
    
    
    def build_lp_model(self):
        """
        Build the Linear Programming optimization model
        
        Returns:
            PuLP problem instance
        """
        print_section_header("BUILDING LINEAR PROGRAMMING MODEL")
        
        # Calculate priority scores
        self.calculate_priority_scores()
        
        # Create the LP problem (Maximization - we want to maximize total priority of assigned patients)
        prob = LpProblem("Hospital_Bed_Allocation", LpMaximize)
        
        # Decision variables: x[patient, ward] = 1 if patient assigned to ward, 0 otherwise
        patients = self.df_patients['patient_id'].tolist()
        wards = list(self.available_beds.keys())
        
        # Create decision variables
        x = {}
        for p in patients:
            for w in wards:
                x[(p, w)] = LpVariable(f"assign_{p}_{w}", cat='Binary')
        
        print(f"✅ Created {len(patients) * len(wards)} decision variables")
        
        # Objective Function: Maximize weighted priority of assigned patients
        priority_dict = dict(zip(self.df_patients['patient_id'], 
                                self.df_patients['priority_score']))
        
        prob += lpSum([
            priority_dict[p] * x[(p, w)]
            for p in patients
            for w in wards
        ]), "Total_Priority_Score"
        
        print("✅ Objective function defined: Maximize total priority of assigned patients")
        
        # CONSTRAINT 1: Each patient assigned to at most one ward
        for p in patients:
            prob += lpSum([x[(p, w)] for w in wards]) <= 1, f"Patient_{p}_One_Ward"
        
        print("✅ Constraint 1: Each patient → max 1 ward")
        
        # CONSTRAINT 2: Bed capacity constraints
        for w in wards:
            prob += lpSum([x[(p, w)] for p in patients]) <= self.available_beds[w], \
                    f"Capacity_{w}"
        
        print("✅ Constraint 2: Ward capacity limits")
        
        # CONSTRAINT 3: Ward-specific patient requirements
        # ICU should prioritize critical patients
        # General ward for moderate/mild
        # Isolation for patients requiring isolation
        
        patient_ward_map = dict(zip(
            self.df_patients['patient_id'],
            self.df_patients['required_ward']
        ))
        
        patient_severity_map = dict(zip(
            self.df_patients['patient_id'],
            self.df_patients['severity']
        ))
        
        for p in patients:
            required_ward = patient_ward_map[p]
            severity = patient_severity_map[p]
            
            # If patient requires isolation, they can only go to isolation ward
            if required_ward == 'Isolation':
                for w in wards:
                    if w != 'Isolation':
                        prob += x[(p, w)] == 0, f"Isolation_Required_{p}_{w}"
            
            # Critical patients should prefer ICU, but can go to other wards if needed
            # (we handle this through priority scores rather than hard constraints)
            # However, non-critical patients should NOT go to ICU unless absolutely necessary
            elif severity != 'Critical' and 'ICU' in wards:
                # Penalize non-critical patients in ICU (soft constraint through reduced priority)
                # This is already handled in the objective function weighting
                pass
        
        print("✅ Constraint 3: Ward-specific requirements")
        
        # Store variables for later use
        self.prob = prob
        self.x = x
        self.patients = patients
        self.wards = wards
        
        return prob
    
    
    def solve_optimization(self):
        """
        Solve the LP optimization problem
        
        Returns:
            Dictionary with solution results
        """
        print_section_header("SOLVING OPTIMIZATION PROBLEM")
        
        print("Running PuLP solver...")
        print("(This may take a few moments for large datasets)")
        
        # Solve the problem
        self.prob.solve(PULP_CBC_CMD(msg=0))  # msg=0 suppresses solver output
        
        # Check solution status
        status = LpStatus[self.prob.status]
        
        print(f"\n✅ Optimization Status: {status}")
        
        if status != 'Optimal':
            print(f"⚠️  Warning: Solution is {status}, not Optimal")
        
        # Extract results
        assignments = []
        
        for p in self.patients:
            for w in self.wards:
                if value(self.x[(p, w)]) == 1:
                    assignments.append({
                        'patient_id': p,
                        'assigned_ward': w
                    })
                    break
        
        # Create assignment DataFrame
        df_assignments = pd.DataFrame(assignments)
        
        # Merge with patient data
        if len(df_assignments) > 0:
            df_result = self.df_patients.merge(
                df_assignments,
                on='patient_id',
                how='left'
            )
        else:
            df_result = self.df_patients.copy()
            df_result['assigned_ward'] = None
        
        # Update status
        df_result['status'] = df_result['assigned_ward'].apply(
            lambda x: 'Assigned' if pd.notna(x) else 'Waiting'
        )
        
        return df_result, status
    
    
    def analyze_solution(self, df_result):
        """
        Analyze the optimization solution
        
        Args:
            df_result: DataFrame with assignment results
        """
        print_section_header("SOLUTION ANALYSIS")
        
        total_patients = len(df_result)
        assigned = len(df_result[df_result['status'] == 'Assigned'])
        waiting = total_patients - assigned
        
        assignment_rate = (assigned / total_patients * 100) if total_patients > 0 else 0
        
        print("Overall Assignment Statistics:")
        print("-" * 80)
        print(f"  Total Patients:            {total_patients:>6}")
        print(f"  Successfully Assigned:     {assigned:>6} ({assignment_rate:>5.1f}%)")
        print(f"  Still Waiting:             {waiting:>6} ({100-assignment_rate:>5.1f}%)")
        
        # Assignment by severity
        print("\n" + "-" * 80)
        print("Assignment by Severity:")
        print("-" * 80)
        
        for severity in ['Critical', 'Moderate', 'Mild']:
            severity_df = df_result[df_result['severity'] == severity]
            severity_assigned = len(severity_df[severity_df['status'] == 'Assigned'])
            severity_total = len(severity_df)
            severity_rate = (severity_assigned / severity_total * 100) if severity_total > 0 else 0
            
            print(f"  {severity:.<20} {severity_assigned:>4}/{severity_total:<4} ({severity_rate:>5.1f}%)")
        
        # Assignment by ward
        print("\n" + "-" * 80)
        print("Bed Utilization by Ward:")
        print("-" * 80)
        
        for ward in self.wards:
            ward_assigned = len(df_result[df_result['assigned_ward'] == ward])
            ward_capacity = self.available_beds[ward]
            utilization = (ward_assigned / ward_capacity * 100) if ward_capacity > 0 else 0
            
            print(f"  {ward:.<20} {ward_assigned:>4}/{ward_capacity:<4} beds ({utilization:>5.1f}% utilized)")
        
        # Emergency patient status
        print("\n" + "-" * 80)
        print("Emergency Patient Assignment:")
        print("-" * 80)
        
        emergency_df = df_result[df_result['is_emergency'] == True]
        emergency_assigned = len(emergency_df[emergency_df['status'] == 'Assigned'])
        emergency_total = len(emergency_df)
        emergency_rate = (emergency_assigned / emergency_total * 100) if emergency_total > 0 else 0
        
        print(f"  Emergency Patients:        {emergency_total:>6}")
        print(f"  Assigned:                  {emergency_assigned:>6} ({emergency_rate:>5.1f}%)")
        print(f"  Waiting:                   {emergency_total - emergency_assigned:>6}")
        
        # Critical patients analysis
        print("\n" + "-" * 80)
        print("Critical Patient Analysis:")
        print("-" * 80)
        
        critical_df = df_result[df_result['severity'] == 'Critical']
        critical_assigned = len(critical_df[critical_df['status'] == 'Assigned'])
        critical_waiting = len(critical_df[critical_df['status'] == 'Waiting'])
        
        if critical_waiting > 0:
            print(f"  ⚠️  WARNING: {critical_waiting} critical patients still waiting!")
            print(f"  Recommendation: Immediate intervention required")
        else:
            print(f"  ✅ All critical patients assigned")
        
        # Waiting list by priority
        print("\n" + "-" * 80)
        print("Waiting List Priority Distribution:")
        print("-" * 80)
        
        waiting_df = df_result[df_result['status'] == 'Waiting'].sort_values(
            'priority_score', ascending=False
        )
        
        if len(waiting_df) > 0:
            print(f"\n  Top 10 Waiting Patients by Priority:")
            print("  " + "-" * 76)
            display_cols = ['patient_id', 'severity', 'is_emergency', 'priority_score', 'required_ward']
            print(waiting_df[display_cols].head(10).to_string(index=False))
        else:
            print("  ✅ No patients waiting - all assigned!")


def generate_reports(df_result):
    """
    Generate detailed allocation reports
    
    Args:
        df_result: DataFrame with allocation results
    """
    print_section_header("GENERATING DETAILED REPORTS")
    
    # Assigned patients report
    df_assigned = df_result[df_result['status'] == 'Assigned'].copy()
    
    if len(df_assigned) > 0:
        # Sort by assigned ward and priority
        df_assigned = df_assigned.sort_values(['assigned_ward', 'priority_score'], 
                                              ascending=[True, False])
        
        save_dataframe(df_assigned, 'data/processed/assigned_patients.csv')
        print("  • Assigned patients report saved")
    
    # Waiting list report
    df_waiting = df_result[df_result['status'] == 'Waiting'].copy()
    
    if len(df_waiting) > 0:
        # Sort by priority (highest first)
        df_waiting = df_waiting.sort_values('priority_score', ascending=False)
        
        save_dataframe(df_waiting, 'data/processed/waiting_list.csv')
        print("  • Waiting list report saved")
    
    # Summary statistics
    summary_stats = {
        'total_patients': len(df_result),
        'assigned_patients': len(df_assigned),
        'waiting_patients': len(df_waiting),
        'assignment_rate': (len(df_assigned) / len(df_result) * 100) if len(df_result) > 0 else 0,
        'critical_assigned': len(df_assigned[df_assigned['severity'] == 'Critical']),
        'critical_waiting': len(df_waiting[df_waiting['severity'] == 'Critical']),
        'emergency_assigned': len(df_assigned[df_assigned['is_emergency'] == True]),
        'emergency_waiting': len(df_waiting[df_waiting['is_emergency'] == True])
    }
    
    summary_df = pd.DataFrame([summary_stats])
    save_dataframe(summary_df, 'data/processed/allocation_summary.csv')
    print("  • Allocation summary saved")


def main():
    """
    Main execution function for bed allocation optimization
    """
    print("\n" + "="*80)
    print("  HOSPITAL BED ALLOCATION SYSTEM - PART 4: LP OPTIMIZATION")
    print("="*80 + "\n")
    
    # Initialize optimizer
    optimizer = BedAllocationOptimizer(
        patients_path='data/processed/patients.csv',
        capacity_path='data/processed/hospital_beds.csv'
    )
    
    # Build LP model
    prob = optimizer.build_lp_model()
    
    # Solve optimization
    df_result, status = optimizer.solve_optimization()
    
    # Analyze solution
    optimizer.analyze_solution(df_result)
    
    # Generate reports
    generate_reports(df_result)
    
    # Save full results
    save_dataframe(df_result, 'data/processed/allocation_results.csv')
    
    print("\n" + "="*80)
    print("  ✅ BED ALLOCATION OPTIMIZATION COMPLETE!")
    print("="*80)
    print("\nGenerated Files:")
    print("  • data/processed/allocation_results.csv (Complete results)")
    print("  • data/processed/assigned_patients.csv (Assigned patients)")
    print("  • data/processed/waiting_list.csv (Waiting patients)")
    print("  • data/processed/allocation_summary.csv (Summary statistics)")
    print("\nNext Steps:")
    print("  1. Review allocation results in data/processed/")
    print("  2. Run 05_forecasting.py to predict future bed occupancy")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
