"""
PART 5: Hospital Bed Occupancy Forecasting

This script builds a forecasting model to predict future bed availability.
Uses time series analysis to help with capacity planning.

Methods:
- Time series decomposition
- ARIMA modeling (if sufficient data)
- Simple moving average and trend analysis
- 7-day ahead forecasting

Author: Smart Hospital Bed Allocation System
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
import warnings
warnings.filterwarnings('ignore')

# Try importing statsmodels for ARIMA (optional)
try:
    from statsmodels.tsa.arima.model import ARIMA
    from statsmodels.tsa.seasonal import seasonal_decompose
    STATSMODELS_AVAILABLE = True
except:
    STATSMODELS_AVAILABLE = False
    print("⚠️  statsmodels not available - using simpler forecasting methods")

# Import utility functions
import sys
sys.path.append('.')
from utils import (
    print_section_header,
    save_dataframe
)


class BedOccupancyForecaster:
    """
    Forecast future bed occupancy using historical data
    """
    
    def __init__(self, 
                 patients_path='data/processed/allocation_results.csv',
                 capacity_path='data/processed/hospital_beds.csv'):
        """
        Initialize the forecaster
        
        Args:
            patients_path: Path to patient allocation data
            capacity_path: Path to hospital capacity data
        """
        # Load data
        self.df_patients = pd.read_csv(patients_path)
        self.df_capacity = pd.read_csv(capacity_path)
        
        # Convert datetime columns
        self.df_patients['arrival_datetime'] = pd.to_datetime(self.df_patients['arrival_datetime'])
        self.df_patients['expected_discharge'] = pd.to_datetime(self.df_patients['expected_discharge'])
        
        # Get capacity info
        self.total_capacity = {}
        for _, row in self.df_capacity.iterrows():
            self.total_capacity[row['ward_type']] = row['total_beds']
        
        print("✅ Data loaded successfully")
        print(f"   Total patients: {len(self.df_patients)}")
        print(f"   Wards: {list(self.total_capacity.keys())}")
    
    
    def generate_historical_occupancy(self, simulation_days=30):
        """
        Generate daily occupancy time series from patient data
        
        Args:
            simulation_days: Number of days to simulate
        
        Returns:
            DataFrame with daily occupancy by ward
        """
        print_section_header("GENERATING HISTORICAL OCCUPANCY DATA")
        
        # Determine date range
        min_date = self.df_patients['arrival_datetime'].min().date()
        max_date = self.df_patients['expected_discharge'].max().date()
        
        print(f"Simulation Period: {min_date} to {max_date}")
        
        # Create date range
        date_range = pd.date_range(start=min_date, end=max_date, freq='D')
        
        # Initialize occupancy dictionary
        occupancy_data = []
        
        for current_date in date_range:
            current_dt = pd.Timestamp(current_date)
            
            # Count occupied beds for each ward on this date
            for ward in self.total_capacity.keys():
                # Patients in this ward who arrived before current date and haven't discharged yet
                occupied = len(self.df_patients[
                    (self.df_patients['assigned_ward'] == ward) &
                    (self.df_patients['arrival_datetime'] <= current_dt) &
                    (self.df_patients['expected_discharge'] > current_dt)
                ])
                
                occupancy_data.append({
                    'date': current_date,
                    'ward': ward,
                    'occupied_beds': occupied,
                    'total_beds': self.total_capacity[ward],
                    'available_beds': self.total_capacity[ward] - occupied,
                    'occupancy_rate': (occupied / self.total_capacity[ward] * 100) if self.total_capacity[ward] > 0 else 0
                })
        
        df_occupancy = pd.DataFrame(occupancy_data)
        
        print(f"✅ Generated {len(df_occupancy)} daily occupancy records")
        
        return df_occupancy
    
    
    def visualize_historical_occupancy(self, df_occupancy):
        """
        Create visualizations of historical occupancy trends
        
        Args:
            df_occupancy: DataFrame with historical occupancy
        """
        print("\n📊 Creating occupancy visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        
        # Plot 1: Occupancy rate by ward over time
        ax1 = axes[0, 0]
        for ward in self.total_capacity.keys():
            ward_data = df_occupancy[df_occupancy['ward'] == ward]
            ax1.plot(ward_data['date'], ward_data['occupancy_rate'], 
                    marker='o', label=ward, linewidth=2, markersize=3)
        
        ax1.set_xlabel('Date', fontsize=11)
        ax1.set_ylabel('Occupancy Rate (%)', fontsize=11)
        ax1.set_title('Bed Occupancy Rate by Ward', fontsize=12, fontweight='bold')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.axhline(y=85, color='red', linestyle='--', alpha=0.5, label='Critical Threshold (85%)')
        
        # Plot 2: Total hospital occupancy
        ax2 = axes[0, 1]
        total_occupancy = df_occupancy.groupby('date').agg({
            'occupied_beds': 'sum',
            'total_beds': 'sum'
        }).reset_index()
        total_occupancy['total_occupancy_rate'] = (
            total_occupancy['occupied_beds'] / total_occupancy['total_beds'] * 100
        )
        
        ax2.plot(total_occupancy['date'], total_occupancy['total_occupancy_rate'],
                color='navy', linewidth=2.5, marker='o', markersize=4)
        ax2.fill_between(total_occupancy['date'], 0, total_occupancy['total_occupancy_rate'],
                        alpha=0.3, color='steelblue')
        ax2.set_xlabel('Date', fontsize=11)
        ax2.set_ylabel('Overall Occupancy Rate (%)', fontsize=11)
        ax2.set_title('Total Hospital Occupancy Rate', fontsize=12, fontweight='bold')
        ax2.grid(True, alpha=0.3)
        ax2.axhline(y=70, color='green', linestyle='--', alpha=0.5, label='Target (70%)')
        ax2.axhline(y=85, color='orange', linestyle='--', alpha=0.5, label='Warning (85%)')
        ax2.axhline(y=95, color='red', linestyle='--', alpha=0.5, label='Critical (95%)')
        ax2.legend()
        
        # Plot 3: Occupied beds by ward (stacked area)
        ax3 = axes[1, 0]
        pivot_data = df_occupancy.pivot(index='date', columns='ward', values='occupied_beds')
        pivot_data.plot(kind='area', stacked=True, ax=ax3, alpha=0.7)
        ax3.set_xlabel('Date', fontsize=11)
        ax3.set_ylabel('Number of Occupied Beds', fontsize=11)
        ax3.set_title('Occupied Beds by Ward (Stacked)', fontsize=12, fontweight='bold')
        ax3.legend(title='Ward')
        ax3.grid(True, alpha=0.3)
        
        # Plot 4: Available beds over time
        ax4 = axes[1, 1]
        for ward in self.total_capacity.keys():
            ward_data = df_occupancy[df_occupancy['ward'] == ward]
            ax4.plot(ward_data['date'], ward_data['available_beds'],
                    marker='s', label=ward, linewidth=2, markersize=3)
        
        ax4.set_xlabel('Date', fontsize=11)
        ax4.set_ylabel('Available Beds', fontsize=11)
        ax4.set_title('Available Bed Capacity by Ward', fontsize=12, fontweight='bold')
        ax4.legend()
        ax4.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('outputs/plots/occupancy_historical_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Historical occupancy plots saved to outputs/plots/occupancy_historical_analysis.png")
    
    
    def forecast_occupancy_simple(self, df_occupancy, forecast_days=7):
        """
        Simple forecasting using moving average and linear trend
        
        Args:
            df_occupancy: Historical occupancy data
            forecast_days: Number of days to forecast ahead
        
        Returns:
            DataFrame with forecasted occupancy
        """
        print_section_header("FORECASTING FUTURE BED OCCUPANCY")
        
        print(f"Forecast Period: Next {forecast_days} days")
        print("Method: Moving Average + Linear Trend")
        
        forecasts = []
        
        for ward in self.total_capacity.keys():
            ward_data = df_occupancy[df_occupancy['ward'] == ward].sort_values('date')
            
            # Extract time series
            occupancy_series = ward_data['occupied_beds'].values
            dates = ward_data['date'].values
            
            # Calculate 7-day moving average
            window_size = min(7, len(occupancy_series))
            recent_avg = occupancy_series[-window_size:].mean()
            
            # Fit linear trend to last 14 days (or all available data if less)
            trend_window = min(14, len(occupancy_series))
            recent_data = occupancy_series[-trend_window:]
            X_trend = np.arange(len(recent_data)).reshape(-1, 1)
            y_trend = recent_data
            
            # Linear regression for trend
            model = LinearRegression()
            model.fit(X_trend, y_trend)
            
            # Generate forecasts
            last_date = pd.Timestamp(dates[-1])
            
            for day in range(1, forecast_days + 1):
                forecast_date = last_date + timedelta(days=day)
                
                # Predict using linear trend
                X_forecast = np.array([[len(recent_data) + day - 1]])
                trend_forecast = model.predict(X_forecast)[0]
                
                # Combine moving average and trend (weighted)
                forecast_value = 0.5 * recent_avg + 0.5 * trend_forecast
                
                # Clip to valid range
                forecast_value = np.clip(forecast_value, 0, self.total_capacity[ward])
                
                forecasts.append({
                    'date': forecast_date.date(),
                    'ward': ward,
                    'forecasted_occupied': round(forecast_value),
                    'forecasted_available': self.total_capacity[ward] - round(forecast_value),
                    'total_capacity': self.total_capacity[ward],
                    'forecasted_occupancy_rate': (forecast_value / self.total_capacity[ward] * 100) if self.total_capacity[ward] > 0 else 0,
                    'forecast_method': 'MA+Trend'
                })
        
        df_forecast = pd.DataFrame(forecasts)
        
        print(f"✅ Generated {len(df_forecast)} forecast records")
        
        return df_forecast
    
    
    def visualize_forecast(self, df_historical, df_forecast):
        """
        Visualize historical data with forecasts
        
        Args:
            df_historical: Historical occupancy data
            df_forecast: Forecasted occupancy data
        """
        print("\n📊 Creating forecast visualizations...")
        
        fig, axes = plt.subplots(2, 2, figsize=(16, 10))
        axes = axes.ravel()
        
        wards = list(self.total_capacity.keys())
        
        for idx, ward in enumerate(wards):
            ax = axes[idx]
            
            # Historical data
            hist_data = df_historical[df_historical['ward'] == ward]
            ax.plot(hist_data['date'], hist_data['occupied_beds'],
                   color='steelblue', linewidth=2, marker='o', markersize=4,
                   label='Historical')
            
            # Forecast data
            forecast_data = df_forecast[df_forecast['ward'] == ward]
            ax.plot(forecast_data['date'], forecast_data['forecasted_occupied'],
                   color='coral', linewidth=2, marker='s', markersize=5,
                   linestyle='--', label='Forecast')
            
            # Capacity line
            ax.axhline(y=self.total_capacity[ward], color='red', linestyle='--',
                      alpha=0.5, label=f'Capacity ({self.total_capacity[ward]})')
            
            # 85% threshold
            threshold_85 = self.total_capacity[ward] * 0.85
            ax.axhline(y=threshold_85, color='orange', linestyle='--',
                      alpha=0.5, label=f'85% Threshold')
            
            ax.set_xlabel('Date', fontsize=11)
            ax.set_ylabel('Occupied Beds', fontsize=11)
            ax.set_title(f'{ward} Ward - Occupancy Forecast', fontsize=12, fontweight='bold')
            ax.legend()
            ax.grid(True, alpha=0.3)
            
            # Rotate x-axis labels
            plt.setp(ax.xaxis.get_majorticklabels(), rotation=45, ha='right')
        
        # If we have fewer than 4 wards, hide extra subplot
        for idx in range(len(wards), 4):
            axes[idx].axis('off')
        
        plt.tight_layout()
        plt.savefig('outputs/plots/occupancy_forecast.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Forecast plots saved to outputs/plots/occupancy_forecast.png")
    
    
    def generate_forecast_summary(self, df_forecast):
        """
        Generate summary of forecast insights
        
        Args:
            df_forecast: Forecasted occupancy data
        """
        print_section_header("FORECAST SUMMARY & RECOMMENDATIONS")
        
        print("7-Day Ahead Forecast Summary:")
        print("-" * 80)
        
        for ward in self.total_capacity.keys():
            ward_forecast = df_forecast[df_forecast['ward'] == ward]
            
            avg_occupancy = ward_forecast['forecasted_occupancy_rate'].mean()
            max_occupancy = ward_forecast['forecasted_occupancy_rate'].max()
            min_available = ward_forecast['forecasted_available'].min()
            
            print(f"\n{ward} Ward:")
            print(f"  Average forecasted occupancy: {avg_occupancy:.1f}%")
            print(f"  Peak forecasted occupancy: {max_occupancy:.1f}%")
            print(f"  Minimum available beds: {min_available:.0f}")
            
            # Alert status
            if max_occupancy >= 95:
                print(f"  🔴 CRITICAL: Expected to exceed 95% capacity")
                print(f"     Recommendation: Activate surge capacity protocols")
            elif max_occupancy >= 85:
                print(f"  ⚠️  WARNING: Expected to exceed 85% capacity")
                print(f"     Recommendation: Prepare for high occupancy, review discharge planning")
            elif avg_occupancy >= 70:
                print(f"  🟡 MODERATE: Operating at target capacity")
                print(f"     Recommendation: Monitor closely, maintain current operations")
            else:
                print(f"  ✅ GOOD: Sufficient capacity expected")
                print(f"     Recommendation: Normal operations")
        
        # Overall hospital forecast
        print("\n" + "-" * 80)
        print("Overall Hospital Forecast:")
        print("-" * 80)
        
        daily_totals = df_forecast.groupby('date').agg({
            'forecasted_occupied': 'sum',
            'total_capacity': 'sum'
        }).reset_index()
        
        daily_totals['total_occupancy_rate'] = (
            daily_totals['forecasted_occupied'] / daily_totals['total_capacity'] * 100
        )
        
        print(f"  Average overall occupancy: {daily_totals['total_occupancy_rate'].mean():.1f}%")
        print(f"  Peak overall occupancy: {daily_totals['total_occupancy_rate'].max():.1f}%")
        
        # Critical days
        critical_days = daily_totals[daily_totals['total_occupancy_rate'] >= 85]
        if len(critical_days) > 0:
            print(f"\n  ⚠️  {len(critical_days)} days expected to exceed 85% occupancy:")
            for _, row in critical_days.iterrows():
                print(f"     • {row['date']}: {row['total_occupancy_rate']:.1f}%")


def main():
    """
    Main execution function for occupancy forecasting
    """
    print("\n" + "="*80)
    print("  HOSPITAL BED ALLOCATION SYSTEM - PART 5: OCCUPANCY FORECASTING")
    print("="*80 + "\n")
    
    # Initialize forecaster
    forecaster = BedOccupancyForecaster(
        patients_path='data/processed/allocation_results.csv',
        capacity_path='data/processed/hospital_beds.csv'
    )
    
    # Generate historical occupancy data
    df_occupancy = forecaster.generate_historical_occupancy(simulation_days=30)
    
    # Visualize historical occupancy
    forecaster.visualize_historical_occupancy(df_occupancy)
    
    # Generate forecasts
    df_forecast = forecaster.forecast_occupancy_simple(df_occupancy, forecast_days=7)
    
    # Visualize forecasts
    forecaster.visualize_forecast(df_occupancy, df_forecast)
    
    # Generate summary
    forecaster.generate_forecast_summary(df_forecast)
    
    # Save results
    save_dataframe(df_occupancy, 'data/processed/historical_occupancy.csv')
    save_dataframe(df_forecast, 'data/processed/occupancy_forecast.csv')
    
    print("\n" + "="*80)
    print("  ✅ OCCUPANCY FORECASTING COMPLETE!")
    print("="*80)
    print("\nGenerated Files:")
    print("  • data/processed/historical_occupancy.csv")
    print("  • data/processed/occupancy_forecast.csv")
    print("  • outputs/plots/occupancy_historical_analysis.png")
    print("  • outputs/plots/occupancy_forecast.png")
    print("\nNext Steps:")
    print("  1. Review forecast results and visualizations")
    print("  2. Run app.py to launch the Streamlit dashboard")
    print("="*80 + "\n")


if __name__ == "__main__":
    main()
