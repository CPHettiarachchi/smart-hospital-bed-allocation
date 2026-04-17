"""
PART 6: Streamlit Dashboard for Hospital Bed Allocation System

Interactive dashboard to visualize:
- Current bed occupancy
- Patient queue and assignments
- Optimization results
- Forecasted bed availability
- Alert system

Author: Smart Hospital Bed Allocation System
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Page configuration
st.set_page_config(
    page_title="Hospital Bed Allocation Dashboard",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        padding: 1rem 0;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #1f77b4;
    }
    .alert-critical {
        background-color: #ffcccc;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ff0000;
    }
    .alert-warning {
        background-color: #fff3cd;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #ffc107;
    }
    .alert-good {
        background-color: #d4edda;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 5px solid #28a745;
    }
    </style>
    """, unsafe_allow_html=True)


@st.cache_data
def load_data():
    """
    Load all required datasets with caching
    """
    try:
        df_capacity = pd.read_csv('data/processed/hospital_beds.csv')
        df_allocation = pd.read_csv('data/processed/allocation_results.csv')
        df_forecast = pd.read_csv('data/processed/occupancy_forecast.csv')
        df_historical = pd.read_csv('data/processed/historical_occupancy.csv')
        
        # Convert datetime columns
        df_allocation['arrival_datetime'] = pd.to_datetime(df_allocation['arrival_datetime'])
        df_allocation['expected_discharge'] = pd.to_datetime(df_allocation['expected_discharge'])
        df_historical['date'] = pd.to_datetime(df_historical['date'])
        df_forecast['date'] = pd.to_datetime(df_forecast['date'])
        
        return df_capacity, df_allocation, df_forecast, df_historical
    except Exception as e:
        st.error(f"Error loading data: {e}")
        st.info("Please run scripts 01-05 first to generate the required data files.")
        return None, None, None, None


def calculate_current_occupancy(df_allocation, df_capacity):
    """
    Calculate current bed occupancy status
    """
    # Count assigned patients by ward
    assigned = df_allocation[df_allocation['status'] == 'Assigned']
    occupancy = assigned.groupby('assigned_ward').size().reset_index(name='occupied')
    
    # Merge with capacity data
    capacity_data = df_capacity[['ward_type', 'total_beds']].copy()
    capacity_data = capacity_data.rename(columns={'ward_type': 'assigned_ward'})
    
    result = capacity_data.merge(occupancy, on='assigned_ward', how='left')
    result['occupied'] = result['occupied'].fillna(0).astype(int)
    result['available'] = result['total_beds'] - result['occupied']
    result['occupancy_rate'] = (result['occupied'] / result['total_beds'] * 100).round(1)
    
    return result


def get_alert_status(occupancy_rate):
    """
    Determine alert status based on occupancy rate
    """
    if occupancy_rate >= 95:
        return "🔴 CRITICAL", "critical"
    elif occupancy_rate >= 85:
        return "⚠️ WARNING", "warning"
    elif occupancy_rate >= 70:
        return "🟡 MODERATE", "moderate"
    else:
        return "✅ GOOD", "good"


def display_header():
    """
    Display dashboard header
    """
    st.markdown('<h1 class="main-header">🏥 Hospital Bed Allocation Dashboard</h1>', 
                unsafe_allow_html=True)
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.info("📊 Real-time Bed Monitoring")
    with col2:
        st.info("🎯 Optimization Engine Active")
    with col3:
        st.info("📈 Predictive Analytics")


def display_summary_metrics(df_allocation, df_capacity, df_occupancy):
    """
    Display key summary metrics
    """
    st.markdown("### 📊 Key Performance Indicators")
    
    col1, col2, col3, col4 = st.columns(4)
    
    # Total patients
    total_patients = len(df_allocation)
    assigned_patients = len(df_allocation[df_allocation['status'] == 'Assigned'])
    waiting_patients = total_patients - assigned_patients
    
    with col1:
        st.metric(
            label="Total Patients",
            value=total_patients,
            delta=f"{assigned_patients} assigned"
        )
    
    with col2:
        assignment_rate = (assigned_patients / total_patients * 100) if total_patients > 0 else 0
        st.metric(
            label="Assignment Rate",
            value=f"{assignment_rate:.1f}%",
            delta=f"{waiting_patients} waiting"
        )
    
    with col3:
        total_capacity = df_capacity['total_beds'].sum()
        total_occupied = df_occupancy['occupied'].sum()
        overall_occupancy = (total_occupied / total_capacity * 100) if total_capacity > 0 else 0
        st.metric(
            label="Overall Occupancy",
            value=f"{overall_occupancy:.1f}%",
            delta=f"{total_occupied}/{total_capacity} beds"
        )
    
    with col4:
        critical_waiting = len(df_allocation[
            (df_allocation['severity'] == 'Critical') & 
            (df_allocation['status'] == 'Waiting')
        ])
        st.metric(
            label="Critical Patients Waiting",
            value=critical_waiting,
            delta="Requires immediate attention" if critical_waiting > 0 else "All assigned"
        )


def display_bed_occupancy(df_occupancy, df_capacity):
    """
    Display current bed occupancy by ward
    """
    st.markdown("### 🛏️ Current Bed Occupancy by Ward")
    
    for _, row in df_occupancy.iterrows():
        ward = row['assigned_ward']
        occupied = row['occupied']
        total = row['total_beds']
        available = row['available']
        occupancy_rate = row['occupancy_rate']
        
        alert_text, alert_level = get_alert_status(occupancy_rate)
        
        col1, col2 = st.columns([3, 1])
        
        with col1:
            st.markdown(f"#### {ward} Ward")
            
            # Progress bar
            progress_color = {
                'good': 'normal',
                'moderate': 'normal', 
                'warning': 'normal',
                'critical': 'normal'
            }
            
            st.progress(occupancy_rate / 100)
            
            st.markdown(f"""
                **Occupied:** {occupied} / {total} beds ({occupancy_rate:.1f}%)  
                **Available:** {available} beds  
                **Status:** {alert_text}
            """)
        
        with col2:
            if alert_level == 'critical':
                st.markdown(f'<div class="alert-critical"><h3>🔴 {occupancy_rate:.1f}%</h3></div>', 
                           unsafe_allow_html=True)
            elif alert_level == 'warning':
                st.markdown(f'<div class="alert-warning"><h3>⚠️ {occupancy_rate:.1f}%</h3></div>', 
                           unsafe_allow_html=True)
            else:
                st.markdown(f'<div class="alert-good"><h3>✅ {occupancy_rate:.1f}%</h3></div>', 
                           unsafe_allow_html=True)
        
        st.divider()


def display_patient_queue(df_allocation):
    """
    Display current patient queue
    """
    st.markdown("### 👥 Patient Queue Status")
    
    tab1, tab2, tab3 = st.tabs(["Waiting List", "Assigned Patients", "All Patients"])
    
    with tab1:
        waiting = df_allocation[df_allocation['status'] == 'Waiting'].sort_values(
            'priority_score', ascending=False
        )
        
        if len(waiting) > 0:
            st.markdown(f"**{len(waiting)} patients waiting for bed assignment**")
            
            display_cols = [
                'patient_id', 'severity', 'required_ward', 
                'is_emergency', 'priority_score', 'arrival_datetime'
            ]
            
            st.dataframe(
                waiting[display_cols].head(20),
                use_container_width=True,
                hide_index=True
            )
        else:
            st.success("✅ No patients waiting - all assigned!")
    
    with tab2:
        assigned = df_allocation[df_allocation['status'] == 'Assigned'].sort_values(
            'assigned_ward'
        )
        
        st.markdown(f"**{len(assigned)} patients assigned to beds**")
        
        display_cols = [
            'patient_id', 'assigned_ward', 'severity', 
            'expected_los_days', 'expected_discharge'
        ]
        
        st.dataframe(
            assigned[display_cols].head(20),
            use_container_width=True,
            hide_index=True
        )
    
    with tab3:
        display_cols = [
            'patient_id', 'status', 'severity', 'required_ward',
            'assigned_ward', 'is_emergency', 'arrival_datetime'
        ]
        
        st.dataframe(
            df_allocation[display_cols].head(50),
            use_container_width=True,
            hide_index=True
        )


def display_allocation_analytics(df_allocation):
    """
    Display allocation analytics and charts
    """
    st.markdown("### 📈 Allocation Analytics")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("#### Assignment Rate by Severity")
        
        severity_stats = df_allocation.groupby('severity').agg({
            'patient_id': 'count',
            'status': lambda x: (x == 'Assigned').sum()
        }).reset_index()
        severity_stats.columns = ['Severity', 'Total', 'Assigned']
        severity_stats['Assignment_Rate'] = (
            severity_stats['Assigned'] / severity_stats['Total'] * 100
        ).round(1)
        
        fig, ax = plt.subplots(figsize=(8, 5))
        x = range(len(severity_stats))
        ax.bar(x, severity_stats['Assignment_Rate'], color=['#ff6b6b', '#feca57', '#48dbfb'])
        ax.set_xticks(x)
        ax.set_xticklabels(severity_stats['Severity'])
        ax.set_ylabel('Assignment Rate (%)')
        ax.set_title('Assignment Success Rate by Severity Level')
        ax.set_ylim(0, 100)
        ax.grid(axis='y', alpha=0.3)
        
        for i, v in enumerate(severity_stats['Assignment_Rate']):
            ax.text(i, v + 2, f'{v:.1f}%', ha='center', va='bottom', fontweight='bold')
        
        st.pyplot(fig)
        plt.close()
    
    with col2:
        st.markdown("#### Patient Distribution by Ward")
        
        assigned = df_allocation[df_allocation['status'] == 'Assigned']
        ward_dist = assigned['assigned_ward'].value_counts()
        
        fig, ax = plt.subplots(figsize=(8, 5))
        colors = ['#3498db', '#2ecc71', '#e74c3c']
        ward_dist.plot(kind='pie', ax=ax, autopct='%1.1f%%', colors=colors, startangle=90)
        ax.set_ylabel('')
        ax.set_title('Patient Distribution Across Wards')
        
        st.pyplot(fig)
        plt.close()


def display_forecast(df_forecast, df_historical):
    """
    Display occupancy forecast
    """
    st.markdown("### 🔮 7-Day Occupancy Forecast")
    
    wards = df_forecast['ward'].unique()
    
    for ward in wards:
        st.markdown(f"#### {ward} Ward Forecast")
        
        # Get historical and forecast data for this ward
        hist_ward = df_historical[df_historical['ward'] == ward].tail(14)  # Last 14 days
        forecast_ward = df_forecast[df_forecast['ward'] == ward]
        
        # Create plot
        fig, ax = plt.subplots(figsize=(12, 4))
        
        # Historical
        ax.plot(hist_ward['date'], hist_ward['occupied_beds'],
               marker='o', linewidth=2, label='Historical', color='steelblue')
        
        # Forecast
        ax.plot(forecast_ward['date'], forecast_ward['forecasted_occupied'],
               marker='s', linewidth=2, linestyle='--', label='Forecast', color='coral')
        
        # Capacity line
        capacity = forecast_ward['total_capacity'].iloc[0]
        ax.axhline(y=capacity, color='red', linestyle='--', alpha=0.5, 
                  label=f'Total Capacity ({capacity})')
        
        # 85% threshold
        threshold = capacity * 0.85
        ax.axhline(y=threshold, color='orange', linestyle='--', alpha=0.5,
                  label=f'85% Threshold ({threshold:.0f})')
        
        ax.set_xlabel('Date')
        ax.set_ylabel('Occupied Beds')
        ax.set_title(f'{ward} Ward - Historical & Forecast')
        ax.legend(loc='best')
        ax.grid(True, alpha=0.3)
        plt.xticks(rotation=45, ha='right')
        
        st.pyplot(fig)
        plt.close()
        
        # Forecast summary
        avg_forecast = forecast_ward['forecasted_occupancy_rate'].mean()
        max_forecast = forecast_ward['forecasted_occupancy_rate'].max()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Average Forecast", f"{avg_forecast:.1f}%")
        with col2:
            st.metric("Peak Forecast", f"{max_forecast:.1f}%")
        with col3:
            min_available = forecast_ward['forecasted_available'].min()
            st.metric("Min Available Beds", f"{min_available:.0f}")
        
        st.divider()


def display_alerts(df_occupancy, df_forecast):
    """
    Display system alerts and recommendations
    """
    st.markdown("### 🚨 System Alerts & Recommendations")
    
    alerts = []
    
    # Check current occupancy
    for _, row in df_occupancy.iterrows():
        ward = row['assigned_ward']
        rate = row['occupancy_rate']
        
        if rate >= 95:
            alerts.append({
                'level': 'critical',
                'message': f"🔴 CRITICAL: {ward} ward at {rate:.1f}% capacity - Activate surge protocols"
            })
        elif rate >= 85:
            alerts.append({
                'level': 'warning',
                'message': f"⚠️ WARNING: {ward} ward at {rate:.1f}% capacity - Prepare for high demand"
            })
    
    # Check forecast
    for ward in df_forecast['ward'].unique():
        ward_forecast = df_forecast[df_forecast['ward'] == ward]
        max_forecast = ward_forecast['forecasted_occupancy_rate'].max()
        
        if max_forecast >= 90:
            alerts.append({
                'level': 'warning',
                'message': f"⚠️ FORECAST: {ward} ward expected to reach {max_forecast:.1f}% in next 7 days"
            })
    
    if alerts:
        # Sort by level (critical first)
        alerts_df = pd.DataFrame(alerts)
        alerts_df['priority'] = alerts_df['level'].map({'critical': 1, 'warning': 2})
        alerts_df = alerts_df.sort_values('priority')
        
        for _, alert in alerts_df.iterrows():
            if alert['level'] == 'critical':
                st.error(alert['message'])
            else:
                st.warning(alert['message'])
    else:
        st.success("✅ All systems operating normally - No critical alerts")
    
    # Recommendations
    st.markdown("#### 💡 Operational Recommendations")
    st.markdown("""
    - **Discharge Planning:** Review patients approaching discharge dates
    - **Capacity Management:** Monitor ICU capacity closely for critical patients
    - **Resource Allocation:** Ensure adequate staffing for forecasted demand
    - **Emergency Preparedness:** Maintain surge capacity protocols
    """)


def main():
    """
    Main dashboard application
    """
    # Display header
    display_header()
    
    # Load data
    df_capacity, df_allocation, df_forecast, df_historical = load_data()
    
    if df_capacity is None:
        st.stop()
    
    # Calculate current occupancy
    df_occupancy = calculate_current_occupancy(df_allocation, df_capacity)
    
    # Sidebar
    st.sidebar.title("🎛️ Dashboard Controls")
    
    view_option = st.sidebar.radio(
        "Select View",
        ["Overview", "Bed Occupancy", "Patient Queue", "Analytics", "Forecast", "Alerts"]
    )
    
    st.sidebar.divider()
    
    st.sidebar.markdown("### System Information")
    st.sidebar.info(f"""
    **Last Updated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  
    **Total Beds:** {df_capacity['total_beds'].sum()}  
    **Active Patients:** {len(df_allocation)}  
    **Forecast Period:** 7 days
    """)
    
    # Auto-refresh option
    auto_refresh = st.sidebar.checkbox("Auto-refresh (60s)", value=False)
    if auto_refresh:
        st.sidebar.info("Dashboard will refresh every 60 seconds")
        import time
        time.sleep(60)
        st.rerun()
    
    # Main content based on selection
    if view_option == "Overview":
        display_summary_metrics(df_allocation, df_capacity, df_occupancy)
        st.divider()
        display_bed_occupancy(df_occupancy, df_capacity)
        st.divider()
        display_alerts(df_occupancy, df_forecast)
    
    elif view_option == "Bed Occupancy":
        display_summary_metrics(df_allocation, df_capacity, df_occupancy)
        st.divider()
        display_bed_occupancy(df_occupancy, df_capacity)
    
    elif view_option == "Patient Queue":
        display_patient_queue(df_allocation)
    
    elif view_option == "Analytics":
        display_allocation_analytics(df_allocation)
    
    elif view_option == "Forecast":
        display_forecast(df_forecast, df_historical)
    
    elif view_option == "Alerts":
        display_alerts(df_occupancy, df_forecast)
    
    # Footer
    st.divider()
    st.markdown("""
    <div style='text-align: center; color: #666; padding: 2rem;'>
        <p>🏥 Smart Hospital Bed Allocation & Capacity Optimization System</p>
        <p>Powered by Linear Programming & Machine Learning | Built with Streamlit</p>
    </div>
    """, unsafe_allow_html=True)


if __name__ == "__main__":
    main()
