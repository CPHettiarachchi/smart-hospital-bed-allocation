# Smart Hospital Bed Allocation & Capacity Optimization System

An internship-grade data science project that optimizes hospital bed allocation using Linear Programming, generates realistic patient data, and forecasts future bed occupancy using machine learning.

## Project Overview

This system demonstrates how operations research and data science can be applied to solve real-world healthcare capacity management challenges. It's designed for **public hospitals** and emphasizes explainability, realism, and practical applicability.

### Key Features

**Real Data-Driven**: Uses actual hospital Length of Stay (LOS) distributions  
**Synthetic Patient Generation**: Creates realistic patient arrival simulations  
**Linear Programming Optimization**: Optimally assigns patients to beds using PuLP  
**Predictive Analytics**: Forecasts 7-day ahead bed occupancy  
**Interactive Dashboard**: Real-time monitoring via Streamlit  
**Complete Pipeline**: End-to-end from data to deployment  

---

## Dataset

**Source**: [Hospital Length of Stay Dataset (Microsoft)](https://www.kaggle.com/datasets/aayushchou/hospital-length-of-stay-dataset-microsoft)

**Usage in this project**:
- Learn realistic LOS distributions
- Inform patient generation parameters
- Support occupancy forecasting

**Note**: Patient-level bed assignment data is synthetically generated for privacy compliance.

---

## Project Structure

```
hospital-bed-allocation/
│
├── data/
│   ├── raw/
│   │   └── LengthOfStay.csv              # Download from Kaggle
│   └── processed/
│       ├── los_cleaned.csv               # Cleaned LOS data
│       ├── patients.csv                  # Generated patients
│       ├── hospital_beds.csv             # Hospital capacity
│       ├── allocation_results.csv        # Optimization results
│       ├── historical_occupancy.csv      # Historical occupancy
│       └── occupancy_forecast.csv        # 7-day forecast
│
├── outputs/
│   ├── plots/                            # Generated visualizations
│   └── reports/                          # Analysis reports
│
├── utils.py                              # Helper functions
├── 01_data_exploration.py                # Part 1: EDA
├── 02_patient_generator.py               # Part 2: Synthetic data
├── 03_hospital_capacity.py               # Part 3: Capacity config
├── 04_bed_allocation.py                  # Part 4: LP optimization
├── 05_forecasting.py                     # Part 5: ML forecasting
├── app.py                                # Part 6: Streamlit dashboard
│
├── requirements.txt                      # Python dependencies
└── README.md                             # This file
```

---

## Getting Started

### Prerequisites

- Python 3.8 or higher
- VS Code (recommended) or any Python IDE
- Basic understanding of data science and optimization

### Installation

1. **Clone or download this project**

```bash
cd hospital-bed-allocation
```

2. **Create a virtual environment** (recommended)

```bash
python -m venv venv

# Activate on Windows
venv\Scripts\activate

# Activate on Mac/Linux
source venv/bin/activate
```

3. **Install dependencies**

```bash
pip install -r requirements.txt
```

4. **Download the dataset**

- Visit: https://www.kaggle.com/datasets/aayushchou/hospital-length-of-stay-dataset-microsoft
- Download `LengthOfStay.csv`
- Place it in `data/raw/LengthOfStay.csv`

---

## 📖 Step-by-Step Execution Guide

### Step 1: Data Exploration & Preprocessing

Analyze the LOS dataset, clean missing values, and understand distributions.

```bash
python 01_data_exploration.py
```

**Outputs**:
- `data/processed/los_cleaned.csv`
- `outputs/plots/los_comprehensive_analysis.png`
- `outputs/reports/data_exploration_insights.txt`

**What to expect**: Summary statistics, distribution plots, and data quality report.

---

### Step 2: Generate Synthetic Patients

Create realistic patient arrival data based on LOS distributions.

```bash
python 02_patient_generator.py
```

**Outputs**:
- `data/processed/patients.csv`

**Generated Features**:
- Patient ID
- Arrival datetime
- Age & Gender
- Severity (Critical/Moderate/Mild)
- Required ward (ICU/General/Isolation)
- Expected LOS
- Emergency status

**Default**: 500 patients over 30 days (configurable in script)

---

### Step 3: Configure Hospital Capacity

Define hospital bed capacity for different wards.

```bash
python 03_hospital_capacity.py
```

**Outputs**:
- `data/processed/hospital_beds.csv`
- `data/processed/ward_metadata.csv`

**Default Configuration** (Medium Hospital):
- **Total Beds**: 400
- **ICU**: 12% (48 beds)
- **General**: 73% (292 beds)
- **Isolation**: 15% (60 beds)

*You can modify hospital size in the script: 'small', 'medium', or 'large'*

---

### Step 4: Optimize Bed Allocation (Linear Programming)

Use PuLP to optimally assign patients to available beds.

```bash
python 04_bed_allocation.py
```

**Outputs**:
- `data/processed/allocation_results.csv`
- `data/processed/assigned_patients.csv`
- `data/processed/waiting_list.csv`
- `data/processed/allocation_summary.csv`

**Optimization Objectives**:
- Maximize total priority score (severity + emergency + waiting time)
- Minimize unassigned critical patients
- Respect capacity constraints

**Constraints**:
- Each patient → max 1 ward
- Ward capacity limits
- Isolation requirements

---

### Step 5: Forecast Bed Occupancy

Predict 7-day ahead bed occupancy using time series forecasting.

```bash
python 05_forecasting.py
```

**Outputs**:
- `data/processed/historical_occupancy.csv`
- `data/processed/occupancy_forecast.csv`
- `outputs/plots/occupancy_historical_analysis.png`
- `outputs/plots/occupancy_forecast.png`

**Methods**:
- Moving average + linear trend
- Daily occupancy simulation
- Ward-level forecasts

---

### Step 6: Launch Dashboard

Interactive Streamlit dashboard for real-time monitoring.

```bash
streamlit run app.py
```

**Dashboard Features**:
- 📊 Current bed occupancy by ward
- 👥 Patient queue (waiting & assigned)
- 📈 Allocation analytics
- 🔮 7-day occupancy forecast
- 🚨 Alert system (Green/Yellow/Red)

The dashboard will open in your browser at `http://localhost:8501`

---

## Technical Concepts Explained

### 1. Linear Programming (LP)

**Problem Formulation**:

- **Decision Variable**: `x[patient, ward]` = 1 if patient assigned to ward, 0 otherwise
- **Objective**: Maximize Σ (priority_score × x[patient, ward])
- **Constraints**:
  - Each patient assigned to ≤ 1 ward
  - Ward capacity limits
  - Ward-specific requirements

**Why LP?**: Guarantees optimal solution for bed allocation under given constraints.

### 2. Priority Scoring

Patients are prioritized based on:

```python
Priority Score = Base Severity Score + Emergency Bonus + Waiting Time Score

Severity Scores:
- Critical: 100
- Moderate: 50
- Mild: 20

Emergency Bonus: +30
Waiting Time Score: 0-20 (normalized)
```

### 3. Time Series Forecasting

**Approach**: Hybrid moving average + linear trend

```python
Forecast[t] = 0.5 × Moving_Avg + 0.5 × Linear_Trend[t]
```

**Why this method?**: 
- Simple and interpretable
- Works well with limited historical data
- Suitable for short-term forecasts (7 days)

---

## Key Assumptions

### Patient Generation:
- **Severity Distribution**: 15% Critical, 45% Moderate, 40% Mild
- **Isolation Need**: 10% of all patients
- **Emergency Rates**: 90% Critical, 40% Moderate, 10% Mild
- **Arrival Pattern**: 70% day shift, 30% night shift

### Hospital Configuration:
- **Initial Occupancy**: ICU 75%, General 70%, Isolation 30%
- **Capacity Ratios**: Based on WHO recommendations
- **Alert Thresholds**: 85% (Warning), 95% (Critical)

---

## 🔍 Sample Results

After running all scripts, you should see:

### Allocation Summary:
```
Total Patients: 500
Successfully Assigned: ~450 (90%)
Still Waiting: ~50 (10%)

Critical Patients:
- Total: 75
- Assigned: 75 (100%)
- Waiting: 0

Overall Occupancy: ~75%
```

### Bed Utilization:
```
ICU:        45/48 beds (94%)
General:    280/292 beds (96%)
Isolation:  125/60 beds (21%)
```

*Actual results will vary based on random seed and configuration*

---

## Customization Options

### Change Hospital Size:

In `03_hospital_capacity.py`:
```python
configurator = HospitalCapacityConfigurator(hospital_size='large')
# Options: 'small', 'medium', 'large'
```

### Adjust Patient Volume:

In `02_patient_generator.py`:
```python
df_patients = generator.generate_patients(
    num_patients=1000,  # Increase from 500
    start_date='2026-01-01',
    num_days=60  # Extend simulation period
)
```

### Modify Forecast Period:

In `05_forecasting.py`:
```python
df_forecast = forecaster.forecast_occupancy_simple(
    df_occupancy, 
    forecast_days=14  # Extend from 7 to 14 days
)
```

---

## Troubleshooting

### Issue: "FileNotFoundError: LengthOfStay.csv"

**Solution**: Download the dataset from Kaggle and place in `data/raw/`

### Issue: "ModuleNotFoundError: No module named 'pulp'"

**Solution**: 
```bash
pip install -r requirements.txt
```

### Issue: Dashboard shows "Error loading data"

**Solution**: Run scripts 01-05 in sequence first to generate all data files

### Issue: Optimization shows "Infeasible" status

**Solution**: 
- Increase hospital capacity in `03_hospital_capacity.py`
- Reduce number of patients in `02_patient_generator.py`

---

## Extension Ideas

Want to take this project further? Try:

1. **Multi-Objective Optimization**: Add cost minimization as second objective
2. **Real-Time Updates**: Integrate with live hospital data API
3. **Deep Learning**: Use LSTM for more sophisticated forecasting
4. **Stochastic Programming**: Handle uncertainty in patient arrivals
5. **Geographic Analysis**: Multi-hospital network optimization
6. **Resource Scheduling**: Extend to nurse/doctor scheduling

---

## Contributing

This is an educational project. Contributions, improvements, and extensions are welcome!

Potential areas for contribution:
- Additional visualization options
- More sophisticated ML models
- Integration with real hospital systems
- Performance optimization for larger datasets

---

## Learning Resources

### Linear Programming:
- [PuLP Documentation](https://coin-or.github.io/pulp/)
- [Introduction to Operations Research - Hillier & Lieberman](https://www.mheducation.com/highered/product/introduction-operations-research-hillier-lieberman/M9780073523453.html)

### Time Series Forecasting:
- [Statsmodels Documentation](https://www.statsmodels.org/)
- [Forecasting: Principles and Practice](https://otexts.com/fpp3/)

### Healthcare Analytics:
- [Healthcare Data Analytics - Reddy & Aggarwal](https://www.routledge.com/Healthcare-Data-Analytics/Reddy-Aggarwal/p/book/9781498775625)

---

## Disclaimer

This project is for **educational and research purposes only**. It uses:
- Synthetic patient data (not real patient records)
- Simplified assumptions about hospital operations
- Basic forecasting models

**Not intended for actual clinical use** without proper validation, regulatory approval, and integration with hospital systems.

---

## License

This project is available for educational use. When using or adapting this project:
- Credit the original dataset source (Microsoft/Kaggle)
- Maintain attribution to this project
- Use responsibly with appropriate disclaimers

---

## Author

**Smart Hospital Bed Allocation System**  
*An internship-grade data science project*

Demonstrating:
- Operations Research (Linear Programming)
- Data Science (EDA, Forecasting)
- Software Engineering (Modular code, dashboards)
- Healthcare Analytics

---

## Acknowledgments

- **Dataset**: Microsoft/Kaggle Hospital Length of Stay Dataset
- **Libraries**: PuLP, Streamlit, Pandas, Scikit-learn, Matplotlib, Seaborn
- **Inspiration**: Real-world hospital capacity challenges during healthcare crises

---

## Questions?

For questions about this project:
1. Check the troubleshooting section above
2. Review the code comments (extensively documented)
3. Refer to the learning resources
4. Experiment with different parameters

---


