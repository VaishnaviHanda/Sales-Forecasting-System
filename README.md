# 📊 Sales Forecasting System

## 🔹 Project Overview
This project builds a machine learning-based Sales Forecasting System to predict future monthly revenue trends using historical retail transaction data. The system performs data cleaning, time-series aggregation, feature engineering, model comparison, and forward forecasting.

---

## 🔹 Dataset
- **Source:** Sample Superstore Dataset (Kaggle)
- ~9,994 retail transactions
- Aggregated into monthly sales for time-series analysis
- Features include Order Date, Sales, Profit, Region, Category, etc.

---

## 🔹 Technologies Used
- Python
- Pandas
- NumPy
- Matplotlib
- Scikit-learn
- Statsmodels

---

🔹 Project Workflow

1️⃣ Data Preprocessing
- Handled encoding issues
- Converted date columns to datetime format
- Aggregated transaction data into monthly sales totals

2️⃣ Exploratory Data Analysis
- Visualized monthly sales trends
- Identified seasonal fluctuations and growth patterns

3️⃣ Feature Engineering
- Extracted Year and Month from Order Date
- Created time-based structured inputs for modeling

4️⃣ Model Training & Comparison
- Linear Regression
- Random Forest Regressor
- Compared models using MAE and RMSE

5️⃣ Model Evaluation
- Linear Regression MAE: ~11,599
- Linear Regression RMSE: ~17,017
- Observed that simpler linear models performed better due to limited time-series size

6️⃣ Future Forecasting
- Generated next 3-month sales predictions
- Built a forward forecasting pipeline

---

🔹 Results & Insights
- Sales show strong seasonal behavior
- Linear regression captured trend effectively
- Tree-based models require larger datasets for better performance
- Forecasting helps support data-driven revenue planning

---

🔹 Project Structure

```
Sales-Forecasting-System/
│
├── sales_forecasting.py
├── README.md
├── monthly_sales_trend.png
├── model_prediction.png
├── data/
│   └── Superstore.csv
```

---

🔹 How to Run

1. Clone the repository:
   ```bash
   git clone <your-repo-link>
   ```

2. Install required libraries:
   ```bash
   pip install pandas numpy matplotlib scikit-learn statsmodels
   ```

3. Run the script:
   ```bash
   python sales_forecasting.py
   ```

---

🔹 Future Improvements
- Implement ARIMA / SARIMA for advanced time-series modeling
- Add LSTM deep learning model
- Deploy forecasting system using Streamlit
- Automate monthly reporting dashboard

---

## 👩‍💻 Author
Vaishnavi Handa  
Aspiring Data Analyst | Machine Learning Enthusiast
