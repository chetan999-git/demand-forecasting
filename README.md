# AI-Based Demand Forecasting System

Forecasts daily demand for product families (Kaggle Store Sales - Favorita) and turns
the forecast into inventory suggestions in a Streamlit dashboard.

## Run on your computer
    pip install -r requirements.txt
    python train.py
    streamlit run app.py

## Run on Google Colab
Open notebooks/run_in_colab.ipynb and run the cells in order.

## Data
Download from https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data
Put train.csv (or train_small.csv) in dataset/, and holidays_events.csv in
dataset/supporting_data/. Data files are not committed (competition rules).
The default is store 1 and five families; change STORES and FAMILIES in
src/data_processing.py and delete train_small.csv to rebuild it.

## Structure
- train.py: cleaning, model comparison, 90-day forecast, SQLite output
- app.py: seven-page dashboard
- src/: data_processing, forecasting, evaluation, inventory, insights
- docs/: project report, resume text, interview questions

## Limitations
No real stock, lead-time or price data. Future promotions are assumed to be zero.
Oil price and transaction counts are not model inputs, because their future values
are unknown at forecasting time. Data ends in 2017.
