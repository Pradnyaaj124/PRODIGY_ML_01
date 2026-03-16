# PRODIGY_ML_01 - House Price Prediction

##  Task Description
Implement a linear regression model to predict house prices based on square footage, number of bedrooms, and bathrooms.

##  Dataset
- Source: Kaggle House Prices Dataset
- Training samples: 1460 houses
- Features used: LotArea, BedroomAbvGr, FullBath, HalfBath, TotRmsAbvGrd

##  Model Performance
- **R² Score**: 0.5177 (Testing)
- **RMSE**: $60,823
- **Training samples**: 1168
- **Testing samples**: 292

##  Files Included
- `task1.py` - Main Python script for training the model
- `house_price_model.pkl` - Saved trained model
- `scaler.pkl` - Saved scaler for feature normalization
- `train.csv` - Training dataset

##  How to Run
1. Install required packages:
```bash
pip install pandas numpy matplotlib seaborn scikit-learn joblib
