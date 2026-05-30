\# UK Property Price Prediction



\## Overview

Real-world machine learning project predicting London property prices using UK Land Registry data (525,000+ property sales).



\## Dataset

\- \*\*Source:\*\* UK Land Registry Price Paid Data (31 million+ UK sales)

\- \*\*Filtered to:\*\* London (GREATER LONDON county) - 525,172 recent sales

\- \*\*Time period:\*\* Last 5 years

\- \*\*Price range:\*\* £20,032 to £9,980,000 (average £690,971)



\## Features

1\. \*\*Property Type\*\* (Detached, Semi-detached, Terraced, Flat, Other)

2\. \*\*Old/New\*\* (Newly built vs existing)

3\. \*\*Year\*\* (Year of sale - captures market trends)



\## Results

\- \*\*Training R² Score:\*\* 0.0154

\- \*\*Test R² Score:\*\* 0.0141

\- \*\*Training samples:\*\* 420,137

\- \*\*Test samples:\*\* 105,035



\## Model Insights

\- New properties worth approximately \*\*£86,322 more\*\* than old properties

\- Property prices increase by approximately \*\*£12,577 per year\*\* on average

\- Model explains \~1.5% of price variance - shows that location (postcode) is critical



\## Why R² is Low

London property prices are primarily driven by \*\*location\*\* (specific postcode/neighborhood), which isn't captured in this simplified 3-feature model. Achieving higher R² would require:

\- Precise postcode/latitude-longitude

\- Property characteristics (bedrooms, bathrooms, square footage)

\- Neighborhood amenities and transport links

\- Historical price trends per location



\## Technical Details



\### Data Preparation

\- Loaded 31 million UK property records

\- Filtered for London and last 5 years

\- Removed outliers (properties <£20k or >£10m)

\- Result: 4.7 million cleaned records, focused on London



\### Model Training

\- \*\*Custom LinearRegression\*\* implementation using gradient descent

\- \*\*Feature normalization\*\* to prevent numerical instability

\- \*\*Target normalization\*\* (price values normalized to mean=0, std=1)

\- \*\*Hyperparameters:\*\* learning\_rate=0.01, iterations=1000



\### Evaluation

\- 80/20 train-test split

\- R² score (coefficient of determination)

\- Predictions vs actual scatter plots

\- Cost function visualization



\## Files

\- `prepare\_data.py` - Data cleaning and feature extraction

\- `train\_london\_model.py` - Model training and evaluation

\- `linear\_regression.py` - Custom LinearRegression implementation

\- `london\_property\_price\_results.png` - Visualizations

\- `data/uk\_property\_cleaned.csv` - Cleaned dataset (4.7M records)

\- `data/derry\_property\_prices.csv` - Derry subset (for reference)



\## Key Learnings

1\. \*\*Real datasets are messy\*\* - Outliers and data quality issues require careful handling

2\. \*\*Feature engineering is critical\*\* - Simple models need rich features

3\. \*\*Location matters enormously\*\* - In property prediction, postcode >> property type

4\. \*\*Real R² scores are humble\*\* - Not all variation can be explained by available features

5\. \*\*Data scale matters\*\* - Normalization was essential for stable training



\## How to Run

```bash

python prepare\_data.py        # Prepare/clean data

python train\_london\_model.py  # Train model and visualize

```



\## Future Improvements

\- Add postcode-level features (extract first part of postcode)

\- Include property size/bedroom data if available

\- Time-series analysis (seasonal trends)

\- Non-linear models (polynomial features, decision trees)

\- Separate models for different property types (flats vs houses)

