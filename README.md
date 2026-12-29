# Housing Price Estimation

An exploratory machine learning project that estimates residential property prices and compares the predictive performance of linear regression models. It explores how property size, room counts, available amenities and furnishing status relate to selling prices.

## Project overview

The notebook addresses three questions:

- Which property features are associated with higher or lower selling prices?
- Does regularization improve prediction accuracy compared with ordinary linear regression?
- How accurately can the selected model estimate the price of previously unseen houses?

## Getting started

### Requirements

- Python 3
- Jupyter Notebook or JupyterLab
- NumPy, Pandas, Matplotlib, Seaborn and scikit-learn

Install the dependencies:

```bash
python -m pip install jupyter numpy pandas matplotlib seaborn scikit-learn
```

### Project structure

```text
Housing-Price-Estimation/
├── Housing.csv
├── Housing_Price_Regression_Study.ipynb
└── README.md
```

Place the dataset alongside the notebook. Launch Jupyter:

```bash
jupyter notebook
```

Open `Housing_Price_Regression_Study.ipynb` and execute all cells in order.

## Data description

The model uses twelve property attributes to predict the target variable, `price`.

| Feature group | Attributes |
| --- | --- |
| Property and room details | area, bedrooms, bathrooms, stories, parking |
| Available facilities | mainroad, guestroom, basement, hotwaterheating, airconditioning, prefarea |
| Furnishing | furnishingstatus |
| Target | price |

Binary facilities use yes/no values. Furnishing status is represented by furnished, semi-furnished or unfurnished categories.

## Methodology

1. **Data inspection:** validate required columns, check missing and invalid values, and remove exact duplicate records.
2. **Exploratory analysis:** examine price distribution, feature correlations, furnishing categories and amenity-related price differences using training data.
3. **Data preparation:** standardize numerical features and one-hot encode categorical attributes using a reusable scikit-learn pipeline.
4. **Model comparison:** compare a median-price baseline, multiple linear regression and Ridge regression.
5. **Model selection:** use five-fold cross-validation, with an inner validation loop for Ridge's regularization parameter. Select the model with the lowest mean validation RMSE.
6. **Final evaluation:** measure performance on a separate 20% test set and examine residuals and prediction errors by furnishing status.

## Evaluation metrics

| Metric | Interpretation |
| --- | --- |
| MAE | Average absolute difference between predicted and actual prices |
| RMSE | Prediction error that gives greater weight to larger mistakes |
| R² | Performance relative to predicting the mean price |

The notebook calculates actual scores when run with the housing dataset. No fixed performance figures are claimed here because the revised implementation has not been evaluated on the original CSV.

## Estimating a new property's price

After executing the training cells, pass raw property attributes to the trained pipeline:

```python
property_details = {
    "area": 4500,
    "bedrooms": 3,
    "bathrooms": 2,
    "stories": 2,
    "parking": 1,
    "mainroad": "yes",
    "guestroom": "no",
    "basement": "yes",
    "hotwaterheating": "no",
    "airconditioning": "yes",
    "prefarea": "no",
    "furnishingstatus": "semi-furnished"
}

estimated_price = estimate_price(property_details)
print(f"Estimated price: {estimated_price:,.2f}")
```

The resulting estimate uses the original dataset's price units. The preprocessing pipeline handles the feature transformations automatically.

## Limitations and possible extensions

House prices can depend on factors not captured by the available attributes, such as exact location, property age and market conditions. Predictions are estimates, not property valuations. Future experiments could compare nonlinear regression methods or incorporate additional property information.