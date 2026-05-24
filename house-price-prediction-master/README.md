# House Price Prediction using Machine Learning

A beginner-friendly project to predict house prices based on factors such as square footage, bedrooms, location, and more. This walks through exploration, visualization, linear regression, and gradient boosting to reach strong accuracy.

---

## Project Structure

```text
data/                         # Dataset used for training and testing
house_price_prediction.ipynb  # Main Jupyter Notebook with all code
requirements.txt              # Python dependencies
README.md                     # Project documentation
```

---

## Dataset

This dataset contains details of house listings including:

- Number of bedrooms and bathrooms
- Square footage (with and without basement)
- Waterfront presence
- Location via latitude and longitude
- Zipcode
- Year built and renovated
- Price of the house

**Source:** _[Add dataset source or link here]_

---

## Models Used

### Linear Regression

- First model to understand relationships in data
- Achieved ~73% accuracy

### Gradient Boosting Regressor

- Powerful ensemble model using decision trees
- Achieved **~91.94% accuracy**

---

## Key Visualizations

- Most common house types by bedroom count
- Price vs. living area
- Price vs. location (latitude and longitude)
- Influence of features like basement area, floors, condition, waterfront

---

## Requirements

Install dependencies using:

```bash
pip install -r requirements.txt
```

### Main Libraries Used

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn

---

## How to Run

1. **Clone the repository**

```bash
git clone https://github.com/Shreyas3108/house-price-prediction.git
cd house-price-prediction
```

1. **Install dependencies**

```bash
pip install -r requirements.txt
```

1. **Run the Jupyter Notebook**

```bash
jupyter notebook house_price_prediction.ipynb
```

---

## Goal

To achieve over **85% prediction accuracy** in estimating house prices using regression techniques.

Final model using Gradient Boosting achieved **91.94% accuracy**.

---

## Learning Points

- Data cleaning and preprocessing
- Exploratory data analysis
- Feature engineering
- Linear Regression vs Gradient Boosting
- Model evaluation using `r2_score`

---

## Credits

Written by **Shreyas Raghavan**
Originally published on Medium: _[https://medium.com/data-science/create-a-model-to-predict-house-prices-using-python-d34fe8fad88f]*

---

## Contribute

Feel free to fork this project, improve the model, or apply it to other real estate datasets!

---

## Contact

For queries or collaborations, reach out on GitHub or comment on the Medium article.
