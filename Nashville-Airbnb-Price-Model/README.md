# What Drives Airbnb Prices in Nashville?

A multiple linear regression on 8,322 entire-home Airbnb listings that explains and predicts nightly price, built with pandas, scikit-learn and statsmodels.

## Why I built this

I own a 4-bedroom, 3-bath rental home and was deciding between short-term rental (Airbnb) and monthly furnished rentals. I wanted to know what actually drives nightly price in a comparable Southern short-term rental market, and how much a monthly-stay rule costs per night.

## Results at a glance

| Metric | Value |
|---|---|
| Test R² | **0.646** (train 0.641, so no overfitting) |
| Typical error (MAE) | **$107** vs. $167 for a median-price baseline (**36% better**) |
| RMSE | $177 (errors concentrate in a few high-end listings) |

![Effects](images/feature_effects.png)

![Districts](images/district_effects.png)

**Key findings** (each holding everything else constant, all statistically significant at p < 0.05):

- **Location matters most after size.** Every Nashville council district prices below downtown (District 19), from about 15% lower (Districts 17 and 18) to 42% lower (District 15).
- **Size:** each extra bedroom adds about 15% to the nightly price, and each bathroom about 8%.
- **Amenities:** a pool adds about 13% and a hot tub about 8%.
- **Stay rules:** listings that require a monthly stay charge about **54% less per night** than comparable short-stay listings.
- **No significant effect:** superhost status, gyms, BBQ grills and fire pits. A gym looked like a 38% premium in a simple comparison, but the effect disappeared once location was controlled for: gyms are concentrated in pricier downtown buildings.

## Data

[Inside Airbnb](https://insideairbnb.com/get-the-data/) detailed listings for Nashville, TN, scraped September 2026: 10,133 listings and 90 columns. Data licensed CC BY 4.0, source: Inside Airbnb.

## Approach

1. **Scope:** kept entire homes/apartments only (9,223 listings), so the model compares like with like.
2. **Target cleaning:** converted `price` from text (`"$1,250.00"`) to a number and dropped 681 listings with no price.
3. **Feature selection:** started from hypotheses about what guests pay for, then removed leakage (`price_quote_*`, `estimated_revenue_l365d`), empty columns, IDs and free text, and screened the rest against log price.
4. **Feature engineering:**
   - Parsed bathrooms from `bathrooms_text` (the numeric column was empty).
   - Found that every missing review score belonged to a listing with zero reviews, so imputed the median **and** added a `no_reviews` flag.
   - Built amenity flags from a free-text list, tightening the pool pattern after finding it also matched "Pool table" and "Whirlpool" appliances.
   - Converted minimum nights into a `monthly_stay` flag after finding that price jumps rather than declining in a straight line.
   - Grouped rare property types and small districts (< 50 listings) into "Other".
5. **Data quality:** removed 9 "entire homes" with zero bathrooms (event venues or errors) but kept zero-bedroom listings (studios). Kept large party houses with up to 38 beds because they are real.
6. **Outliers:** removed the top 1% of prices, listings with more than 10 bedrooms, and minimum stays above 31 nights.
7. **OLS assumptions:** log-transformed the right-skewed price; checked multicollinearity with VIF (with a constant). Dropped `accommodates` (capped at 16 guests) and `beds` (inflated by bunk rooms); bedrooms and bathrooms remain moderately correlated (VIF ≈ 5.8).
8. **Encoding:** dummy variables with deliberately chosen reference categories: **downtown** for location and **condo** for property type.
9. **Leak-free modelling:** split 80/20 first, then fit the scaler on the training data only.
10. **Evaluation:** compared against a median-price baseline; reported train and test R², MAE, RMSE and p-values.

![Model fit](images/model_fit.png)

## Limitations

- Listed prices, not prices actually booked; a single September 2026 snapshot, so no seasonality.
- Photos, descriptions, décor and exact street location are not in the model and likely explain much of the remaining variation.
- Review scores show a ceiling effect (78% of listings are rated 4.8 or higher), so they carry little signal.
- The model pulls predictions toward the middle: it tends to over-predict the cheapest listings and under-predict the most expensive ones.
- Nashville data, not my own market, so results are a benchmark for a comparable city rather than a price for my property.
- These are associations, not causal effects.

## Next steps

- Cross-validation, and regularised models (Ridge, Lasso)
- A tree-based model (random forest or gradient boosting) for comparison
- Distance to downtown from latitude and longitude
- Seasonality from the Inside Airbnb calendar file
- Model annual revenue to compare short-stay and monthly strategies directly

## How to run

```bash
pip install pandas numpy matplotlib seaborn scikit-learn statsmodels
```

Download `listings.csv.gz` for Nashville from Inside Airbnb, save it as `Air_bnb_listing_nashville.csv` next to the notebook, create an `images/` folder, and run `Nashville_Airbnb_Price_Model.ipynb` top to bottom.

## Repository contents

| File | What it is |
|---|---|
| `Nashville_Airbnb_Price_Model.ipynb` | Full analysis with commented code and outputs |
| `images/` | Charts used in this README |
