from flask import Flask, render_template
from datetime import datetime
import pandas as pd
import calendar
import joblib
import os
import requests
from dotenv import load_dotenv

PEXELS_API_KEY = os.getenv("PEXELS_API_KEY")

image_cache = {}  

def get_product_image(product_name):
    if product_name in image_cache:
        return image_cache[product_name]

    url = "https://api.pexels.com/v1/search"
    headers = {
        "Authorization": PEXELS_API_KEY
    }
    params = {
        "query": product_name,
        "per_page": 1
    }

    response = requests.get(url, headers=headers, params=params, timeout=5)

    if response.status_code == 200:
        data = response.json()
        if data.get("photos"):
            image_url = data["photos"][0]["src"]["medium"]
            image_cache[product_name] = image_url
            return image_url

    fallback = "https://via.placeholder.com/150"
    image_cache[product_name] = fallback
    return fallback



sales = pd.read_csv('sales_preprocessed.csv')

# Ensure Category exists
if 'Category' not in sales.columns:
    sales['Category'] = 'Unknown'


# Load the trained model

model = joblib.load('sales_data_model.pkl')


features = ['Product','day','month','weekday','is_weekend','is_month_start','is_month_end']

# Flask App

app = Flask(__name__)
def get_top3_today(sales_df, model):
    today = datetime.today()
    day = today.day
    month = today.month
    weekday = today.weekday()

    is_weekend = int(weekday in [5, 6])
    is_month_start = int(day == 1)
    is_month_end = int(day == calendar.monthrange(today.year, today.month)[1])

    all_items = sales_df[['Item', 'Product', 'Category']].drop_duplicates()

    X_pred = pd.DataFrame({
        'Product': all_items['Product'],
        'day': day,
        'month': month,
        'weekday': weekday,
        'is_weekend': is_weekend,
        'is_month_start': is_month_start,
        'is_month_end': is_month_end
    })

    X_pred['pred_quantity'] = model.predict(X_pred[features])
    X_pred['Item'] = all_items['Item']
    X_pred['Category'] = all_items['Category']

    result = {}

    for category, group in X_pred.groupby('Category'):
        top4 = group.nlargest(4, 'pred_quantity')
        result[category] = [
            {
                "item": row.Item,
                "pred_quantity": int(row.pred_quantity),
                'image':get_product_image(row.Item)
            }
            for row in top4.itertuples()
        ]

    return result


# Landing page route

from flask import Flask, render_template

@app.route('/')
def landing_page():
    predictions = get_top3_today(sales, model)
    return render_template('index.html', data=predictions)

@app.route('/register')
def register():
    return render_template('register.html')

if __name__ == '__main__':
    app.run(debug=True)