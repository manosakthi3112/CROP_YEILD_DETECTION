import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
import pickle
import json
import os
import matplotlib.pyplot as plt
import seaborn as sns

def main():
    print("Loading datasets...")
    # Load data
    df_yield = pd.read_csv('yield.csv')
    df_rain = pd.read_csv('rainfall.csv')
    df_pes = pd.read_csv('pesticides.csv')
    avg_temp = pd.read_csv('temp.csv')

    print("Preprocessing datasets...")
    
    # 1. Clean Yield Data
    df_yield = df_yield.rename(index=str, columns={"Value": "hg/ha_yield"})
    df_yield = df_yield.drop(['Year Code','Element Code','Element','Year Code','Area Code','Domain Code','Domain','Unit','Item Code'], axis=1)
    
    # 2. Clean Rain Data
    df_rain = df_rain.rename(index=str, columns={" Area": 'Area'})
    df_rain['average_rain_fall_mm_per_year'] = pd.to_numeric(df_rain['average_rain_fall_mm_per_year'], errors='coerce')
    df_rain = df_rain.dropna()
    
    # 3. Clean Pesticides Data
    df_pes = df_pes.rename(index=str, columns={"Value": "pesticides_tonnes"})
    df_pes = df_pes.drop(['Element','Domain','Unit','Item'], axis=1)
    
    # 4. Clean Temperature Data
    avg_temp = avg_temp.rename(index=str, columns={"year": "Year", "country": 'Area'})
    avg_temp = avg_temp.dropna()

    print("Merging datasets...")
    # Merge datasets
    yield_df = pd.merge(df_yield, df_rain, on=['Year','Area'])
    yield_df = pd.merge(yield_df, df_pes, on=['Year','Area'])
    yield_df = pd.merge(yield_df, avg_temp, on=['Area','Year'])

    # ENSURE CHARTS DIRECTORY EXISTS
    if not os.path.exists('charts'):
        os.makedirs('charts')

    print("Generating Visualization Charts...")
    # 1. Correlation Heatmap
    correlation_data = yield_df.select_dtypes(include=[np.number]).corr()
    plt.figure(figsize=(11, 9))
    sns.heatmap(correlation_data, annot=True, cmap='vlag')
    plt.title('Correlation Heatmap')
    plt.savefig('charts/correlation_heatmap.png')
    plt.close()

    # 2. Boxplot of Yield vs Item
    plt.figure(figsize=(16, 8))
    sns.boxplot(x="Item", y="hg/ha_yield", palette="vlag", data=yield_df)
    plt.title('Yield per Item Boxplot')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('charts/yield_boxplot.png')
    plt.close()

    print("Encoding and Scaling...")
    # One-Hot Encoding
    yield_df_onehot = pd.get_dummies(yield_df, columns=['Area',"Item"], prefix=['Country',"Item"])
    features = yield_df_onehot.loc[:, yield_df_onehot.columns != 'hg/ha_yield']
    label = yield_df['hg/ha_yield']

    # features = features.drop(['Year'], axis=1) # Keep Year as a feature now

    # Save feature columns to create dummy rows correctly during inference
    feature_columns = list(features.columns)
    with open('feature_columns.json', 'w') as f:
        json.dump(feature_columns, f)
        
    # Scale Data
    scaler = MinMaxScaler()
    features_scaled = scaler.fit_transform(features)

    # Split Data
    print("Splitting datasets and training model...")
    train_data, test_data, train_labels, test_labels = train_test_split(features_scaled, label, test_size=0.3, random_state=42)

    # Train Decision Tree model (Identified as best model in the notebook)
    model = DecisionTreeRegressor()
    model.fit(train_data, train_labels)

    # Test the model
    y_pred = model.predict(test_data)
    r2 = r2_score(test_labels, y_pred)
    print(f"Model Training Complete! R^2 Score on Test Set: {r2:.4f}")

    print("Generating Results Charts...")
    # 3. Actual vs Predicted
    plt.figure(figsize=(10, 8))
    plt.scatter(test_labels, y_pred, edgecolors=(0, 0, 0))
    plt.xlabel('Actual')
    plt.ylabel('Predicted')
    plt.title('Actual vs Predicted')
    plt.savefig('charts/actual_vs_predicted.png')
    plt.close()

    # 4. Feature Importance
    varimp = {'imp': model.feature_importances_, 'names': features.columns}
    df_imp = pd.DataFrame.from_dict(varimp)
    df_imp.sort_values(ascending=False, by=["imp"], inplace=True)
    df_imp = df_imp.nlargest(7, 'imp')
    plt.figure(figsize=(16, 8))
    sns.barplot(x="imp", y="names", palette="vlag", data=df_imp)
    plt.title('Top 7 Feature Importances')
    plt.tight_layout()
    plt.savefig('charts/feature_importance.png')
    plt.close()

    print("Saving model and scaler...")
    # Export model and scaler
    with open('model.pkl', 'wb') as f:
        pickle.dump(model, f)
        
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
        
    # Save a small sample of original data (unscaled) for the "Load Sample" button
    sample_df = yield_df.sample(n=min(100, len(yield_df)))
    sample_df.to_json('sample_data.json', orient='records')

    # Save the available Areas and Items for the web interface dropdowns
    available_areas = yield_df['Area'].unique().tolist()
    available_items = yield_df['Item'].unique().tolist()
    with open('webapp_data.json', 'w') as f:
        json.dump({"areas": sorted(available_areas), "items": sorted(available_items)}, f)

    print("All files saved successfully.")

if __name__ == "__main__":
    main()
