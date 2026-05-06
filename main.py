import pandas as pd
import numpy as np
import pystac_client
import planetary_computer
import xarray as xr
import warnings
import fsspec
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier, VotingClassifier
from sklearn.metrics import precision_recall_curve

# Ensure XGBoost is ready
try:
    from xgboost import XGBClassifier
except ImportError:
    print("XGBoost missing. Run: pip install xgboost")
    exit()

warnings.filterwarnings('ignore')

# --- 1. CONFIGURATION ---
class CFG:
    SEED = 42
    N_FOLDS = 10 
    TARGET = 'Occurrence Status'
    TC_VARS = ['tmax', 'tmin', 'vap', 'ppt', 'srad', 'ws', 'aet', 'pet', 'q', 'def', 'soil', 'swe', 'pdsi', 'vpd']

# --- 2. THE CONSOLIDATED MAPPER EXTRACTION ---
def fetch_climate_data_zarr(df, name="Data"):
    print(f"\n--- Extracting {name} Data via Authenticated Mapper ---")
    
    catalog = pystac_client.Client.open(
        "https://planetarycomputer.microsoft.com/api/stac/v1",
        modifier=planetary_computer.sign_inplace
    )
    
    collection = catalog.get_collection("terraclimate")
    asset = collection.assets.get("zarr-https")
    
    # Sign the asset to get the SAS token
    signed_asset = planetary_computer.sign(asset)
    
    # FIX: Use a mapper to ensure the SAS token is passed to EVERY chunk request
    # This prevents the 403 Authentication error
    mapper = fsspec.get_mapper(signed_asset.href)
    
    try:
        # Use consolidated=True because TerraClimate is optimized for it
        ds = xr.open_zarr(mapper, consolidated=True)
    except Exception as e:
        print(f"Mapper connection failed: {e}")
        print("Retrying without consolidation...")
        ds = xr.open_zarr(mapper, consolidated=False)
    
    # Select our time window (Competition standard: Nov 2017 - Nov 2019)
    regional_ds = ds[CFG.TC_VARS].sel(time=slice("2017-11-01", "2019-11-01"))
    
    # Summarize weather patterns
    climate_median = regional_ds.median(dim="time")
    climate_std = regional_ds.std(dim="time").rename({v: f"{v}_std" for v in CFG.TC_VARS})

    print("Caching weather maps for Australia...")
    # Subset to Australia bounds to save memory and time
    combined_map = xr.merge([climate_median, climate_std]).sel(
        lat=slice(df.Latitude.max() + 0.1, df.Latitude.min() - 0.1),
        lon=slice(df.Longitude.min() - 0.1, df.Longitude.max() + 0.1)
    ).compute()

    results = []
    print(f"Extracting features for {len(df)} coordinates...")
    for i, row in df.iterrows():
        point = combined_map.sel(lat=row['Latitude'], lon=row['Longitude'], method="nearest")
        
        # Coastal check: Average neighbors if point is on water
        if np.isnan(point['ppt'].values):
            point = combined_map.sel(
                lat=slice(row['Latitude']+0.1, row['Latitude']-0.1),
                lon=slice(row['Longitude']-0.1, row['Longitude']+0.1)
            ).mean(dim=['lat', 'lon'], skipna=True)

        res_dict = point.to_dataframe().to_dict(orient='records')[0]
        res_dict['ID'] = row['ID']
        results.append(res_dict)
        if i > 0 and i % 2000 == 0: print(f"Progress: {i}/{len(df)}")

    enriched = pd.DataFrame(results)
    return enriched.merge(df, on='ID')

# --- 3. THE WINNING FEATURES ---
def engineer_features(df):
    df = df.copy()
    
    # Aridity & Hydrology
    df['aridity_index'] = df['ppt'] / (df['pet'] + 1e-5)
    df['water_retention'] = df['soil'] * df['vap']
    
    # Variability (Stability of the niche)
    df['temp_volatility'] = df['tmax_std'] + df['tmin_std']
    
    # Desiccation (Drying out risk)
    df['evap_stress'] = df['vpd'] * df['srad']
    
    drop_cols = ['ID', 'Latitude', 'Longitude', 'lat', 'lon', CFG.TARGET]
    return df.drop(columns=[c for c in drop_cols if c in df.columns])

# --- 4. THE COMPETITION PIPELINE ---
def run_leaderboard_pipeline():
    try:
        train_raw = pd.read_csv('Training_Data.csv')
        test_raw = pd.read_csv('Test.csv')
    except FileNotFoundError:
        print("Place 'Training_Data.csv' and 'Test.csv' in the current folder.")
        return

    try:
        train = pd.read_csv('enriched_train.csv')
        test = pd.read_csv('enriched_test.csv')
        print("Success: Loaded enriched files.")
    except FileNotFoundError:
        print("Starting extraction with secure mapper...")
        train = fetch_climate_data_zarr(train_raw, "Train")
        test = fetch_climate_data_zarr(test_raw, "Test")
        train.to_csv('enriched_train.csv', index=False)
        test.to_csv('enriched_test.csv', index=False)

    X = engineer_features(train)
    y = train[CFG.TARGET]
    X_test = engineer_features(test)

    skf = StratifiedKFold(n_splits=CFG.N_FOLDS, shuffle=True, random_state=CFG.SEED)
    oof_probs = np.zeros(len(X))
    test_probs = np.zeros(len(X_test))

    print(f"\nTraining Multi-Model Ensemble...")
    for fold, (tr_idx, val_idx) in enumerate(skf.split(X, y)):
        X_tr, X_vl = X.iloc[tr_idx], X.iloc[val_idx]
        y_tr, y_vl = y.iloc[tr_idx], y.iloc[val_idx]

        m1 = HistGradientBoostingClassifier(max_iter=2000, learning_rate=0.015, max_depth=10, random_state=CFG.SEED)
        m2 = XGBClassifier(n_estimators=1000, learning_rate=0.02, max_depth=7, subsample=0.8, random_state=CFG.SEED)
        m3 = RandomForestClassifier(n_estimators=1000, max_depth=15, n_jobs=-1, random_state=CFG.SEED)
        
        clf = VotingClassifier(estimators=[('hgb', m1), ('xgb', m2), ('rf', m3)], voting='soft')
        clf.fit(X_tr, y_tr)

        oof_probs[val_idx] = clf.predict_proba(X_vl)[:, 1]
        test_probs += clf.predict_proba(X_test)[:, 1] / CFG.N_FOLDS
        print(f"Fold {fold+1} complete.")

    # Optimized F1 Thresholding
    precision, recall, thresholds = precision_recall_curve(y, oof_probs)
    f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
    best_t = thresholds[np.argmax(f1_scores)]
    
    print(f"\nOptimization Finished!")
    print(f"Best CV F1 Score: {np.max(f1_scores):.6f}")
    print(f"Optimal Threshold: {best_t:.4f}")

    # Generate Submission
    pd.DataFrame({'ID': test['ID'], 'Target': (test_probs >= best_t).astype(int)}).to_csv('Submission.csv', index=False)
    print("\nSubmission.csv created. Ready for upload!")

if __name__ == "__main__":
    run_leaderboard_pipeline()