from flask import Flask, render_template, request, jsonify, send_file
import pandas as pd
import numpy as np
import joblib
import os

app = Flask(__name__)

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
SAVE_DIR = os.path.join(BASE_DIR, "saved_model")

STORE_CSV_PATH = os.path.join(BASE_DIR, "store.csv")
TEST_CSV_PATH = os.path.join(BASE_DIR, "test.csv")
SUBMISSION_PATH = os.path.join(BASE_DIR, "submission.csv")

# 1. LOAD MODELS VÀ OBJECTS
models = {
    "rf": joblib.load(os.path.join(SAVE_DIR, "rf_model.pkl")),
    "xgb": joblib.load(os.path.join(SAVE_DIR, "xgb_model.pkl")),
    "lgb": joblib.load(os.path.join(SAVE_DIR, "lgb_model.pkl")),
    "cat": joblib.load(os.path.join(SAVE_DIR, "cat_model.pkl")),
}

feature_cols = joblib.load(os.path.join(SAVE_DIR, "feature_cols.pkl"))
label_encoders = joblib.load(os.path.join(SAVE_DIR, "label_encoders.pkl"))
comp_distance_median = joblib.load(os.path.join(SAVE_DIR, "comp_distance_median.pkl"))
history_by_store_saved = joblib.load(os.path.join(SAVE_DIR, "history_by_store.pkl"))
lag_roll_cols = joblib.load(os.path.join(SAVE_DIR, "lag_roll_cols.pkl"))

store_df = pd.read_csv(STORE_CSV_PATH)
store_df["Store"] = store_df["Store"].astype(int)

# ==========================================
# CÁC HÀM TIỆN ÍCH (FEATURE ENGINEERING)
# ==========================================

def create_static_features(df: pd.DataFrame, comp_distance_median_value: float) -> pd.DataFrame:
    df = df.copy()
    df["Date"] = pd.to_datetime(df["Date"])

    df["Year"] = df["Date"].dt.year
    df["Month"] = df["Date"].dt.month
    df["Day"] = df["Date"].dt.day
    df["WeekOfYear"] = df["Date"].dt.isocalendar().week.astype(int)

    if "DayOfWeek" not in df.columns:
        df["DayOfWeek"] = df["Date"].dt.dayofweek + 1

    df["IsWeekend"] = df["DayOfWeek"].isin([6, 7]).astype(int)
    df["IsMonthStart"] = df["Date"].dt.is_month_start.astype(int)
    df["IsMonthEnd"] = df["Date"].dt.is_month_end.astype(int)

    df["DayOfWeek_sin"] = np.sin(2 * np.pi * df["DayOfWeek"] / 7)
    df["DayOfWeek_cos"] = np.cos(2 * np.pi * df["DayOfWeek"] / 7)
    df["Month_sin"] = np.sin(2 * np.pi * df["Month"] / 12)
    df["Month_cos"] = np.cos(2 * np.pi * df["Month"] / 12)

    if "Open" in df.columns:
        df["Open"] = df["Open"].fillna(1).astype(int)
    else:
        df["Open"] = 1

    if "Promo" in df.columns:
        df["Promo"] = df["Promo"].fillna(0).astype(int)
    else:
        df["Promo"] = 0

    if "SchoolHoliday" in df.columns:
        df["SchoolHoliday"] = df["SchoolHoliday"].fillna(0).astype(int)
    else:
        df["SchoolHoliday"] = 0

    if "StateHoliday" in df.columns:
        df["StateHoliday"] = df["StateHoliday"].fillna("0").astype(str)
    else:
        df["StateHoliday"] = "0"

    if "StoreType" in df.columns:
        df["StoreType"] = df["StoreType"].fillna("unknown").astype(str)
    else:
        df["StoreType"] = "unknown"

    if "Assortment" in df.columns:
        df["Assortment"] = df["Assortment"].fillna("unknown").astype(str)
    else:
        df["Assortment"] = "unknown"

    if "CompetitionDistance" in df.columns:
        df["NoCompetition"] = df["CompetitionDistance"].isna().astype(int)
        df["CompetitionDistance"] = df["CompetitionDistance"].fillna(comp_distance_median_value)
    else:
        df["CompetitionDistance"] = comp_distance_median_value
        df["NoCompetition"] = 1

    if "CompetitionOpenSinceMonth" not in df.columns:
        df["CompetitionOpenSinceMonth"] = 0
    if "CompetitionOpenSinceYear" not in df.columns:
        df["CompetitionOpenSinceYear"] = 0

    comp_missing = (
        df["CompetitionOpenSinceMonth"].isna()
        | df["CompetitionOpenSinceYear"].isna()
    )

    df["CompetitionOpenSinceMonth"] = df["CompetitionOpenSinceMonth"].fillna(0).astype(int)
    df["CompetitionOpenSinceYear"] = df["CompetitionOpenSinceYear"].fillna(0).astype(int)

    df["CompetitionOpenTime"] = (
        12 * (df["Year"] - df["CompetitionOpenSinceYear"])
        + (df["Month"] - df["CompetitionOpenSinceMonth"])
    )
    df.loc[comp_missing, "CompetitionOpenTime"] = 0
    df["CompetitionOpenTime"] = df["CompetitionOpenTime"].clip(lower=0)

    if "Promo2" not in df.columns:
        df["Promo2"] = 0
    if "Promo2SinceWeek" not in df.columns:
        df["Promo2SinceWeek"] = 0
    if "Promo2SinceYear" not in df.columns:
        df["Promo2SinceYear"] = 0
    if "PromoInterval" not in df.columns:
        df["PromoInterval"] = "0"

    df["Promo2"] = df["Promo2"].fillna(0).astype(int)
    df["HasPromo2"] = df["Promo2"]
    df["Promo2SinceWeek"] = df["Promo2SinceWeek"].fillna(0).astype(int)
    df["Promo2SinceYear"] = df["Promo2SinceYear"].fillna(0).astype(int)
    df["PromoInterval"] = df["PromoInterval"].fillna("0").astype(str)

    current_year_week = df["Year"] * 100 + df["WeekOfYear"]
    promo2_start_year_week = df["Promo2SinceYear"] * 100 + df["Promo2SinceWeek"]

    df["Promo2Started"] = (
        (df["Promo2"] == 1)
        & (promo2_start_year_week > 0)
        & (current_year_week >= promo2_start_year_week)
    ).astype(int)

    df["Promo2OpenTimeWeeks"] = np.where(
        df["Promo2Started"] == 1,
        ((df["Year"] - df["Promo2SinceYear"]) * 52 + (df["WeekOfYear"] - df["Promo2SinceWeek"])).clip(0),
        0
    )

    return df

def safe_label_encode(df: pd.DataFrame, encoders: dict) -> pd.DataFrame:
    df = df.copy()
    cat_cols = ["StoreType", "Assortment", "StateHoliday", "PromoInterval"]

    for col in cat_cols:
        if col not in df.columns or col not in encoders:
            continue

        le = encoders[col]
        classes_set = set(le.classes_)
        fallback_class = le.classes_[0]

        encoded_values = []
        for value in df[col].astype(str):
            if value not in classes_set:
                value = fallback_class
            encoded_values.append(le.transform([value])[0])

        df[col] = encoded_values

    return df

def compute_history_features(history_sales: list) -> dict:
    def get_lag(arr, lag):
        return arr[-lag] if len(arr) >= lag else np.nan

    def get_roll(arr, window, func):
        if len(arr) < window:
            return np.nan

        temp = arr[-window:]
        if func == "mean":
            return float(np.mean(temp))
        if func == "std":
            return float(np.std(temp, ddof=1)) if len(temp) > 1 else 0.0
        if func == "max":
            return float(np.max(temp))
        if func == "min":
            return float(np.min(temp))
        return np.nan

    return {
        "sales_lag_1": get_lag(history_sales, 1),
        "sales_lag_7": get_lag(history_sales, 7),
        "sales_lag_14": get_lag(history_sales, 14),
        "sales_lag_28": get_lag(history_sales, 28),
        "rolling_mean_7": get_roll(history_sales, 7, "mean"),
        "rolling_mean_14": get_roll(history_sales, 14, "mean"),
        "rolling_mean_30": get_roll(history_sales, 30, "mean"),
        "rolling_std_7": get_roll(history_sales, 7, "std"),
        "rolling_std_14": get_roll(history_sales, 14, "std"),
        "rolling_max_7": get_roll(history_sales, 7, "max"),
        "rolling_min_7": get_roll(history_sales, 7, "min"),
    }

def prepare_single_input(user_input: dict):
    store_id = int(user_input["Store"])

    store_info = store_df[store_df["Store"] == store_id].copy()
    if store_info.empty:
        raise ValueError(f"Không tìm thấy Store = {store_id} trong store.csv")

    input_df = pd.DataFrame([user_input])
    input_df["Store"] = input_df["Store"].astype(int)

    df_input = input_df.merge(store_info, on="Store", how="left")

    df_input = create_static_features(df_input, comp_distance_median)

    history_sales = history_by_store_saved.get(store_id, [])
    history_feats = compute_history_features(history_sales)

    for col, val in history_feats.items():
        df_input[col] = val

    for col in lag_roll_cols:
        if col not in df_input.columns:
            df_input[col] = 0.0
        df_input[col] = df_input[col].fillna(0.0)

    df_input = safe_label_encode(df_input, label_encoders)

    for col in feature_cols:
        if col not in df_input.columns:
            df_input[col] = 0

    X = df_input[feature_cols].copy()
    return X, df_input

# ==========================================
# CÁC HÀM DỰ BÁO (PREDICTION)
# ==========================================

def predict_single_sales(user_input: dict, model_name: str = "lgb") -> float:
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' không hợp lệ. Hãy chọn một trong: {list(models.keys())}")

    X, processed_df = prepare_single_input(user_input)

    if "Open" in processed_df.columns and int(processed_df.iloc[0]["Open"]) == 0:
        return 0.0

    model = models[model_name]
    pred = model.predict(X)[0]
    
    # BỎ COMMENT DÒNG DƯỚI NẾU LÚC TRAIN BẠN DÙNG np.log1p(Sales)
    # pred = np.expm1(pred) 
    
    pred = max(0.0, float(pred))
    return pred

def predict_full_test(model_name: str = "lgb") -> pd.DataFrame:
    """
    Tối ưu hóa: Thay vì dự báo từng dòng, gom toàn bộ cửa hàng trong 1 ngày 
    thành 1 Batch để dự báo 1 lần => Nhanh gấp hàng chục lần.
    """
    if model_name not in models:
        raise ValueError(f"Model '{model_name}' không hợp lệ.")

    if not os.path.exists(TEST_CSV_PATH):
        raise FileNotFoundError("Không tìm thấy file test.csv")

    model = models[model_name]

    test_df = pd.read_csv(TEST_CSV_PATH)
    test_df["Date"] = pd.to_datetime(test_df["Date"])
    test_df["Store"] = test_df["Store"].astype(int)

    test_df = test_df.merge(store_df, on="Store", how="left")
    test_df = create_static_features(test_df, comp_distance_median)
    test_df = safe_label_encode(test_df, label_encoders)

    test_df = test_df.sort_values(["Date", "Store"]).reset_index(drop=True)
    history_by_store = {k: list(v) for k, v in history_by_store_saved.items()}

    test_df["Sales_Pred"] = np.nan
    unique_dates = sorted(test_df["Date"].unique())

    # Lặp qua từng ngày một
    for current_date in unique_dates:
        mask = test_df["Date"] == current_date
        day_indices = test_df[mask].index

        hist_records = []
        store_ids = []
        open_statuses = []

        # TỐI ƯU 1: Dùng itertuples() thay vì iterrows()
        for row in test_df[mask].itertuples():
            store_id = int(row.Store)
            store_ids.append(store_id)
            open_statuses.append(int(row.Open) if hasattr(row, 'Open') else 1)

            # Lấy features lịch sử (Lag & Rolling)
            history_sales = history_by_store.get(store_id, [])
            hist_feats = compute_history_features(history_sales)
            hist_records.append(hist_feats)

        # Cập nhật features lịch sử vào dataframe
        hist_df = pd.DataFrame(hist_records, index=day_indices)
        for col in hist_df.columns:
            test_df.loc[day_indices, col] = hist_df[col]

        # Điền khuyết dữ liệu
        for col in lag_roll_cols:
            if col not in test_df.columns:
                test_df[col] = 0.0
        test_df.loc[day_indices, lag_roll_cols] = test_df.loc[day_indices, lag_roll_cols].fillna(0.0)

        for col in feature_cols:
            if col not in test_df.columns:
                test_df[col] = 0

        # TỐI ƯU 2: Dự báo THEO BATCH toàn bộ các cửa hàng trong ngày
        X_day = test_df.loc[day_indices, feature_cols]
        preds = model.predict(X_day)

        final_preds = []
        for i, p in enumerate(preds):
            if open_statuses[i] == 0:
                final_p = 0.0
            else:
                # BỎ COMMENT DÒNG DƯỚI NẾU LÚC TRAIN BẠN DÙNG np.log1p(Sales)
                # p = np.expm1(p)
                final_p = max(0.0, float(p))
            final_preds.append(final_p)

        # Lưu kết quả dự báo
        test_df.loc[day_indices, "Sales_Pred"] = final_preds

        # Cập nhật mảng lịch sử doanh thu cho ngày tiếp theo
        for s_id, f_p in zip(store_ids, final_preds):
            if s_id not in history_by_store:
                history_by_store[s_id] = []
            history_by_store[s_id].append(f_p)

    # Xuất ra file submission
    submission = test_df[["Id"]].copy()
    submission["Sales"] = test_df["Sales_Pred"].round(2)
    submission.to_csv(SUBMISSION_PATH, index=False)

    return submission

# ==========================================
# FLASK ROUTES
# ==========================================

@app.route("/")
def home():
    store_list = sorted(store_df["Store"].unique().tolist())
    return render_template("index.html", store_list=store_list)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"success": False, "error": "Không nhận được dữ liệu JSON."}), 400

        model_name = str(data.get("model", "lgb")).strip().lower()

        user_input = {
            "Store": int(data.get("Store")),
            "Date": data.get("Date"),
            "Open": int(data.get("Open", 1)),
            "Promo": int(data.get("Promo", 0)),
            "StateHoliday": str(data.get("StateHoliday", "0")),
            "SchoolHoliday": int(data.get("SchoolHoliday", 0))
        }

        pred = predict_single_sales(user_input, model_name=model_name)

        model_display_names = {
            "rf": "Random Forest",
            "xgb": "XGBoost",
            "lgb": "LightGBM",
            "cat": "CatBoost"
        }

        return jsonify({
            "success": True,
            "model": model_name,
            "model_display": model_display_names.get(model_name, model_name),
            "store": user_input["Store"],
            "date": user_input["Date"],
            "predicted_sales": round(pred, 2),
            "formatted_sales": f"{pred:,.2f}"
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route("/predict_period", methods=["POST"])
def predict_period():
    try:
        data = request.get_json()

        if not data:
            return jsonify({"success": False, "error": "Không nhận được dữ liệu JSON."}), 400

        model_name = str(data.get("model", "lgb")).strip().lower()
        store_id = int(data.get("Store"))
        start_date_str = data.get("Date")
        period = int(data.get("period", 7)) # Mặc định là 7 ngày
        
        # Giữ nguyên cấu hình trạng thái ban đầu của user (Mở cửa, Khuyến mãi,...)
        base_open = int(data.get("Open", 1))
        base_promo = int(data.get("Promo", 0))

        start_date = pd.to_datetime(start_date_str)
        
        dates = []
        sales = []
        
        # Lặp để sinh dự báo cho n ngày liên tiếp
        for i in range(period):
            current_date = start_date + pd.Timedelta(days=i)
            current_date_str = current_date.strftime("%Y-%m-%d")
            
            user_input = {
                "Store": store_id,
                "Date": current_date_str,
                "Open": base_open,
                "Promo": base_promo,
                "StateHoliday": str(data.get("StateHoliday", "0")),
                "SchoolHoliday": int(data.get("SchoolHoliday", 0))
            }
            
            pred = predict_single_sales(user_input, model_name=model_name)
            dates.append(current_date_str)
            sales.append(round(pred, 2))

        return jsonify({
            "success": True,
            "model": model_name,
            "store": store_id,
            "dates": dates,
            "sales": sales
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route("/predict_test", methods=["POST"])
def predict_test():
    try:
        data = request.get_json(silent=True) or {}
        model_name = str(data.get("model", "lgb")).strip().lower()

        submission = predict_full_test(model_name=model_name)
        preview = submission.head(10).to_dict(orient="records")

        model_display_names = {
            "rf": "Random Forest",
            "xgb": "XGBoost",
            "lgb": "LightGBM",
            "cat": "CatBoost"
        }

        return jsonify({
            "success": True,
            "message": "Đã dự báo xong toàn bộ test.csv",
            "model": model_name,
            "model_display": model_display_names.get(model_name, model_name),
            "num_rows": int(len(submission)),
            "preview": preview,
            "download_url": "/download_submission"
        })

    except Exception as e:
        return jsonify({"success": False, "error": str(e)}), 400

@app.route("/download_submission")
def download_submission():
    if not os.path.exists(SUBMISSION_PATH):
        return jsonify({
            "success": False,
            "error": "Chưa có file submission.csv. Hãy chạy dự báo tập test trước."
        }), 404

    return send_file(
        SUBMISSION_PATH,
        as_attachment=True,
        download_name="submission.csv",
        mimetype="text/csv"
    )

if __name__ == "__main__":
    app.run(debug=True)