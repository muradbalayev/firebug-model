# streamlit_app.py

import streamlit as st
import pandas as pd
import joblib
import time
import numpy as np
from inference_sdk import InferenceHTTPClient
from PIL import Image, ImageDraw

# ================== KONFİQURASİYA ==================

# Klassik ML model + dataset
MODEL_PATH = r"C:\Users\MSI GF75\Desktop\AzerCosmos\fire_ignition_xgb_model.joblib"
DATA_PATH = r"C:\Users\MSI GF75\Desktop\AzerCosmos\azer_forest_sensors_20k_regions.csv"
BEST_THRESHOLD = 0.7
ROW_INTERVAL_SEC = 20   # hər neçə saniyədən bir yeni row gəlsin
REFRESH_SEC = 20       # səhifə neçə saniyədən bir yenidən run olunsun

# Roboflow image detection
ROBOFLOW_API_URL = "https://serverless.roboflow.com"
ROBOFLOW_API_KEY = "5Sq722ScxVQ3H1LPVVuc"
ROBOFLOW_MODEL_ID = "wildfire-yh86l/1"

# Nümunə şəkil (sənin Fire3.jpg faylın)
EXAMPLE_IMAGE_PATH = r"C:\Users\MSI GF75\Desktop\AzerCosmos\Fire3.jpg"


# ================== SENSOR MODEL FUNKSİYASI ==================

def predict_risk(model, sensor_reading: dict, threshold: float):
    """
    Sensor oxunuşuna əsasən yanğın ehtimalı hesablayır.
    """
    feature_cols = [
        "temp_c", "humidity_pct", "wind_speed_ms", "wind_dir_deg",
        "solar_rad_wm2", "rain_last_24h_mm", "vpd_kpa",
        "co_ppm", "co2_ppm", "tvoc_ppb",
        "h2_idx", "ethanol_idx", "hydrocarbon_idx",
        "lat", "lon"
    ]

    x = pd.DataFrame([sensor_reading])[feature_cols]
    prob = model.predict_proba(x)[0, 1]
    alert = prob >= threshold
    return prob, alert


# ================== ROBOFLOW KÖMƏKÇİ FUNKSİYALAR ==================

def get_roboflow_client():
    """
    Roboflow HTTP client-i bir dəfə yaradıb session_state-də saxlayırıq.
    """
    if "rf_client" not in st.session_state:
        st.session_state.rf_client = InferenceHTTPClient(
            api_url=ROBOFLOW_API_URL,
            api_key=ROBOFLOW_API_KEY
        )
    return st.session_state.rf_client


def draw_detections_on_image(pil_image, predictions):
    """
    Verilmiş PIL image üzərində Roboflow-dan gələn prediction-lara görə bounding-box çəkir.
    """
    img = pil_image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)

    for det in predictions:
        x = det["x"]
        y = det["y"]
        w = det["width"]
        h = det["height"]
        cls = det["class"]
        conf = det["confidence"]

        # Roboflow koordinatları mərkəz + width/height şəklindədir
        x1 = x - w / 2
        y1 = y - h / 2
        x2 = x + w / 2
        y2 = y + h / 2

        draw.rectangle([(x1, y1), (x2, y2)], outline="red", width=3)
        text = f"{cls} {conf:.2f}"
        draw.text((x1 + 5, y1 + 5), text, fill="red")

    return img


# ================== MAIN APP ==================

def main():
    st.set_page_config(page_title="Wildfire AI – Dataset + Image Analyzer", layout="wide")
    st.title("🔥 Wildfire AI – Dataset-based Fire Risk + Image Detection")

    # Sidebar – model & data info
    st.sidebar.header("ML Model & Dataset")
    st.sidebar.write(f"Model faylı: `{MODEL_PATH}`")
    st.sidebar.write(f"Dataset faylı: `{DATA_PATH}`")
    st.sidebar.write(f"Threshold: `{BEST_THRESHOLD}`")
    st.sidebar.write(f"Hər {ROW_INTERVAL_SEC} saniyədən bir yeni row işlənir.")
    st.sidebar.write(f"Səhifə hər {REFRESH_SEC} saniyədən bir yenilənir.")

    st.sidebar.header("Roboflow Image Model")
    st.sidebar.write(f"Model ID: `{ROBOFLOW_MODEL_ID}`")
    st.sidebar.write(f"Nümunə şəkil: `{EXAMPLE_IMAGE_PATH}`")

    # -------- Modeli yüklə --------
    try:
        model = joblib.load(MODEL_PATH)
        st.sidebar.success("ML model uğurla yükləndi ✅")
    except Exception as e:
        st.sidebar.error(f"ML model yüklənmədi: {e}")
        st.stop()

    # -------- Dataset-i yüklə --------
    try:
        df_data = pd.read_csv(DATA_PATH)
        st.sidebar.success(f"Dataset yükləndi. Sətir sayı: {len(df_data)}")
    except Exception as e:
        st.sidebar.error(f"Dataset yüklənmədi: {e}")
        st.stop()

    if len(df_data) == 0:
        st.error("Dataset boşdur.")
        st.stop()

    # -------- Buffers və index üçün session_state --------
    if "pred_buffer" not in st.session_state:
        st.session_state.pred_buffer = []
    if "alert_buffer" not in st.session_state:
        st.session_state.alert_buffer = []
    if "row_idx" not in st.session_state:
        st.session_state.row_idx = 0
    if "last_update" not in st.session_state:
        st.session_state.last_update = 0.0
    if "rf_result" not in st.session_state:
        st.session_state.rf_result = None
    if "rf_image" not in st.session_state:
        st.session_state.rf_image = None  # Son deteksiya olunan şəkli saxlamaq üçün

    tab1, tab2, tab3 = st.tabs([
        "📊 Predictions",
        "🚨 Alerts",
        "🖼️ Image Fire Detection"
    ])

    # ================== DATASET SIMULATOR (TAB 1 & 2) ==================

    now = time.time()
    if now - st.session_state.last_update >= ROW_INTERVAL_SEC:
        # Növbəti sətiri götür (loop üçün % istifadə edirik)
        idx = st.session_state.row_idx % len(df_data)
        row = df_data.iloc[idx].to_dict()

        # region / datetime yoxdursa, defolt ver
        row.setdefault("region", "Unknown")
        row.setdefault("datetime", time.strftime("%Y-%m-%d %H:%M:%S"))

        try:
            prob, is_alert = predict_risk(model, row, BEST_THRESHOLD)
            event = {
                **row,
                "p_ignite_percent": float(prob * 100.0),
                "alert": bool(is_alert),
            }

            st.session_state.pred_buffer.append(event)
            if is_alert:
                st.session_state.alert_buffer.append(event)

            st.session_state.row_idx += 1
            st.session_state.last_update = now

        except Exception as e:
            st.error(f"Prediction error: {e}")

    # Son 200 event üçün DataFrame
    df_pred = pd.DataFrame(st.session_state.pred_buffer[-200:])
    df_alerts = pd.DataFrame(st.session_state.alert_buffer[-50:])

    # -------- TAB 1: PREDICTIONS --------
    with tab1:
        st.subheader("📡 Live Fire Risk Predictions (dataset simulasiya)")

        if df_pred.empty:
            st.info("Hələlik prediction yoxdur. 20 saniyədən bir yeni sətir işlənəcək.")
        else:
            cols_to_show = [
                "datetime", "region", "lat", "lon",
                "temp_c", "humidity_pct", "p_ignite_percent", "alert"
            ]
            existing_cols = [c for c in cols_to_show if c in df_pred.columns]

            st.write("Son 200 proqnoz:")
            st.dataframe(
                df_pred[existing_cols].sort_values("datetime", ascending=False)
            )

            if "p_ignite_percent" in df_pred.columns:
                st.write("Orta risk (son 200 event):")
                st.metric(
                    "Avg P(ignite)",
                    f"{df_pred['p_ignite_percent'].mean():.2f}%"
                )

                st.write("Risk trend (P(ignite %))")
                st.line_chart(df_pred["p_ignite_percent"])

            if {"lat", "lon"}.issubset(df_pred.columns):
                st.write("Sensor locations:")
                st.map(df_pred[["lat", "lon"]])

        st.caption(
            "Dataset simulasiya rejimi: 20 saniyədən bir növbəti sətir işlənir, səhifə isə avto-refresh olur."
        )

    # -------- TAB 2: ALERTS --------
    with tab2:
        st.subheader("🚨 Critical Fire Alerts (Model-based, dataset simulasiya)")

        if df_alerts.empty:
            st.info("Hələ ki, kritik alert yoxdur ✅")
        else:
            for _, row in df_alerts.sort_values("datetime", ascending=False).iterrows():
                p_val = row.get("p_ignite_percent", 0.0)
                st.error(
                    f"🔥 **CRITICAL ALERT** – {row.get('region', 'Unknown')} | "
                    f"{row.get('datetime', '')} | "
                    f"P(fire)={p_val:.2f}%\n\n"
                    f"Lat/Lon: {row.get('lat', '?')}, {row.get('lon', '?')}"
                )

    # ================== TAB 3 – ROBOFLOW İMİCƏ DETEKSİYA ==================

    with tab3:
        st.subheader("🖼️ Image Fire Detection (Roboflow – wildfire-yh86l/1)")

        col_img, col_info = st.columns([2, 1])

        # ---- Şəkil upload + nümunə istifadə ----
        with col_img:
            uploaded_file = st.file_uploader(
                "Şəkil yüklə (JPG/PNG) və ya sağda 'Use example Fire3.jpg' düyməsinə bas",
                type=["jpg", "jpeg", "png"]
            )

            img_to_show = None
            if uploaded_file is not None:
                img_to_show = Image.open(uploaded_file).convert("RGB")
                st.session_state.rf_image = img_to_show
                st.image(img_to_show, caption="Input image (uploaded)", use_column_width=True)
            elif st.session_state.rf_image is not None:
                # Əvvəlki deteksiyadan qalan şəkil
                img_to_show = st.session_state.rf_image
                st.image(img_to_show, caption="Last used image", use_column_width=True)

        with col_info:
            st.write(
                "Bu bölmə Roboflow modelindən istifadə edərək yüklədiyin və ya nümunə şəkil "
                "üzərində yanğın / tüstü obyektlərini aşkar edir."
            )

            use_example = st.button("📂 Use example image (Fire3.jpg)")
            run_btn = st.button("🚀 Run detection")

            # Hansı şəkili istifadə edəcəyimizi müəyyən edək:
            img_for_inference = None
            use_path_mode = False  # True olarsa, Roboflow-a birbaşa path verəcəyik

            if use_example:
                try:
                    img_example = Image.open(EXAMPLE_IMAGE_PATH).convert("RGB")
                    st.session_state.rf_image = img_example
                    img_to_show = img_example
                    use_path_mode = True
                    st.info("Nümunə şəkil (Fire3.jpg) seçildi.")
                except Exception as e:
                    st.error(f"Nümunə şəkil açıla bilmədi: {e}")

            if img_to_show is not None:
                st.write("Hazırda deteksiya üçün seçilmiş şəkil mövcuddur.")

            # Deteksiya düyməsinə basılıbsa:
            if run_btn:
                try:
                    client = get_roboflow_client()

                    if use_example and EXAMPLE_IMAGE_PATH:
                        # Sənin ilk skriptindəki kimi: path ilə çağırış
                        rf_result = client.infer(
                            EXAMPLE_IMAGE_PATH,
                            model_id=ROBOFLOW_MODEL_ID
                        )
                        st.session_state.rf_result = rf_result
                        st.success("Inference (path ilə) uğurla başa çatdı ✅")
                        # Göstərmək üçün şəkili də yenidən oxuyaq
                        img_for_inference = Image.open(EXAMPLE_IMAGE_PATH).convert("RGB")
                        st.session_state.rf_image = img_for_inference
                    else:
                        # Əgər upload olunmuş və ya session_state-də olan şəkil varsa
                        if st.session_state.rf_image is None:
                            st.error("Zəhmət olmasa əvvəlcə şəkil yüklə və ya nümunəni seç.")
                        else:
                            img_for_inference = st.session_state.rf_image
                            img_np = np.array(img_for_inference)
                            rf_result = client.infer(
                                img_np,
                                model_id=ROBOFLOW_MODEL_ID
                            )
                            st.session_state.rf_result = rf_result
                            st.success("Inference (upload ilə) uğurla başa çatdı ✅")

                except Exception as e:
                    st.error(f"Roboflow inference xətası: {e}")

            # Nəticələri göstər
            rf_result = st.session_state.rf_result

            if rf_result:
                preds = rf_result.get("predictions", [])
                st.write(f"Tapılan obyekt sayı: **{len(preds)}**")

                if len(preds) > 0 and st.session_state.rf_image is not None:
                    # Cədvəl formasında göstər
                    pred_rows = []
                    for det in preds:
                        pred_rows.append({
                            "class": det.get("class"),
                            "confidence": det.get("confidence"),
                            "x": det.get("x"),
                            "y": det.get("y"),
                            "width": det.get("width"),
                            "height": det.get("height"),
                        })
                    st.table(pd.DataFrame(pred_rows))

                    # Şəkilin üzərinə bounding box çəkib göstər
                    try:
                        img_bb = draw_detections_on_image(st.session_state.rf_image, preds)
                        st.image(
                            img_bb,
                            caption="Detections (bounding boxes)",
                            use_column_width=True
                        )
                    except Exception as e:
                        st.warning(f"Bounding box çəkilişi alınmadı: {e}")
                elif len(preds) == 0:
                    st.info("Şəkildə obyekt aşkar edilmədi.")

    # ==== ƏN SONDA: Avtomatik yenidən run (dataset simulasiya üçün) ====
    time.sleep(REFRESH_SEC)
    st.rerun()


if __name__ == "__main__":
    main()
