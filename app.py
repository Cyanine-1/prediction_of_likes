import json
import numpy as np
import streamlit as st
import xgboost as xgb
from pathlib import Path

st.set_page_config(page_title="Likes Predictor (XGBoost)", layout="wide")

st.title("Predict the number of likes for leukemia-related videos")
BASE_DIR = Path(__file__).resolve().parent
ABOUT_MD = BASE_DIR / "about_website.md"

st.markdown(
    '<div style="font-size:18px; color: #6b7280; margin-top:-10px;">'
    'Input features → model inference → predicted likes'
    '</div>',
    unsafe_allow_html=True
)

with st.expander("About this page", expanded=False):
    if ABOUT_MD.exists():
        st.markdown(ABOUT_MD.read_text(encoding="utf-8"))
    else:
        st.markdown(
            "This page predicts the number of likes from a few input features.\n\n"
            "Create an **about.md** file to customize this description."
        )

# ====== 你需要改这里：模型文件位置 ======
BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "xgboost_result"
MODEL_PATH = MODEL_DIR / "xgb_model.json"
META_PATH  = MODEL_DIR / "xgb_meta.json"
# =======================================

@st.cache_resource
def load_artifacts(model_path: Path, meta_path: Path):
    if not model_path.exists():
        raise FileNotFoundError(f"找不到模型文件：{model_path}")
    if not meta_path.exists():
        # 没有 meta 也能跑，但你要确认预处理逻辑
        meta = {
            "feature_cols": ["Number of Fans", "Video Release Time", "Video Length"],
            "use_log_x": False,
            "use_log_y": True
        }
    else:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    booster = xgb.Booster()
    booster.load_model(str(model_path))
    return booster, meta

booster, meta = load_artifacts(MODEL_PATH, META_PATH)
feature_cols = meta["feature_cols"]
use_log_x = bool(meta.get("use_log_x", False))
use_log_y = bool(meta.get("use_log_y", True))

# ========== UI ==========
colL, colR = st.columns([1, 2], gap="large")

with colL:
    st.subheader("Input Features")

    fans = st.number_input("Number of Fans", min_value=0.0, value=10000.0, step=1000.0, format="%.0f")
    days = st.number_input("Video Release Time (days since upload)", min_value=0.0, value=30.0, step=1.0, format="%.0f")
    length = st.number_input("Video Length (seconds)", min_value=0.0, value=120.0, step=1.0, format="%.0f")

    do_pred = st.button("Predict Likes", type="primary")

with colR:
    st.subheader("Prediction Result")

    if do_pred:
        # 组装成一行特征，顺序必须与训练一致
        X_raw = np.array([[fans, days, length]], dtype=np.float32)

        # 训练若用了 logX，则这里也必须 log1p
        X_in = np.log1p(X_raw) if use_log_x else X_raw

        d = xgb.DMatrix(X_in, feature_names=feature_cols)
        pred = float(booster.predict(d)[0])  # 这是预测的 y（可能是 log1p 空间）

        if use_log_y:
            likes_hat = float(np.expm1(pred))
        else:
            likes_hat = pred

        # 防止出现极小负数（有时模型会略小于0）
        likes_hat = max(likes_hat, 0.0)

        st.metric(label="Predicted Likes", value=f"{likes_hat:,.0f}")
        #st.caption(f"Model output (raw pred) = {pred:.6f}")
    else:
        st.info("Enter the features on the left, then click **Predict Likes**.")
