from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent

MODEL_OPTIONS = {
    "KNN": BASE_DIR / "knn_model.joblib",
    "羅吉斯迴歸": BASE_DIR / "logreg_model.joblib",
    "高斯貝葉斯": BASE_DIR / "gnb_model.joblib",
    "XGBoost": BASE_DIR / "xgb_model.joblib",
}

SCALER_CANDIDATES = [
    BASE_DIR / "scaler_iris.joblib",
    BASE_DIR / "scaler.joblib",
]

FEATURE_CONFIG = [
    ("Sepal Length", "花萼長度 (cm)", 5.8, 4.0, 8.0, 0.1),
    ("Sepal Width", "花萼寬度 (cm)", 3.0, 2.0, 4.5, 0.1),
    ("Petal Length", "花瓣長度 (cm)", 4.35, 1.0, 7.0, 0.1),
    ("Petal Width", "花瓣寬度 (cm)", 1.3, 0.1, 2.5, 0.1),
]

CLASS_LABELS = {
    0: "Setosa",
    1: "Versicolor",
    2: "Virginica",
}


@st.cache_resource
def load_scaler():
    for path in SCALER_CANDIDATES:
        if path.exists():
            return joblib.load(path), path.name
    raise FileNotFoundError("找不到 scaler_iris.joblib 或 scaler.joblib")


@st.cache_resource
def load_model(model_name: str):
    return joblib.load(MODEL_OPTIONS[model_name])


def format_label(value):
    return CLASS_LABELS.get(value, str(value))


def predict_species(model_name: str, features: list[float]):
    scaler, scaler_name = load_scaler()
    feature_array = np.array([features], dtype=float)
    scaled_features = scaler.transform(feature_array)

    model = load_model(model_name)
    prediction = model.predict(scaled_features)[0]

    probabilities = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_features)[0]

    return {
        "prediction": format_label(prediction),
        "probabilities": probabilities,
        "classes": getattr(model, "classes_", None),
        "scaled_features": scaled_features[0],
        "scaler_name": scaler_name,
    }


def inject_styles():
    st.markdown(
        """
        <style>
        :root {
            --text-strong: #11203b;
            --text-body: #24324a;
            --text-muted: #52607a;
            --card-bg: rgba(255, 255, 255, 0.94);
            --card-border: rgba(255, 255, 255, 0.5);
            --shadow-soft: 0 18px 45px rgba(66, 23, 120, 0.12);
            --accent: #ef476f;
            --accent-dark: #c63b75;
            --accent-warm: #ff8c42;
            --accent-sky: #118ab2;
            --accent-leaf: #06d6a0;
        }
        .stApp {
            color: var(--text-body);
            background-color: #fff7ed;
            background-image:
                radial-gradient(circle at 20px 20px, rgba(255, 140, 66, 0.22) 0, rgba(255, 140, 66, 0.22) 4px, transparent 4px),
                radial-gradient(circle at 72px 72px, rgba(6, 214, 160, 0.2) 0, rgba(6, 214, 160, 0.2) 4px, transparent 4px),
                radial-gradient(circle at top right, rgba(239, 71, 111, 0.18), transparent 34%),
                radial-gradient(circle at bottom left, rgba(17, 138, 178, 0.18), transparent 30%),
                linear-gradient(145deg, rgba(255, 247, 237, 0.98), rgba(239, 246, 255, 0.98));
            background-size: 92px 92px, 92px 92px, auto, auto, cover;
            background-attachment: fixed;
        }
        .block-container {
            max-width: 1080px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }
        h1, h2, h3, p, li, label, div {
            color: var(--text-body);
        }
        h1, h2, h3 {
            letter-spacing: -0.01em;
        }
        .page-hero {
            background:
                linear-gradient(135deg, rgba(255, 255, 255, 0.9), rgba(255, 247, 237, 0.92)),
                linear-gradient(120deg, rgba(239, 71, 111, 0.08), rgba(17, 138, 178, 0.08));
            border: 1px solid rgba(255, 255, 255, 0.55);
            border-radius: 24px;
            box-shadow: var(--shadow-soft);
            padding: 1.6rem 1.6rem 1.3rem;
            margin-bottom: 1.25rem;
            position: relative;
            overflow: hidden;
        }
        .page-hero::after {
            content: "";
            position: absolute;
            inset: auto -40px -55px auto;
            width: 200px;
            height: 200px;
            border-radius: 999px;
            background: radial-gradient(circle, rgba(255, 140, 66, 0.18), transparent 65%);
        }
        .page-eyebrow {
            color: var(--accent-dark);
            font-size: 0.95rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            margin-bottom: 0.4rem;
        }
        .page-title {
            color: var(--text-strong);
            font-size: 2.25rem;
            font-weight: 800;
            line-height: 1.15;
            margin: 0 0 0.55rem;
        }
        .page-subtitle {
            color: var(--text-muted);
            font-size: 1.08rem;
            line-height: 1.8;
            margin: 0;
        }
        .section-card {
            background:
                linear-gradient(135deg, rgba(255, 255, 255, 0.92), rgba(255, 255, 255, 0.82));
            border: 1px solid var(--card-border);
            border-radius: 22px;
            box-shadow: var(--shadow-soft);
            padding: 1.15rem 1.15rem 0.55rem;
            margin-bottom: 1rem;
        }
        .section-title {
            color: var(--text-strong);
            font-size: 1.35rem;
            font-weight: 800;
            margin: 0 0 0.3rem;
        }
        .section-text {
            color: var(--text-muted);
            font-size: 1rem;
            line-height: 1.75;
            margin: 0 0 0.55rem;
        }
        .result-card {
            background:
                linear-gradient(135deg, rgba(255, 255, 255, 0.96), rgba(255, 240, 245, 0.96));
            color: var(--text-strong);
            border: 1px solid rgba(239, 71, 111, 0.2);
            border-radius: 20px;
            box-shadow: var(--shadow-soft);
            padding: 1.25rem 1.3rem;
            margin: 0.85rem 0 1rem;
        }
        .result-title {
            font-size: 1.02rem;
            color: var(--accent-dark);
            font-weight: 700;
            margin-bottom: 0.3rem;
        }
        .result-value {
            font-size: 2.25rem;
            color: var(--text-strong);
            font-weight: 800;
            margin-bottom: 0.4rem;
        }
        .result-note {
            font-size: 1rem;
            color: var(--text-body);
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, rgba(255, 255, 255, 0.88), rgba(255, 247, 237, 0.92));
            border-right: 1px solid rgba(255, 255, 255, 0.4);
        }
        [data-testid="stSidebar"] * {
            color: var(--text-body);
        }
        [data-testid="stSidebar"] h2 {
            color: var(--accent-dark);
        }
        [data-testid="stMarkdownContainer"] p {
            font-size: 1rem;
            line-height: 1.7;
        }
        [data-testid="stMetricValue"],
        [data-testid="stDataFrame"],
        [data-testid="stInfo"],
        [data-testid="stAlert"] {
            color: var(--text-body);
        }
        .stSelectbox [data-baseweb="select"] > div {
            background: linear-gradient(135deg, rgba(255, 250, 245, 0.98), rgba(240, 249, 255, 0.98)) !important;
            border: 1px solid rgba(17, 138, 178, 0.18) !important;
            border-radius: 14px !important;
            min-height: 3rem;
            box-shadow: 0 8px 20px rgba(17, 138, 178, 0.08);
        }
        .stSelectbox [data-baseweb="select"] span,
        .stSelectbox [data-baseweb="select"] svg,
        .stSelectbox [data-baseweb="select"] input {
            color: var(--text-body) !important;
            fill: var(--text-body) !important;
        }
        div[data-baseweb="popover"] ul,
        div[data-baseweb="popover"] li,
        div[data-baseweb="popover"] div[role="listbox"] {
            background: rgba(255, 251, 247, 0.98) !important;
            color: var(--text-body) !important;
        }
        div[data-baseweb="popover"] li:hover,
        div[data-baseweb="popover"] li[aria-selected="true"] {
            background: rgba(255, 140, 66, 0.14) !important;
        }
        .stSlider [data-baseweb="slider"] {
            background: transparent !important;
        }
        .stSlider [data-baseweb="slider"] div[role="slider"] {
            background: white !important;
            border: 2px solid rgba(239, 71, 111, 0.5) !important;
            box-shadow: 0 4px 12px rgba(239, 71, 111, 0.16);
        }
        .stSlider [data-baseweb="slider"] > div > div {
            background: rgba(255, 255, 255, 0.7);
        }
        .stButton > button {
            height: 3.2rem;
            font-size: 1.08rem;
            font-weight: 700;
            border-radius: 14px;
            background: linear-gradient(135deg, var(--accent), var(--accent-warm));
            border: none;
            color: white;
            box-shadow: 0 12px 28px rgba(239, 71, 111, 0.28);
            transition: transform 0.18s ease, box-shadow 0.18s ease;
        }
        .stButton > button:hover {
            background: linear-gradient(135deg, var(--accent-dark), var(--accent));
            transform: translateY(-1px);
            box-shadow: 0 16px 32px rgba(198, 59, 117, 0.3);
        }
        .stSelectbox label,
        .stSlider label,
        .stMarkdown li,
        .stCaption,
        .stInfo,
        .stAlert {
            font-size: 1rem !important;
        }
        .stSelectbox label,
        .stSlider label {
            font-weight: 700 !important;
            color: var(--text-strong) !important;
        }
        [data-testid="stDataFrame"] {
            background: rgba(255, 255, 255, 0.92);
            border-radius: 14px;
            border: 1px solid rgba(17, 138, 178, 0.12);
        }
        [data-testid="stInfo"] {
            background: linear-gradient(135deg, rgba(17, 138, 178, 0.14), rgba(255, 255, 255, 0.9));
            border: 1px solid rgba(17, 138, 178, 0.18);
        }
        [data-testid="stAlert"] {
            background: linear-gradient(135deg, rgba(255, 251, 247, 0.96), rgba(255, 255, 255, 0.92));
            border: 1px solid rgba(255, 140, 66, 0.16);
            border-radius: 16px;
        }
        @media (max-width: 768px) {
            .block-container {
                padding-top: 1.1rem;
            }
            .page-title {
                font-size: 1.8rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main():
    st.set_page_config(
        page_title="Iris 分類模型預測 APP",
        page_icon="🌼",
        layout="wide",
    )
    inject_styles()
    st.markdown(
        """
        <div class="page-hero">
            <div class="page-eyebrow">Iris Flower Lab</div>
            <div class="page-title">Iris 分類模型預測 APP</div>
            <p class="page-subtitle">選擇分類模型後，透過 4 個滑桿輸入 Iris 特徵值，系統會先做標準化再進行預測。整體風格改成更明亮活潑的花園感，但仍保留清楚的資訊層級。</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("模型控制台")
        selected_model = st.selectbox("選擇分類模型", list(MODEL_OPTIONS.keys()))
        scaler_name = load_scaler()[1]
        st.markdown(f"目前 scaler: `{scaler_name}`")
        st.caption("若專案中存在 scaler_iris.joblib，系統會優先使用。")

    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">Iris 特徵輸入</div>
                <p class="section-text">調整四個特徵後，可以先從下方表格快速檢查目前輸入值，再送出預測，流程簡單也更有作品展示感。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        feature_values = []
        for english_label, display_label, default, min_v, max_v, step in FEATURE_CONFIG:
            value = st.slider(
                f"{display_label}",
                min_value=min_v,
                max_value=max_v,
                value=default,
                step=step,
                help=f"{english_label} 的輸入範圍",
            )
            feature_values.append(value)

        preview_df = pd.DataFrame(
            [feature_values],
            columns=[item[0] for item in FEATURE_CONFIG],
        )
        st.dataframe(preview_df, width="stretch", hide_index=True)

        predict_clicked = st.button("開始預測", type="primary", width="stretch")

    with right_col:
        st.markdown(
            """
            <div class="section-card">
                <div class="section-title">操作說明</div>
                <p class="section-text">右側保留重點說明，搭配更鮮明的配色與留白，讓視線能自然分成輸入區與說明區。</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.info("1. 選擇模型  2. 調整 4 個特徵  3. 按下開始預測")
        st.markdown(
            """
            - `Sepal Length`: 花萼長度
            - `Sepal Width`: 花萼寬度
            - `Petal Length`: 花瓣長度
            - `Petal Width`: 花瓣寬度
            """
        )

    if predict_clicked:
        try:
            result = predict_species(selected_model, feature_values)
        except Exception as exc:
            st.error(f"模型載入或預測失敗：{exc}")
            return

        st.markdown(
            f"""
            <div class="result-card">
                <div class="result-title">預測結果</div>
                <div class="result-value">{result["prediction"]}</div>
                <div class="result-note">使用模型：{selected_model} ｜ 標準化：{result["scaler_name"]}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        detail_col, prob_col = st.columns(2, gap="large")

        with detail_col:
            st.subheader("標準化後特徵")
            scaled_df = pd.DataFrame(
                [result["scaled_features"]],
                columns=[item[0] for item in FEATURE_CONFIG],
            )
            st.dataframe(scaled_df, width="stretch", hide_index=True)

        with prob_col:
            st.subheader("預測機率")
            if result["probabilities"] is not None and result["classes"] is not None:
                probability_df = pd.DataFrame(
                    {
                        "類別": [format_label(item) for item in result["classes"]],
                        "機率": result["probabilities"],
                    }
                ).sort_values("機率", ascending=False)
                st.bar_chart(probability_df.set_index("類別"))
                st.dataframe(probability_df, width="stretch", hide_index=True)
            else:
                st.warning("此模型未提供 predict_proba，因此沒有機率分布。")


if __name__ == "__main__":
    main()
