from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parent
import sys
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from source.auto_update import refresh_data, get_dataset_path
from source.xgboost_utils import add_xgboost_inputs
from source.paths import FEATURES, MODELS, COMMON_COMPARISON

st.set_page_config(
    page_title="S&P 500 Quantitative Analytics & ML Dashboard",
    layout="wide",
)

def unwrap_artifact(artifact):
    """Extract (estimator, saved_features) whether artifact is a raw estimator or a metadata dict."""
    if hasattr(artifact, "predict_proba"):
        feats = list(artifact.feature_names_in_) if hasattr(artifact, "feature_names_in_") else None
        return artifact, feats

    if isinstance(artifact, dict):
        estimator = None
        for key in ("model", "pipeline", "estimator", "clf", "classifier", "best_estimator"):
            if key in artifact and hasattr(artifact[key], "predict_proba"):
                estimator = artifact[key]
                break
        if estimator is None:
            for val in artifact.values():
                if hasattr(val, "predict_proba"):
                    estimator = val
                    break

        saved_feats = None
        for fkey in ("features", "feature_cols", "feature_names", "columns", "selected_features"):
            if fkey in artifact and isinstance(artifact[fkey], (list, tuple, np.ndarray, pd.Index)):
                saved_feats = list(artifact[fkey])
                break
        if saved_feats is None and estimator is not None and hasattr(estimator, "feature_names_in_"):
            saved_feats = list(estimator.feature_names_in_)

        return estimator, saved_feats

    return None, None


@st.cache_data
def load_full_data(data_path_string: str) -> pd.DataFrame:
    data_path = Path(data_path_string)
    if not data_path.exists():
        st.error(f"Dataset not found at `{FEATURES.as_posix()}`. Restore the supplied dataset from the project ZIP. Rebuilding is optional.")
        st.stop()

    df = pd.read_parquet(data_path) if data_path.suffix == ".parquet" else pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    if "sector" not in df.columns:
        df["sector"] = "All Equities"
    df["sector"] = df["sector"].fillna("Benchmark")

    if "close_vs_ma20" not in df.columns and "ma_20" in df.columns:
        df["close_vs_ma20"] = df["close"] / df["ma_20"] - 1.0
    if "close_vs_ma50" not in df.columns and "ma_50" in df.columns:
        df["close_vs_ma50"] = df["close"] / df["ma_50"] - 1.0
    if "ma20_vs_ma50" not in df.columns and {"ma_20", "ma_50"}.issubset(df.columns):
        df["ma20_vs_ma50"] = df["ma_20"] / df["ma_50"] - 1.0

    return add_xgboost_inputs(df)


@st.cache_resource
def load_models() -> dict:
    model_files = {
        "Logistic Regression": ROOT / MODELS / "logistic_regression.joblib",
        "Random Forest": ROOT / MODELS / "random_forest.joblib",
        "XGBoost": ROOT / MODELS / "xgboost.joblib",
    }
    loaded = {}
    for name, path in model_files.items():
        if path.exists():
            try:
                raw_obj = joblib.load(path)
                estimator, saved_feats = unwrap_artifact(raw_obj)
                if estimator is not None:
                    loaded[name] = {"estimator": estimator, "features": saved_feats}
                else:
                    st.warning(f"`{path}` did not contain an estimator with `predict_proba`.")
            except Exception as exc:
                st.warning(f"Could not load `{path}`: {exc}")

    if not loaded:
        st.error(f"No usable trained models found in `{MODELS.as_posix()}`. Restore the supplied model files or rerun their notebooks.")
        st.stop()

    return loaded


def get_model_features(model_bundle: dict, available_cols: list[str]) -> list[str]:
    saved_feats = model_bundle.get("features")
    if not saved_feats:
        st.warning("This saved model has no feature list. Retrain it with metadata before using it.")
        return []
    missing = [c for c in saved_feats if c not in available_cols]
    if missing:
        st.warning("Inputs missing for this model: " + ", ".join(missing))
        return []
    return saved_feats


def valid_inputs(frame, columns):
    return frame[columns].replace([np.inf, -np.inf], np.nan).notna().all(axis=1)


force_update = st.sidebar.button("Update data now")
if force_update or "data_update" not in st.session_state:
    with st.spinner("Checking completed sessions and updating prices and indicators. The first update may take a minute..."):
        st.session_state["data_update"] = refresh_data(force=force_update)
update = st.session_state["data_update"]
if update.get("status") == "failed":
    st.warning("Update unavailable. Showing the last saved dataset. " + update.get("message", ""))
elif update.get("status") == "busy":
    st.info(update.get("message"))
elif update.get("failed_symbols"):
    st.warning(f"Updated {update['updated_symbols']} symbols. {len(update['failed_symbols'])} symbols still use saved history.")
    with st.expander("Symbols not updated"):
        st.write(", ".join(update["failed_symbols"]))
if update.get("checked_at"):
    st.sidebar.caption("Last update check (UTC): " + update["checked_at"][:19])
if update.get("expected_session"):
    st.sidebar.caption("Latest completed session expected: " + update["expected_session"])
dataset_name = st.sidebar.radio("Dataset", ["Full data", "Demo"])
df = load_full_data(str(get_dataset_path(ROOT, demo=dataset_name == "Demo")))
models = load_models()

st.title("S&P 500 Market Analysis & Next-Day Direction Explorer")
st.caption(f"Dataset: {dataset_name} | Last available session: {df.date.max():%Y-%m-%d} | Daily completed-session data; not intraday prices.")
st.warning(
    "**Disclaimer:** This application is an academic and quantitative research tool. "
    "Daily equity returns exhibit low signal-to-noise ratios; model outputs represent "
    "historical statistical probabilities and are NOT guaranteed financial or investment advice."
)

# Sidebar Filters
equities_df = df[df["symbol"] != "^GSPC"]
sectors = sorted(equities_df["sector"].dropna().unique())
selected_sector = st.sidebar.selectbox("Sector", ["All Sectors"] + sectors)

filtered = equities_df if selected_sector == "All Sectors" else equities_df[equities_df["sector"] == selected_sector]
symbols = sorted(filtered["symbol"].unique())
selected_symbol = st.sidebar.selectbox("Ticker Symbol", symbols, index=0)

min_date = df["date"].min().date()
max_date = df["date"].max().date()
default_start = max(min_date, pd.to_datetime("2023-01-01").date())
date_range = st.sidebar.date_input(
    "Date Range",
    value=(default_start, max_date),
    min_value=min_date,
    max_value=max_date,
)

start_date, end_date = (
    (date_range[0], date_range[1])
    if isinstance(date_range, tuple) and len(date_range) == 2
    else (default_start, max_date)
)

sym_df = df[
    (df["symbol"] == selected_symbol)
    & (df["date"].dt.date >= start_date)
    & (df["date"].dt.date <= end_date)
].sort_values("date").copy()

if sym_df.empty:
    st.info("No trading records available for the selected symbol and date range.")
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "1. Price & Volume Dynamics",
    "2. Return Distributions & Volatility",
    "3. Feature Relationships & Sector Cross-Section",
    "4. ML Model Comparison & Signal Explorer",
])

with tab1:
    c1, c2, c3, c4 = st.columns(4)
    cum_ret = sym_df["close"].iloc[-1] / sym_df["close"].iloc[0] - 1
    selected_returns = sym_df["close"].pct_change(fill_method=None)
    drawdown = (sym_df["close"] / sym_df["close"].cummax() - 1).min()
    ann_vol = selected_returns.std() * np.sqrt(252)
    c1.metric("Period Return", f"{cum_ret:.2%}")
    c2.metric("Annualized Volatility", f"{ann_vol:.2%}")
    c3.metric("Maximum Drawdown", f"{drawdown:.2%}")
    c4.metric("Avg Daily Volume", f"{sym_df['volume'].mean():,.0f}")

    fig_price = go.Figure()
    fig_price.add_trace(
        go.Candlestick(
            x=sym_df["date"],
            open=sym_df["open"],
            high=sym_df["high"],
            low=sym_df["low"],
            close=sym_df["close"],
            name="OHLC",
        )
    )
    if "ma_20" in sym_df.columns:
        fig_price.add_trace(go.Scatter(x=sym_df["date"], y=sym_df["ma_20"], name="MA 20", line=dict(width=1.5)))
    if "ma_50" in sym_df.columns:
        fig_price.add_trace(go.Scatter(x=sym_df["date"], y=sym_df["ma_50"], name="MA 50", line=dict(width=1.5)))
    fig_price.update_layout(
        title=f"{selected_symbol} Price & Moving Averages",
        xaxis_rangeslider_visible=False,
        height=450,
    )
    st.plotly_chart(fig_price, width="stretch")

    fig_vol = px.bar(sym_df, x="date", y="volume", title=f"{selected_symbol} Daily Trading Volume", height=260)
    st.plotly_chart(fig_vol, width="stretch")

with tab2:
    col_a, col_b = st.columns(2)
    with col_a:
        fig_hist = px.histogram(
            sym_df.dropna(subset=["return"]),
            x="return",
            nbins=60,
            marginal="box",
            title="Daily Return Distribution (Fat Tails / Skew)",
        )
        st.plotly_chart(fig_hist, width="stretch")
    with col_b:
        if "volatility_20" in sym_df.columns:
            fig_roll = px.line(sym_df, x="date", y="volatility_20", title="20-Day Rolling Volatility")
            st.plotly_chart(fig_roll, width="stretch")

with tab3:
    candidate_corr_cols = [
        "return",
        "return_5d",
        "volatility_20",
        "rsi_14",
        "volume_change",
        "intraday_range",
        "excess_return_1d",
        "sector_excess_return",
        "target",
    ]
    corr_cols = [c for c in candidate_corr_cols if c in sym_df.columns]
    corr_matrix = sym_df[corr_cols].corr()
    fig_corr = px.imshow(
        corr_matrix,
        text_auto=".2f",
        color_continuous_scale="RdBu_r",
        zmin=-1,
        zmax=1,
        title=f"{selected_symbol} Feature Correlation Matrix",
    )
    st.plotly_chart(fig_corr, width="stretch")

    universe_window = equities_df[
        (equities_df["date"].dt.date >= start_date) & (equities_df["date"].dt.date <= end_date)
    ]
    if not universe_window.empty and universe_window["sector"].nunique() > 1:
        universe_window = universe_window.assign(positive_return=universe_window["return"].gt(0).astype(float))
        sector_perf = (
            universe_window.groupby("sector")
            .agg(
                mean_daily_return=("return", "mean"),
                daily_volatility=("return", "std"),
                up_day_rate=("positive_return", "mean"),
            )
            .reset_index()
        )
        fig_sec = px.scatter(
            sector_perf,
            x="daily_volatility",
            y="mean_daily_return",
            size="up_day_rate",
            color="sector",
            title="Sector Risk-Return Profile (Full Universe)",
        )
        st.plotly_chart(fig_sec, width="stretch")

with tab4:
    st.subheader(f"Next-Session Direction Estimate — {selected_symbol}")
    latest_row = sym_df.iloc[[-1]]
    latest_date_str = latest_row["date"].dt.strftime("%Y-%m-%d").iloc[0]
    latest_close = latest_row["close"].iloc[0]
    st.caption(
        f"Based on market close on **{latest_date_str}** (${latest_close:,.2f}) — "
        "strictly informational, not investment advice."
    )

    forecast_cols = st.columns(len(models))
    for idx, (m_name, bundle) in enumerate(models.items()):
        est = bundle["estimator"]
        f_cols = get_model_features(bundle, list(latest_row.columns))
        if f_cols and valid_inputs(latest_row, f_cols).all():
            prob_up = float(est.predict_proba(latest_row[f_cols])[0, 1])
            signal = "UP ▲" if prob_up >= 0.5 else "UNCHANGED / DOWN ▼"
            forecast_cols[idx].metric(
                label=m_name,
                value=signal,
                delta=f"P(Up): {prob_up:.1%}",
            )
        else:
            forecast_cols[idx].info(f"{m_name}: inputs unavailable for this session.")

    st.divider()

    st.caption("The estimate uses the last session in your selected range. Historical predictions can overlap training dates (Logistic Regression/Random Forest: before 2023; XGBoost: through May 2023). They are not fresh test results.")
    comp_path = ROOT / COMMON_COMPARISON
    if comp_path.exists():
        comp_df = pd.read_csv(comp_path)
        st.subheader("Saved Model Evaluation — Same Stock Sessions")
        st.caption("The common comparison uses the same stock rows for every model. XGBoost has 17 inputs; the other models use seven. Training setups differ. Filters and daily refresh do not recompute these saved scores. A high up-day recall alone does not show useful prediction.")
        fmt_map = {
            "cv_roc_auc": "{:.4f}",
            "test_roc_auc": "{:.4f}",
            "test_accuracy": "{:.2%}",
            "test_balanced_acc": "{:.2%}",
            "test_f1": "{:.4f}",
            "test_log_loss": "{:.4f}",
            "test_brier": "{:.4f}",
            "recall_down": "{:.2%}",
            "recall_up": "{:.2%}",
        }
        active_fmt = {k: v for k, v in fmt_map.items() if k in comp_df.columns}
        st.dataframe(comp_df.style.format(active_fmt), width="stretch")
    else:
        st.info("Saved comparison not found. Run the last cell of notebooks/XGBoost_Test.ipynb to rebuild it.")

    model_choice = st.selectbox("Select Model for Historical Probability Inspection", list(models.keys()))
    active_bundle = models[model_choice]
    estimator = active_bundle["estimator"]
    feat_cols = get_model_features(active_bundle, list(sym_df.columns))

    if feat_cols:
        valid = valid_inputs(sym_df, feat_cols)
        sym_df["pred_prob_up"] = np.nan
        if valid.any():
            sym_df.loc[valid, "pred_prob_up"] = estimator.predict_proba(sym_df.loc[valid, feat_cols])[:, 1]
        if not valid.all():
            st.caption(f"Skipped {int((~valid).sum())} sessions with missing model inputs.")
        fig_prob = px.line(
            sym_df,
            x="date",
            y="pred_prob_up",
            title=f"{selected_symbol} Predicted P(Next-Day Return > 0) — {model_choice}",
        )
        fig_prob.add_hline(y=0.5, line_dash="dash", line_color="red")
        st.plotly_chart(fig_prob, width="stretch")
    else:
        st.warning("Required feature columns for the selected model are missing from `features.csv`.")