import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import streamlit as st
import gymnasium as gym
from gymnasium import spaces
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
from xgboost import XGBRegressor
from stable_baselines3 import PPO

st.set_page_config(
    page_title="AI Electricity Forecasting & PPO Smart Energy Dashboard",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container { padding-top: 1rem !important; padding-bottom: 0.5rem !important; max-width: 98% !important; }
    .stButton > button {
        width: 100%;
        border-radius: 6px;
        min-height: 2.6em;
        height: auto;
        padding: 0.45rem 0.75rem;
        font-weight: 600;
        white-space: nowrap;
    }
    .skeleton-box {
        background: linear-gradient(90deg, #f2f4f7 25%, #e4e7ed 50%, #f2f4f7 75%);
        background-size: 200% 100%;
        animation: pulse 1.4s infinite ease-in-out;
        border-radius: 6px;
        margin-bottom: 10px;
    }
    @keyframes pulse {
        0% { background-position: 200% 0; }
        100% { background-position: -200% 0; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("AI-Based Electricity Forecasting & Smart Energy Management")


def paired_num_slider(label, min_val, max_val, default_val, step, key_prefix, container=st):
    """Renders a manual number_input + slider kept in sync via session_state."""
    num_key = f"{key_prefix}_num"
    sld_key = f"{key_prefix}_sld"

    is_int = isinstance(min_val, int) and isinstance(max_val, int) and isinstance(step, int)
    if is_int:
        min_val, max_val, default_val, step = int(min_val), int(max_val), int(default_val), int(step)
    else:
        min_val, max_val, default_val, step = float(min_val), float(max_val), float(default_val), float(step)

    default_val = max(min_val, min(max_val, default_val))

    if num_key not in st.session_state:
        st.session_state[num_key] = default_val
    if sld_key not in st.session_state:
        st.session_state[sld_key] = default_val

    st.session_state[num_key] = max(min_val, min(max_val, st.session_state[num_key]))
    st.session_state[sld_key] = max(min_val, min(max_val, st.session_state[sld_key]))

    def _from_num():
        val = max(min_val, min(max_val, st.session_state[num_key]))
        st.session_state[num_key] = val
        st.session_state[sld_key] = val

    def _from_sld():
        st.session_state[num_key] = st.session_state[sld_key]

    container.number_input(
        f"{label} (Manual)",
        min_value=min_val,
        max_value=max_val,
        step=step,
        key=num_key,
        on_change=_from_num,
    )
    container.slider(
        label,
        min_value=min_val,
        max_value=max_val,
        step=step,
        key=sld_key,
        on_change=_from_sld,
    )
    return st.session_state[num_key]


def format_time_axis(ax):
    """Prevents overlapping timestamp labels on Matplotlib time-series charts."""
    locator = mdates.AutoDateLocator(minticks=5, maxticks=9)
    formatter = mdates.ConciseDateFormatter(locator)
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(formatter)
    ax.tick_params(axis="x", rotation=20)


def resolve_file(folder, base_name, exts):
    for ext in exts:
        candidate = os.path.join(folder, f"{base_name}{ext}")
        if os.path.exists(candidate):
            return candidate
    return None


def classify_action(mw):
    if mw > 0.02:
        return f"Charge (+{mw:.2f} MW)"
    if mw < -0.02:
        return f"Discharge ({mw:.2f} MW)"
    return "Hold (0.00 MW)"


def build_obs_vector(soc, dem_mw, sol_mw, wnd_mw, p_curr, p_next):
    net_l = float(dem_mw - sol_mw - wnd_mw)
    return np.array([
        np.clip(soc, 0.0, 1.0),
        np.clip(dem_mw / 2.5, 0.0, 2.0),
        np.clip(sol_mw / 2.5, 0.0, 2.0),
        np.clip(wnd_mw / 2.5, 0.0, 2.0),
        np.clip(p_curr / 10.0, 0.0, 2.0),
        np.clip((p_next - p_curr) / 6.0, -2.0, 2.0),
        np.clip(net_l / 2.5, -2.0, 2.0),
    ], dtype=np.float32)


def explain_step_decision(controller, batt_mw, p_curr, p_next, dem_mw, ren_mw, soc, constraint):
    surplus = ren_mw - dem_mw
    net_load = dem_mw - ren_mw
    price_trend = p_next - p_curr

    if controller == "Rule-Based":
        if batt_mw > 0.02:
            msg = (
                f"Rule triggered **Charge**: tariff is `₹{p_curr:.2f}/kWh` (≤ ₹4.50) "
                f"or renewable surplus is `{surplus:+.2f} MW` with SOC `< 0.85`."
            )
        elif batt_mw < -0.02:
            msg = (
                f"Rule triggered **Discharge**: peak tariff is `₹{p_curr:.2f}/kWh` (≥ ₹7.20) "
                f"or tariff is dropping (`Δ₹{price_trend:+.2f}`) from an elevated price."
            )
        else:
            msg = (
                f"No fixed threshold met at `₹{p_curr:.2f}/kWh` and net load `{net_load:+.2f} MW`, "
                f"so the rule controller **Holds**."
            )
    else:
        if batt_mw > 0.02:
            msg = (
                f"PPO policy chose to **Charge** (`{batt_mw:+.2f} MW`) at `₹{p_curr:.2f}/kWh` "
                f"(next hour `₹{p_next:.2f}`, renewables `{ren_mw:.2f} MW`) to store lower-cost energy "
                f"and raise SOC to `{soc:.3f}`."
            )
        elif batt_mw < -0.02:
            msg = (
                f"PPO policy chose to **Discharge** (`{batt_mw:+.2f} MW`) at `₹{p_curr:.2f}/kWh` "
                f"against net load `{net_load:+.2f} MW`, reducing grid import while keeping SOC at `{soc:.3f}`."
            )
        else:
            msg = (
                f"PPO policy chose to **Hold** at `₹{p_curr:.2f}/kWh` (next `₹{p_next:.2f}`, SOC `{soc:.3f}`), "
                f"balancing round-trip efficiency (`η`) and future price/load opportunities."
            )

    if constraint != "Unconstrained":
        msg += f" **Physical limit applied:** *{constraint}*."
    return msg


@st.cache_data(show_spinner="Loading cached forecasts or training Linear Regression, Random Forest, and XGBoost once...")
def load_or_train_forecasters(feat_path, proc_dir):
    df_feat = pd.read_parquet(feat_path)
    df_feat["Timestamp"] = pd.to_datetime(df_feat["Timestamp"])
    peak_demand = max(float(df_feat["Demand"].max()), 1.0)
    scale_factor = 2.0 / peak_demand

    cache_preds = os.path.join(proc_dir, "test_preds_all_models.parquet")
    cache_metrics = os.path.join(proc_dir, "forecast_metrics_all_models.csv")
    cache_best = os.path.join(proc_dir, "best_models.json")

    if os.path.exists(cache_preds) and os.path.exists(cache_metrics) and os.path.exists(cache_best):
        test_out = pd.read_parquet(cache_preds)
        test_out["Timestamp"] = pd.to_datetime(test_out["Timestamp"])
        metrics_df = pd.read_csv(cache_metrics)
        with open(cache_best, "r", encoding="utf-8") as f:
            best_models = json.load(f)
        return test_out, metrics_df, best_models, scale_factor

    train_mask = df_feat["Timestamp"] < "2025-01-01"
    test_mask = df_feat["Timestamp"] >= "2025-01-01"
    drop_cols = {"Timestamp", "target_Demand_t1", "target_Solar_t1", "target_Wind_t1"}
    feature_cols = [c for c in df_feat.columns if c not in drop_cols]

    X_train = df_feat.loc[train_mask, feature_cols]
    X_test = df_feat.loc[test_mask, feature_cols]

    weather_cols = [c for c in df_feat.columns if any(k in c.lower() for k in ["temp", "humid", "solar_rad", "wind_speed", "cloud", "precip", "irrad"])]
    test_out = pd.DataFrame({
        "Timestamp": df_feat.loc[test_mask, "Timestamp"].values,
        "Price_Rs_kWh": df_feat.loc[test_mask, "Price_Rs_kWh"].values,
    })
    for wc in weather_cols:
        test_out[wc] = df_feat.loc[test_mask, wc].values

    metrics_rows = []
    best_models = {}

    for target in ["Demand", "Solar", "Wind"]:
        y_col = f"target_{target}_t1"
        y_train = df_feat.loc[train_mask, y_col]
        y_test = df_feat.loc[test_mask, y_col]
        test_out[f"Actual_{target}"] = y_test.values

        lr = LinearRegression().fit(X_train, y_train)
        rf = RandomForestRegressor(n_estimators=60, max_depth=12, n_jobs=-1, random_state=42).fit(X_train, y_train)

        if target == "Demand":
            xgb = XGBRegressor(
                n_estimators=220, learning_rate=0.05, max_depth=6,
                subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
            ).fit(X_train, y_train)
            preds_dict = {
                "Linear Regression": lr.predict(X_test),
                "Random Forest": rf.predict(X_test),
                "XGBoost": xgb.predict(X_test),
            }
        else:
            delta_tr = y_train - df_feat.loc[train_mask, target]
            base_te = df_feat.loc[test_mask, target].values
            xgb_d = XGBRegressor(
                n_estimators=300, learning_rate=0.03, max_depth=7,
                subsample=0.85, colsample_bytree=0.85, random_state=42, n_jobs=-1
            ).fit(X_train, delta_tr)
            preds_dict = {
                "Linear Regression": np.clip(lr.predict(X_test), 0.0, None),
                "Random Forest": np.clip(rf.predict(X_test), 0.0, None),
                "XGBoost": np.clip(base_te + xgb_d.predict(X_test), 0.0, None),
            }

        best_r2 = -np.inf
        best_name = "XGBoost"
        mean_val = max(float(np.mean(y_test)), 1e-6)

        for model_name, pred_arr in preds_dict.items():
            col_key = model_name.replace(" ", "_")
            test_out[f"Pred_{target}_{col_key}"] = pred_arr

            r2 = r2_score(y_test, pred_arr)
            mae_gw = mean_absolute_error(y_test / 1000.0, pred_arr / 1000.0)
            rmse_gw = root_mean_squared_error(y_test / 1000.0, pred_arr / 1000.0)
            mae_mg = mean_absolute_error(y_test * scale_factor, pred_arr * scale_factor)
            mae_pct = (mean_absolute_error(y_test, pred_arr) / mean_val) * 100.0

            if r2 > best_r2:
                best_r2 = r2
                best_name = model_name

            metrics_rows.append({
                "Target": target,
                "Model": model_name,
                "MAE (GW)": round(mae_gw, 4),
                "RMSE (GW)": round(rmse_gw, 4),
                "MAE (Microgrid MW)": round(mae_mg, 4),
                "MAE (%)": round(mae_pct, 2),
                "R² Score": round(r2, 4),
            })

        best_models[target] = best_name
        test_out[f"Pred_{target}"] = test_out[f"Pred_{target}_{best_name.replace(' ', '_')}"]

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df["Selected Best"] = metrics_df.apply(
        lambda r: "★ Best" if best_models[r["Target"]] == r["Model"] else "", axis=1
    )

    test_out.to_parquet(cache_preds, index=False)
    metrics_df.to_csv(cache_metrics, index=False)
    with open(cache_best, "w", encoding="utf-8") as f:
        json.dump(best_models, f, indent=2)

    return test_out, metrics_df, best_models, scale_factor


# Sidebar configuration
default_proc = r"D:\VS CODE\AIML EL\processed"
proc_dir = st.sidebar.text_input("Processed Artifacts Folder", value=default_proc)

st.sidebar.subheader("Microgrid Simulation Parameters")
cap_mwh = paired_num_slider(
    "Battery Capacity (MWh)", min_val=0.1, max_val=20.0, default_val=2.0, step=0.1, key_prefix="cap_mwh", container=st.sidebar
)
max_p_mw = paired_num_slider(
    "Max Charge/Discharge Power (MW)", min_val=0.1, max_val=10.0, default_val=1.0, step=0.05, key_prefix="max_p_mw", container=st.sidebar
)
eff = paired_num_slider(
    "Battery Efficiency", min_val=0.50, max_val=1.00, default_val=0.90, step=0.01, key_prefix="eff", container=st.sidebar
)
peak_cap_mw = paired_num_slider(
    "Peak Charge Grid Headroom Cap (MW)", min_val=0.50, max_val=10.00, default_val=1.90, step=0.05, key_prefix="peak_cap_mw", container=st.sidebar
)


class DashboardMicrogridEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self, demand_mw, solar_mw, wind_mw, price_rs_kwh,
        cap_mwh=2.0, max_p_mw=1.0, eff=0.90, soc_min=0.20, soc_max=0.90, peak_cap_mw=1.90
    ):
        super().__init__()
        self.demand = np.asarray(demand_mw, dtype=np.float32)
        self.solar = np.asarray(solar_mw, dtype=np.float32)
        self.wind = np.asarray(wind_mw, dtype=np.float32)
        self.price = np.asarray(price_rs_kwh, dtype=np.float32)
        self.total_len = len(self.demand) - 1
        self.cap_mwh, self.max_p_mw, self.eff = cap_mwh, max_p_mw, eff
        self.soc_min, self.soc_max, self.peak_cap_mw = soc_min, soc_max, peak_cap_mw
        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(1,), dtype=np.float32)
        self.observation_space = spaces.Box(low=-2.0, high=2.0, shape=(7,), dtype=np.float32)

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.t = 0
        self.soc = 0.50
        return self._get_obs(), {}

    def _get_obs(self):
        p_curr = float(self.price[self.t])
        p_next = float(self.price[min(self.t + 1, self.total_len)])
        return build_obs_vector(
            self.soc,
            float(self.demand[self.t]),
            float(self.solar[self.t]),
            float(self.wind[self.t]),
            p_curr,
            p_next,
        )

    def step(self, action):
        step_idx = self.t
        prev_soc = self.soc
        raw_norm = float(np.clip(action[0], -1.0, 1.0))
        cmd_mw = raw_norm * self.max_p_mw
        p_curr = float(self.price[step_idx])
        p_next = float(self.price[min(step_idx + 1, self.total_len)])
        dem_t = float(self.demand[step_idx])
        sol_t = float(self.solar[step_idx])
        wnd_t = float(self.wind[step_idx])
        ren_t = sol_t + wnd_t
        base_net_mw = max(0.0, dem_t - ren_t)

        constraint_note = "Unconstrained"
        if cmd_mw >= 0:
            headroom_mw = max(0.0, self.peak_cap_mw - base_net_mw)
            allowed_in_mw = min(cmd_mw, headroom_mw)
            max_in_mwh = (self.soc_max - self.soc) * self.cap_mwh / self.eff
            actual_in_mwh = float(np.clip(allowed_in_mw, 0.0, max(0.0, max_in_mwh)))
            if cmd_mw > 0.02 and actual_in_mwh < cmd_mw - 0.02:
                constraint_note = "Capped by Peak Grid Headroom" if headroom_mw < cmd_mw else "Capped by Max SOC (90%)"
            self.soc += (actual_in_mwh * self.eff) / self.cap_mwh
            batt_net_mw = actual_in_mwh
        else:
            max_out_mwh = (self.soc - self.soc_min) * self.cap_mwh * self.eff
            actual_out_mwh = float(np.clip(-cmd_mw, 0.0, max(0.0, max_out_mwh)))
            if -cmd_mw > 0.02 and actual_out_mwh < -cmd_mw - 0.02:
                constraint_note = "Capped by Min SOC Reserve (20%)"
            self.soc -= (actual_out_mwh / self.eff) / self.cap_mwh
            batt_net_mw = -actual_out_mwh

        grid_import_mw = max(0.0, base_net_mw + batt_net_mw)
        cost_rs = grid_import_mw * 1000.0 * p_curr
        ren_used_mw = min(ren_t, dem_t + max(0.0, batt_net_mw))
        ren_util_pct = (ren_used_mw / ren_t * 100.0) if ren_t > 1e-6 else 100.0
        served_mw = ren_used_mw + max(0.0, -batt_net_mw) + grid_import_mw
        unmet_mw = max(0.0, (dem_t + max(0.0, batt_net_mw)) - served_mw)

        self.t += 1
        terminated = self.t >= self.total_len
        return self._get_obs(), 0.0, terminated, False, {
            "step": step_idx,
            "price_rs_kwh": p_curr,
            "next_price_rs_kwh": p_next,
            "demand_mw": dem_t,
            "solar_mw": sol_t,
            "wind_mw": wnd_t,
            "raw_action_norm": raw_norm,
            "cost_rs": cost_rs,
            "grid_import_mw": grid_import_mw,
            "prev_soc": prev_soc,
            "soc": self.soc,
            "batt_net_mw": batt_net_mw,
            "ren_util_pct": ren_util_pct,
            "unmet_mw": unmet_mw,
            "constraint": constraint_note,
        }


def rule_based_action(obs):
    soc, dem_n, sol_n, wnd_n, price_n, price_delta, _ = obs
    dem, sol, wnd, price = dem_n * 2.5, sol_n * 2.5, wnd_n * 2.5, price_n * 10.0
    surplus = (sol + wnd) - dem
    if price <= 4.5 or (surplus > 0.15 and soc < 0.85):
        return np.array([0.85], dtype=np.float32)
    if price >= 7.2 or (price_delta < -0.15 and price >= 6.5):
        return np.array([-0.85], dtype=np.float32)
    return np.array([0.0], dtype=np.float32)


def rollout(env, preds_df, scale_factor, ppo_model=None):
    obs, _ = env.reset()
    rows = []
    controller_name = "PPO" if ppo_model is not None else "Rule-Based"
    while env.t < env.total_len:
        idx = env.t
        p_curr = float(preds_df["Price_Rs_kWh"].iloc[idx])
        p_next = float(preds_df["Price_Rs_kWh"].iloc[min(idx + 1, len(preds_df) - 1)])
        p_dem = float(preds_df["Pred_Demand"].iloc[idx]) * scale_factor
        p_sol = float(preds_df["Pred_Solar"].iloc[idx]) * scale_factor
        p_wnd = float(preds_df["Pred_Wind"].iloc[idx]) * scale_factor
        obs_in = build_obs_vector(env.soc, p_dem, p_sol, p_wnd, p_curr, p_next)

        action = ppo_model.predict(obs_in, deterministic=True)[0] if ppo_model is not None else rule_based_action(obs_in)
        obs, _, terminated, _, info = env.step(action)
        info["timestamp"] = preds_df["Timestamp"].iloc[idx]
        info["pred_demand_mw"] = p_dem
        info["pred_solar_mw"] = p_sol
        info["pred_wind_mw"] = p_wnd
        info["action_mode"] = classify_action(info["batt_net_mw"])
        info["explanation"] = explain_step_decision(
            controller_name,
            info["batt_net_mw"],
            p_curr,
            p_next,
            info["demand_mw"],
            info["solar_mw"] + info["wind_mw"],
            info["soc"],
            info["constraint"],
        )
        rows.append(info)
        if terminated:
            break
    return pd.DataFrame(rows)


def build_sim_figure(ts_sim, rb_df, ppo_df, sh, up_to_idx):
    end_i = max(1, min(sh, up_to_idx + 1))
    t_sub = ts_sim.iloc[:end_i]
    fig, axes = plt.subplots(3, 1, figsize=(11, 8), sharex=True)

    axes[0].plot(t_sub, np.cumsum(rb_df["cost_rs"].iloc[:end_i]) / 1e5, label="Rule-Based Cumulative Cost (₹ L)")
    if ppo_df is not None:
        axes[0].plot(t_sub, np.cumsum(ppo_df["cost_rs"].iloc[:end_i]) / 1e5, label="PPO Cumulative Cost (₹ L)")
    axes[0].axvline(t_sub.iloc[-1], color="#6b7280", linestyle=":", linewidth=1.2)
    axes[0].set_ylabel("Cumulative Cost (₹ L)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_sub, rb_df["soc"].iloc[:end_i], label="Rule-Based SOC")
    if ppo_df is not None:
        axes[1].plot(t_sub, ppo_df["soc"].iloc[:end_i], label="PPO SOC")
    axes[1].axvline(t_sub.iloc[-1], color="#6b7280", linestyle=":", linewidth=1.2)
    axes[1].set_ylabel("Battery SOC")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_sub, rb_df["batt_net_mw"].iloc[:end_i], alpha=0.75, label="Rule-Based Batt Power (+Charge / -Discharge MW)")
    if ppo_df is not None:
        axes[2].plot(t_sub, ppo_df["batt_net_mw"].iloc[:end_i], alpha=0.85, label="PPO Batt Power (+Charge / -Discharge MW)")
    axes[2].axhline(0, color="#111827", linewidth=0.8)
    axes[2].axvline(t_sub.iloc[-1], color="#6b7280", linestyle=":", linewidth=1.2)
    axes[2].set_ylabel("Battery MW")
    format_time_axis(axes[2])
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    plt.tight_layout()
    return fig


feat_path = resolve_file(proc_dir, "step3_features", [".parquet"])
ppo_path = resolve_file(proc_dir, "best_ppo_energy_agent", [".zip", ""])

if not feat_path:
    st.warning("Could not find `step3_features.parquet` in the specified folder. Check the folder path in the sidebar.")
    st.stop()

test_preds, metrics_df, best_models, scale_factor = load_or_train_forecasters(feat_path, proc_dir)
ppo_model = PPO.load(ppo_path) if ppo_path else None

tab_fc, tab_sim, tab_logs = st.tabs([
    "1. Forecasting Models & Best-Model Picker",
    "2. Real-Time Weather & PPO vs. Rule-Based Simulation",
    "3. Training Logs & Saved Figures",
])

# ==================== TAB 1: MULTI-MODEL FORECASTING ====================
with tab_fc:
    st.subheader("Model Comparison: Linear Regression vs. Random Forest vs. XGBoost")

    b1, b2, b3 = st.columns(3)
    with b1:
        st.info(f"**Demand Auto-Best:** {best_models['Demand']}")
        sel_dem_model = st.selectbox(
            "Active Forecast Model for Demand",
            ["XGBoost", "Random Forest", "Linear Regression"],
            index=["XGBoost", "Random Forest", "Linear Regression"].index(best_models["Demand"]),
        )
    with b2:
        st.info(f"**Solar Auto-Best:** {best_models['Solar']}")
        sel_sol_model = st.selectbox(
            "Active Forecast Model for Solar",
            ["XGBoost", "Random Forest", "Linear Regression"],
            index=["XGBoost", "Random Forest", "Linear Regression"].index(best_models["Solar"]),
        )
    with b3:
        st.info(f"**Wind Auto-Best:** {best_models['Wind']}")
        sel_wnd_model = st.selectbox(
            "Active Forecast Model for Wind",
            ["XGBoost", "Random Forest", "Linear Regression"],
            index=["XGBoost", "Random Forest", "Linear Regression"].index(best_models["Wind"]),
        )

    test_preds["Pred_Demand"] = test_preds[f"Pred_Demand_{sel_dem_model.replace(' ', '_')}"]
    test_preds["Pred_Solar"] = test_preds[f"Pred_Solar_{sel_sol_model.replace(' ', '_')}"]
    test_preds["Pred_Wind"] = test_preds[f"Pred_Wind_{sel_wnd_model.replace(' ', '_')}"]

    st.dataframe(metrics_df, width="stretch", hide_index=True)

    st.markdown("---")
    st.subheader("Visual Comparison Across All Models")

    max_h = max(24, len(test_preds) - 1)
    col_w1, col_w2 = st.columns(2)
    with col_w1:
        win_len = paired_num_slider(
            "Forecast Inspection Window (Hours)",
            min_val=1,
            max_val=max_h,
            default_val=min(168, max_h),
            step=1,
            key_prefix="win_len",
        )
    with col_w2:
        max_start = max(0, len(test_preds) - int(win_len))
        start_idx = paired_num_slider(
            "Start Hour Index",
            min_val=0,
            max_val=max_start,
            default_val=0,
            step=1,
            key_prefix="start_idx",
        )

    c_sel1, c_sel2 = st.columns([1, 2])
    with c_sel1:
        target_sel = st.selectbox("Select Energy Series", ["Demand", "Solar", "Wind"])
    with c_sel2:
        models_to_plot = st.multiselect(
            "Models to Overlay on Chart",
            ["Linear Regression", "Random Forest", "XGBoost"],
            default=["Linear Regression", "Random Forest", "XGBoost"],
        )

    fig, ax = plt.subplots(figsize=(11, 4.2))
    s_i = int(start_idx)
    e_i = s_i + int(win_len)
    sub_p = test_preds.iloc[s_i:e_i]

    ax.plot(sub_p["Timestamp"], sub_p[f"Actual_{target_sel}"], color="#111827", linewidth=2.0, label=f"Actual {target_sel} (MW)")

    style_map = {
        "Linear Regression": ("#ef4444", ":", 1.4),
        "Random Forest": ("#10b981", "-.", 1.5),
        "XGBoost": ("#f59e0b", "--", 1.8),
    }
    for m_name in models_to_plot:
        col_k = m_name.replace(" ", "_")
        colr, ls, lw = style_map[m_name]
        badge = " (Best)" if best_models[target_sel] == m_name else ""
        ax.plot(sub_p["Timestamp"], sub_p[f"Pred_{target_sel}_{col_k}"], color=colr, linestyle=ls, linewidth=lw, label=f"{m_name}{badge}")

    ax.set_ylabel("Power (MW)")
    ax.set_title(f"{target_sel}: Actual vs. Linear Regression, Random Forest & XGBoost")
    format_time_axis(ax)
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# Run rollouts using active forecasts
rb_env = DashboardMicrogridEnv(
    test_preds["Actual_Demand"] * scale_factor,
    test_preds["Actual_Solar"] * scale_factor,
    test_preds["Actual_Wind"] * scale_factor,
    test_preds["Price_Rs_kWh"],
    cap_mwh=cap_mwh, max_p_mw=max_p_mw, eff=eff, peak_cap_mw=peak_cap_mw,
)
rb_df = rollout(rb_env, test_preds, scale_factor, ppo_model=None)

if ppo_model is not None:
    ppo_env = DashboardMicrogridEnv(
        test_preds["Actual_Demand"] * scale_factor,
        test_preds["Actual_Solar"] * scale_factor,
        test_preds["Actual_Wind"] * scale_factor,
        test_preds["Price_Rs_kWh"],
        cap_mwh=cap_mwh, max_p_mw=max_p_mw, eff=eff, peak_cap_mw=peak_cap_mw,
    )
    ppo_df = rollout(ppo_env, test_preds, scale_factor, ppo_model=ppo_model)
else:
    ppo_df = None

# ==================== TAB 2: REAL-TIME WEATHER & PPO SIMULATION ====================
with tab_sim:
    rb_cost = rb_df["cost_rs"].sum()
    rb_peak = rb_df["grid_import_mw"].max()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Rule-Based Total Cost", f"₹{rb_cost:,.0f}", f"Peak: {rb_peak:.3f} MW")
    if ppo_df is not None:
        ppo_cost = ppo_df["cost_rs"].sum()
        sav_rs = rb_cost - ppo_cost
        sav_pct = (sav_rs / rb_cost * 100.0) if rb_cost > 0 else 0.0
        k2.metric("PPO Total Cost", f"₹{ppo_cost:,.0f}", f"Saved: ₹{sav_rs:,.0f} ({sav_pct:.2f}%)")
        k3.metric("Peak Grid Import (PPO)", f"{ppo_df['grid_import_mw'].max():.3f} MW", f"Avg SOC: {ppo_df['soc'].mean():.3f}")
        k4.metric("Renewable Utilization", f"{ppo_df['ren_util_pct'].mean():.1f}%", f"Unmet MW: {ppo_df['unmet_mw'].sum():.2f}")

    st.markdown("---")
    st.subheader("Real-Time Step Inspector (Weather, Price & PPO vs. Rule-Based Action)")

    max_sim_h = max(1, len(rb_df))
    sim_hours = paired_num_slider(
        "Simulation Window (Hours)",
        min_val=1,
        max_val=max_sim_h,
        default_val=min(168, max_sim_h),
        step=1,
        key_prefix="sim_hours",
    )
    sh = int(sim_hours)

    inspect_step = paired_num_slider(
        "Inspect Real-Time Hour Step",
        min_val=0,
        max_val=max(0, sh - 1),
        default_val=0,
        step=1,
        key_prefix="inspect_step",
    )
    st_i = int(inspect_step)
    rb_row = rb_df.iloc[st_i]
    ppo_row = ppo_df.iloc[st_i] if ppo_df is not None else None

    st.markdown(
        f"**Timestamp:** `{rb_row['timestamp']}` • **Current Tariff:** `₹{rb_row['price_rs_kwh']:.2f}/kWh` • "
        f"**Next-Hour Tariff:** `₹{rb_row['next_price_rs_kwh']:.2f}/kWh`"
    )

    raw_weather_cols = [c for c in test_preds.columns if any(k in c.lower() for k in ["temp", "humid", "solar_rad", "wind_speed", "cloud", "precip", "irrad"])]
    w_cols = st.columns(4)
    w_cols[0].metric("Microgrid Load (MW)", f"{rb_row['demand_mw']:.3f} MW", f"Pred: {rb_row['pred_demand_mw']:.3f} MW")
    w_cols[1].metric("Solar Gen (MW)", f"{rb_row['solar_mw']:.3f} MW", f"Pred: {rb_row['pred_solar_mw']:.3f} MW")
    w_cols[2].metric("Wind Gen (MW)", f"{rb_row['wind_mw']:.3f} MW", f"Pred: {rb_row['pred_wind_mw']:.3f} MW")
    if raw_weather_cols:
        sample_w = raw_weather_cols[0]
        w_cols[3].metric(f"Weather ({sample_w})", f"{test_preds[sample_w].iloc[st_i]:.2f}", f"Tariff: ₹{rb_row['price_rs_kwh']:.2f}")
    else:
        net_mw = rb_row["demand_mw"] - (rb_row["solar_mw"] + rb_row["wind_mw"])
        w_cols[3].metric("Net Load Before Battery", f"{net_mw:.3f} MW", f"Tariff: ₹{rb_row['price_rs_kwh']:.2f}")

    if raw_weather_cols:
        extra_w = {wc: round(float(test_preds[wc].iloc[st_i]), 3) for wc in raw_weather_cols[:6]}
        st.caption("Weather Inputs at This Hour: " + " | ".join(f"**{k}**: {v}" for k, v in extra_w.items()))

    d1, d2 = st.columns(2)
    with d1:
        st.info(
            f"**Rule-Based Controller:** {rb_row['action_mode']}\n\n"
            f"SOC `{rb_row['prev_soc']:.3f} → {rb_row['soc']:.3f}` | Grid Import `{rb_row['grid_import_mw']:.3f} MW` | "
            f"Step Cost `₹{rb_row['cost_rs']:,.0f}`\n\n"
            f"{rb_row['explanation']}"
        )
    with d2:
        if ppo_row is not None:
            st.success(
                f"**PPO Agent (Raw Policy Output `a = {ppo_row['raw_action_norm']:+.2f}`):** {ppo_row['action_mode']}\n\n"
                f"SOC `{ppo_row['prev_soc']:.3f} → {ppo_row['soc']:.3f}` | Grid Import `{ppo_row['grid_import_mw']:.3f} MW` | "
                f"Step Cost `₹{ppo_row['cost_rs']:,.0f}`\n\n"
                f"{ppo_row['explanation']}"
            )

    if ppo_row is not None:
        obs_shown = build_obs_vector(
            ppo_row["prev_soc"],
            ppo_row["pred_demand_mw"],
            ppo_row["pred_solar_mw"],
            ppo_row["pred_wind_mw"],
            ppo_row["price_rs_kwh"],
            ppo_row["next_price_rs_kwh"],
        )
        obs_table = pd.DataFrame({
            "Observation State": [
                "1. Battery SOC",
                "2. Forecast Demand (norm)",
                "3. Forecast Solar (norm)",
                "4. Forecast Wind (norm)",
                "5. Current Tariff (norm)",
                "6. Price Delta t+1 - t (norm)",
                "7. Forecast Net Load (norm)",
            ],
            "Value Fed to PPO": np.round(obs_shown, 4),
        })
        with st.expander("Inspect 7-Feature PPO Observation Vector at Selected Step"):
            st.dataframe(obs_table, width="stretch", hide_index=True)

    with st.expander("Interactive 'What-If' Single-Hour Decision Probe"):
        p1, p2, p3 = st.columns(3)
        with p1:
            probe_soc = paired_num_slider("Probe SOC", 0.20, 0.90, float(rb_row["prev_soc"]), 0.01, "probe_soc")
            probe_dem = paired_num_slider("Probe Demand (MW)", 0.10, 4.00, round(float(rb_row["pred_demand_mw"]), 2), 0.05, "probe_dem")
        with p2:
            probe_sol = paired_num_slider("Probe Solar (MW)", 0.00, 3.00, round(float(rb_row["pred_solar_mw"]), 2), 0.05, "probe_sol")
            probe_wnd = paired_num_slider("Probe Wind (MW)", 0.00, 3.00, round(float(rb_row["pred_wind_mw"]), 2), 0.05, "probe_wnd")
        with p3:
            probe_p_curr = paired_num_slider("Current Tariff (₹/kWh)", 1.0, 15.0, round(float(rb_row["price_rs_kwh"]), 2), 0.1, "probe_p_curr")
            probe_p_next = paired_num_slider("Next Tariff (₹/kWh)", 1.0, 15.0, round(float(rb_row["next_price_rs_kwh"]), 2), 0.1, "probe_p_next")

        probe_obs = build_obs_vector(probe_soc, probe_dem, probe_sol, probe_wnd, probe_p_curr, probe_p_next)
        rb_act_mw = float(rule_based_action(probe_obs)[0]) * max_p_mw
        c_pr1, c_pr2 = st.columns(2)
        c_pr1.write(f"**Rule-Based Probe Action:** {classify_action(rb_act_mw)}")
        if ppo_model is not None:
            ppo_act_norm = float(ppo_model.predict(probe_obs, deterministic=True)[0][0])
            c_pr2.write(f"**PPO Probe Action:** {classify_action(ppo_act_norm * max_p_mw)} (raw action `{ppo_act_norm:+.2f}`)")

    ts_sim = test_preds["Timestamp"].iloc[:sh]

    # --- ONLY NEW ADDITION: ANIMATED SIMULATION PLAYBACK ---
    anim_col1, anim_col2, anim_col3 = st.columns([2, 1, 1])
    with anim_col1:
        play_anim = st.button("Play Step-by-Step Simulation Animation", type="primary")
    with anim_col2:
        anim_steps = st.number_input("Animate Hours", min_value=5, max_value=max(5, sh), value=min(36, sh), step=1)
    with anim_col3:
        step_delay = st.slider("Step Delay (s)", min_value=0.05, max_value=0.60, value=0.15, step=0.05)

    live_status = st.empty()
    chart_slot = st.empty()

    if play_anim:
        with chart_slot.container():
            st.markdown("<div class='skeleton-box' style='height:180px; width:100%;'></div>", unsafe_allow_html=True)
        time.sleep(0.35)
        chart_slot.empty()

        n_frames = min(int(anim_steps), sh)
        for idx in range(n_frames):
            r_cur = rb_df.iloc[idx]
            p_cur = ppo_df.iloc[idx] if ppo_df is not None else None
            status_txt = (
                f"**Animating Hour {idx + 1}/{n_frames}** (`{r_cur['timestamp']}`) • "
                f"Tariff: `₹{r_cur['price_rs_kwh']:.2f}/kWh` • "
                f"Rule-Based: `{r_cur['action_mode']}`"
            )
            if p_cur is not None:
                status_txt += f" • **PPO:** `{p_cur['action_mode']}` (SOC `{p_cur['soc']:.3f}`)"
            live_status.info(status_txt)

            fig_anim = build_sim_figure(ts_sim, rb_df, ppo_df, sh, idx)
            with chart_slot.container():
                st.pyplot(fig_anim)
            plt.close(fig_anim)
            time.sleep(float(step_delay))

        live_status.empty()
        fig_final = build_sim_figure(ts_sim, rb_df, ppo_df, sh, sh - 1)
        with chart_slot.container():
            st.pyplot(fig_final)
        plt.close(fig_final)
    else:
        fig2 = build_sim_figure(ts_sim, rb_df, ppo_df, sh, st_i)
        with chart_slot.container():
            st.pyplot(fig2)
        plt.close(fig2)

    st.subheader("Hourly Decision Log (Selected Window)")
    log_view = pd.DataFrame({
        "Step": rb_df["step"].iloc[:sh],
        "Timestamp": rb_df["timestamp"].iloc[:sh].astype(str),
        "Tariff (₹/kWh)": np.round(rb_df["price_rs_kwh"].iloc[:sh], 2),
        "Solar (MW)": np.round(rb_df["solar_mw"].iloc[:sh], 3),
        "Wind (MW)": np.round(rb_df["wind_mw"].iloc[:sh], 3),
        "Rule-Based Action": rb_df["action_mode"].iloc[:sh],
        "Rule-Based SOC": np.round(rb_df["soc"].iloc[:sh], 3),
    })
    if ppo_df is not None:
        log_view["PPO Action"] = ppo_df["action_mode"].iloc[:sh]
        log_view["PPO SOC"] = np.round(ppo_df["soc"].iloc[:sh], 3)
        log_view["PPO Cost (₹)"] = np.round(ppo_df["cost_rs"].iloc[:sh], 0)
        log_view["PPO Rationale"] = ppo_df["explanation"].iloc[:sh]
    log_view["Rule-Based Cost (₹)"] = np.round(rb_df["cost_rs"].iloc[:sh], 0)
    st.dataframe(log_view, width="stretch", hide_index=True)

# ==================== TAB 3: LOGS & SAVED FIGURES ====================
with tab_logs:
    iter_csv = resolve_file(proc_dir, "ppo_n_iter_results", [".csv", ""]) or resolve_file(proc_dir, "ppo_iteration_results", [".csv", ""])
    if iter_csv:
        st.subheader("PPO Training Iteration Log")
        st.dataframe(pd.read_csv(iter_csv), width="stretch", hide_index=True)
    fig_png = resolve_file(proc_dir, "step7_results", [".png", ""])
    if fig_png:
        st.subheader("Saved Evaluation Figure")
        st.image(fig_png, width="stretch")