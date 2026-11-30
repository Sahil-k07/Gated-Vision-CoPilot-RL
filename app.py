import os
import time
import tempfile
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import streamlit as st
import torch
from stable_baselines3 import PPO

from setup_dataset import download_or_generate_dataset, TELEMETRY_FILE
from systems.car_systems import GatedVisionRLEnv, CarSystems
from ENGINES.vision_engine import VisionEngine
from ENGINES.frame_interpolator import FrameInterpolator
from ENGINES.intent_engine import IntentEngineRL
from co_pilot_master import evaluate_policy

st.set_page_config(
    page_title="Gated-Vision-CoPilot RL Dashboard",
    page_icon="🚗",
    layout="wide",
)


# --- Cached Resource Loading ---
@st.cache_resource
def load_env_and_agent():
    if not os.path.exists(TELEMETRY_FILE):
        download_or_generate_dataset(num_frames=600)

    env = GatedVisionRLEnv(max_episode_steps=300)
    agent = IntentEngineRL(env)

    if os.path.exists(agent.ppo_path + ".zip"):
        agent.ppo_model = PPO.load(agent.ppo_path, env=env)
    else:
        agent.train_ppo(total_timesteps=15000)

    q_path = os.path.join("models", "q_table.npy")
    if os.path.exists(q_path):
        agent.q_table = np.load(q_path)
    else:
        agent.train_q_learning(episodes=120)

    return env, agent


def draw_hud_overlay(frame_bgr, action, hazard=0, est_dist=None):
    cam = cv2.resize(frame_bgr, (640, 320))
    if action == 1:
        color = (0, 200, 0)
        label = "GATE OPEN: FULL VISION (18.5 ms)"
    else:
        color = (0, 165, 255)
        label = "GATE CLOSED: INTERPOLATOR (1.5 ms)"

    cv2.rectangle(cam, (10, 10), (385, 44), (20, 20, 20), -1)
    cv2.rectangle(cam, (10, 10), (385, 44), color, 2)
    cv2.putText(cam, label, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

    if hazard == 1:
        cv2.rectangle(cam, (430, 10), (630, 44), (0, 0, 220), -1)
        cv2.putText(cam, "! BRAKING HAZARD !", (442, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

    if est_dist is not None:
        cv2.rectangle(cam, (10, 276), (255, 310), (20, 20, 20), -1)
        cv2.putText(cam, f"Est. Obstacle: {est_dist:.1f} m", (18, 299), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (100, 255, 180), 2)

    return cv2.cvtColor(cam, cv2.COLOR_BGR2RGB)


@st.cache_data
def run_episode_rollout(mode: str):
    env, agent = load_env_and_agent()
    obs, _ = env.reset(options={"random_start": False})
    done = False

    records = []
    frames_rgb = []
    cum_saved_ms = 0.0
    vision_calls = 0

    while not done:
        frame = env.current_frame.copy()
        telemetry = dict(env.current_telemetry)
        action = agent.predict(obs, mode=mode)

        obs, reward, terminated, truncated, info = env.step(action)
        done = terminated or truncated

        if action == 1:
            vision_calls += 1
        else:
            cum_saved_ms += (18.5 - 1.5)

        frames_rgb.append(draw_hud_overlay(frame, action, hazard=info["hazard"]))
        step_idx = len(records)
        records.append({
            "step": step_idx,
            "speed_kmh": telemetry["speed_kmh"],
            "steering_deg": telemetry["steering_angle_deg"],
            "accel_ms2": telemetry["acceleration_ms2"],
            "gt_dist_m": info["gt_dist_m"],
            "est_dist_m": info["est_dist_m"],
            "error_m": info["tracking_error_m"],
            "action": action,
            "compute_ms": info["compute_ms"],
            "uncertainty": info["uncertainty"],
            "hazard": info["hazard"],
            "reward": reward,
            "cum_saved_ms": cum_saved_ms,
            "gate_rate_pct": (vision_calls / (step_idx + 1)) * 100.0,
        })

    return pd.DataFrame(records), frames_rgb


@st.cache_data
def run_all_benchmarks():
    env, agent = load_env_and_agent()
    modes = ["always_vision", "always_interpolate", "random", "q_learning", "ppo"]
    return {m: evaluate_policy(env, agent, mode=m) for m in modes}


def process_custom_video(video_bytes: bytes, mode: str, cruise_speed: float, max_frames: int, frame_stride: int):
    _, agent = load_env_and_agent()
    vision_engine = VisionEngine()
    interpolator = FrameInterpolator()

    with tempfile.NamedTemporaryFile(delete=False, suffix=".mp4") as tmp:
        tmp.write(video_bytes)
        tmp_path = tmp.name

    frames_rgb = []
    records = []

    try:
        cap = cv2.VideoCapture(tmp_path)
        raw_idx = 0
        processed = 0
        prev_dist = None
        cum_saved_ms = 0.0
        vision_calls = 0

        # Anchor pass on first valid frame
        obs = None
        while cap.isOpened() and processed < max_frames:
            ret, raw_frame = cap.read()
            if not ret:
                break
            if raw_idx % frame_stride != 0:
                raw_idx += 1
                continue
            raw_idx += 1

            frame_small = cv2.resize(raw_frame, (320, 180))

            if processed == 0:
                action = 1
                perception = vision_engine.process_frame(frame_small, gt_hint=None)
                interpolator.update_anchor(frame_small, perception["estimated_distance_m"])
                est_accel = 0.0
            else:
                action = agent.predict(obs, mode=mode)
                if action == 1:
                    perception = vision_engine.process_frame(frame_small, gt_hint=None)
                    interpolator.update_anchor(frame_small, perception["estimated_distance_m"])
                else:
                    perception = interpolator.interpolate(frame_small, cruise_speed, est_accel)

            est_dist = perception["estimated_distance_m"]
            if prev_dist is not None:
                # Estimate longitudinal deceleration proxy from closing rate
                closing_rate = (est_dist - prev_dist) / (0.05 * frame_stride)
                est_accel = float(np.clip(closing_rate * 0.25, -4.5, 2.0))
            prev_dist = est_dist

            risk = CarSystems.compute_risk_score(cruise_speed, 0.0, est_dist)
            ttc = est_dist / max(cruise_speed / 3.6, 0.1)
            hazard_flag = 1 if (ttc < 1.2 or est_dist < 20.0 or est_accel <= -3.0) else 0

            obs = np.array([
                np.clip(cruise_speed / 120.0, 0.0, 1.0),
                0.0,
                np.clip(est_accel / 5.0, -1.0, 1.0),
                np.clip(est_dist / 70.0, 0.0, 1.0),
                np.clip(interpolator.consecutive_skips / 15.0, 0.0, 1.0),
                np.clip(perception["uncertainty"], 0.0, 1.0),
                risk,
            ], dtype=np.float32)

            if action == 1:
                vision_calls += 1
            else:
                cum_saved_ms += (18.5 - 1.5)

            frames_rgb.append(draw_hud_overlay(raw_frame, action, hazard=hazard_flag, est_dist=est_dist))
            records.append({
                "step": processed,
                "est_dist_m": est_dist,
                "action": action,
                "compute_ms": perception["compute_time_ms"],
                "uncertainty": perception["uncertainty"],
                "risk": risk,
                "hazard": hazard_flag,
                "cum_saved_ms": cum_saved_ms,
                "gate_rate_pct": (vision_calls / (processed + 1)) * 100.0,
            })
            processed += 1

        cap.release()
    finally:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)

    return pd.DataFrame(records), frames_rgb


# --- Header & Sidebar ---
st.title("🚗 Gated-Vision-CoPilot: RL Active Perception")
st.caption("Budgeted Active Perception for Autonomous Driving — PPO vs. Tabular Q-Learning & Baselines")

with st.sidebar:
    st.header("Simulation Controls")
    selected_mode = st.selectbox(
        "Active Policy Mode",
        ["ppo", "q_learning", "always_vision", "always_interpolate", "random"],
        index=0,
        format_func=lambda x: {
            "ppo": "Deep RL (PPO - Ours)",
            "q_learning": "Tabular Q-Learning",
            "always_vision": "Always Vision (100%)",
            "always_interpolate": "Always Interpolate (0%)",
            "random": "Random Gate (50/50)",
        }[x],
    )
    playback_fps = st.slider("Playback Speed (FPS)", 5, 30, 15)
    st.divider()
    st.markdown("**Latency Model**\n- Vision Engine: `18.5 ms`\n- Frame Interpolator: `1.5 ms`")

tab1, tab2, tab3, tab4 = st.tabs([
    "🎥 Live CoPilot HUD",
    "📊 Multi-Policy Benchmark",
    "🧠 7D MDP What-If Sandbox",
    "📤 Upload Custom Video",
])

# ==================== TAB 1: LIVE HUD ====================
with tab1:
    df, frames = run_episode_rollout(selected_mode)
    col_ctrl1, col_ctrl2 = st.columns([1, 4])
    with col_ctrl1:
        play_btn = st.button("▶ Play Live Simulation", use_container_width=True)
    with col_ctrl2:
        frame_idx = st.slider("Frame Scrubber (Hazard Zone: 120–160)", 0, len(df) - 1, 135)

    hud_col, metrics_col = st.columns([1.4, 1])
    img_placeholder = hud_col.empty()
    metrics_placeholder = metrics_col.empty()
    chart_placeholder = st.empty()

    def render_frame(idx: int):
        row = df.iloc[idx]
        img_placeholder.image(frames[idx], caption=f"Frame {idx} | Mode: {selected_mode.upper()}", use_container_width=True)

        with metrics_placeholder.container():
            m1, m2 = st.columns(2)
            m1.metric("True Distance", f"{row['gt_dist_m']:.1f} m")
            m2.metric("CoPilot Estimate", f"{row['est_dist_m']:.1f} m", delta=f"{row['error_m']:.2f} m err", delta_color="inverse")

            m3, m4 = st.columns(2)
            m3.metric("Vision Gate Usage", f"{row['gate_rate_pct']:.1f}%")
            m4.metric("Compute Saved", f"{row['cum_saved_ms']:.0f} ms")

            m5, m6 = st.columns(2)
            m5.metric("Ego Speed", f"{row['speed_kmh']:.1f} km/h")
            m6.metric("Step Reward", f"{row['reward']:+.2f}")

            st.write("**Epistemic Uncertainty**")
            st.progress(float(min(1.0, row["uncertainty"])))

        sub = df.iloc[: idx + 1]
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ax.plot(sub["step"], sub["gt_dist_m"], color="black", lw=2, label="Ground Truth (m)")
        ax.plot(sub["step"], sub["est_dist_m"], color="#2E7D32", ls="--", lw=1.6, label=f"{selected_mode.upper()} Estimate")
        opens = sub[sub["action"] == 1]
        ax.scatter(opens["step"], opens["est_dist_m"], color="limegreen", s=16, zorder=5, label="Vision Gate Open (a=1)")
        ax.axvspan(120, 160, color="red", alpha=0.12, label="Braking Hazard Zone")
        ax.set_xlim(0, len(df))
        ax.set_ylim(0, 70)
        ax.set_xlabel("Frame Timestep")
        ax.set_ylabel("Distance (m)")
        ax.legend(loc="upper right", fontsize=8)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        chart_placeholder.pyplot(fig)
        plt.close(fig)

    if play_btn:
        for i in range(0, len(df), 2):
            render_frame(i)
            time.sleep(1.0 / playback_fps)
    else:
        render_frame(frame_idx)

# ==================== TAB 2: BENCHMARK ====================
with tab2:
    results = run_all_benchmarks()
    modes = ["always_vision", "always_interpolate", "random", "q_learning", "ppo"]

    summary_df = pd.DataFrame([
        {
            "Policy Mode": m,
            "Cumulative Reward": results[m]["total_reward"],
            "MAE (m)": results[m]["mae_m"],
            "Avg Latency (ms)": results[m]["avg_latency_ms"],
            "Vision Gate (%)": results[m]["vision_gate_rate_pct"],
        }
        for m in modes
    ])
    st.subheader("300-Frame Evaluation Benchmark")
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        colors = ["#4C72B0", "#C44E52", "#8172B2", "#CCB974", "#55A868"]
        bars = ax1.bar(summary_df["Policy Mode"], summary_df["Cumulative Reward"], color=colors, edgecolor="black")
        ax1.axhline(0, color="black", lw=0.8)
        ax1.set_title("Cumulative MDP Reward (Higher = Better)")
        ax1.grid(axis="y", alpha=0.3)
        for b in bars:
            y = b.get_height()
            ax1.text(b.get_x() + b.get_width() / 2, y + (10 if y >= 0 else -25), f"{y:.1f}", ha="center", fontweight="bold")
        st.pyplot(fig1)
        plt.close(fig1)

    with c2:
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        for i, m in enumerate(modes):
            ax2.scatter(results[m]["avg_latency_ms"], results[m]["mae_m"], s=160, color=colors[i], edgecolors="black", label=m)
        ax2.axhspan(0, 2.0, color="limegreen", alpha=0.12, label="Safe Zone (<2m MAE)")
        ax2.set_title("Accuracy vs. Latency Pareto Frontier (Lower-Left = Ideal)")
        ax2.set_xlabel("Avg Latency (ms)")
        ax2.set_ylabel("MAE (m)")
        ax2.legend(fontsize=8)
        ax2.grid(True, alpha=0.3)
        st.pyplot(fig2)
        plt.close(fig2)

# ==================== TAB 3: WHAT-IF SANDBOX ====================
with tab3:
    st.subheader("Interactive 7D MDP State Inspector")
    st.write("Adjust vehicle kinematics and perception staleness to see how **PPO** and **Q-Learning** react in real time.")

    env, agent = load_env_and_agent()
    s_col1, s_col2 = st.columns(2)
    with s_col1:
        speed = st.slider("Ego Speed (km/h)", 10.0, 120.0, 65.0)
        steering = st.slider("Steering Angle (deg)", -45.0, 45.0, 2.0)
        accel = st.slider("Longitudinal Acceleration (m/s²)", -5.0, 5.0, 0.0)
    with s_col2:
        dist = st.slider("Estimated Obstacle Distance (m)", 5.0, 70.0, 45.0)
        skips = st.slider("Consecutive Skipped Frames", 0, 15, 2)
        uncert = st.slider("Epistemic Uncertainty", 0.0, 1.0, 0.20)

    risk = CarSystems.compute_risk_score(speed, steering, dist)
    obs = np.array([
        np.clip(speed / 120.0, 0.0, 1.0),
        np.clip(abs(steering) / 45.0, 0.0, 1.0),
        np.clip(accel / 5.0, -1.0, 1.0),
        np.clip(dist / 70.0, 0.0, 1.0),
        np.clip(skips / 15.0, 0.0, 1.0),
        np.clip(uncert, 0.0, 1.0),
        risk,
    ], dtype=np.float32)

    ppo_action = agent.predict(obs, mode="ppo")
    q_action = agent.predict(obs, mode="q_learning")

    obs_tensor = torch.as_tensor(obs).unsqueeze(0).to(agent.ppo_model.device)
    with torch.no_grad():
        probs = agent.ppo_model.policy.get_distribution(obs_tensor).distribution.probs.cpu().numpy()[0]

    r1, r2, r3 = st.columns(3)
    r1.metric("Computed TTC Risk Score", f"{risk:.3f}")
    r2.metric(
        "PPO Decision",
        "OPEN VISION (18.5 ms)" if ppo_action == 1 else "INTERPOLATE (1.5 ms)",
        delta=f"P(Open)={probs[1]*100:.1f}%",
    )
    r3.metric(
        "Q-Learning Decision",
        "OPEN VISION (18.5 ms)" if q_action == 1 else "INTERPOLATE (1.5 ms)",
    )

# ==================== TAB 4: CUSTOM VIDEO UPLOAD ====================
with tab4:
    st.subheader("Test Trained RL Gating Agent on Any Dashcam Video")
    uploaded_file = st.file_uploader("Upload a driving clip (.mp4, .avi, .mov)", type=["mp4", "avi", "mov"])

    u_col1, u_col2, u_col3 = st.columns(3)
    with u_col1:
        custom_speed = st.slider("Assumed Ego Speed (km/h)", 20.0, 110.0, 65.0)
    with u_col2:
        max_frames = st.slider("Max Frames to Process", 50, 400, 180, step=10)
    with u_col3:
        frame_stride = st.slider("Frame Stride (1 = every frame)", 1, 5, 2)

    if uploaded_file is not None:
        with st.spinner(f"Running {selected_mode.upper()} active perception on '{uploaded_file.name}'..."):
            c_df, c_frames = process_custom_video(
                uploaded_file.getvalue(),
                mode=selected_mode,
                cruise_speed=custom_speed,
                max_frames=max_frames,
                frame_stride=frame_stride,
            )

        if len(c_df) == 0:
            st.error("Could not decode frames from this video. Try a standard H.264 `.mp4` clip.")
        else:
            avg_lat = c_df["compute_ms"].mean()
            speedup_pct = (1.0 - avg_lat / 18.5) * 100.0
            gate_pct = c_df["action"].mean() * 100.0
            total_saved = c_df["cum_saved_ms"].iloc[-1]

            k1, k2, k3, k4 = st.columns(4)
            k1.metric("Frames Processed", f"{len(c_df)}")
            k2.metric("Vision Gate Usage", f"{gate_pct:.1f}%")
            k3.metric("Avg Latency", f"{avg_lat:.2f} ms", delta=f"-{speedup_pct:.1f}% vs 18.5 ms", delta_color="inverse")
            k4.metric("Total Compute Saved", f"{total_saved:.0f} ms")

            c_ctrl1, c_ctrl2 = st.columns([1, 4])
            with c_ctrl1:
                play_custom = st.button("▶ Play Uploaded Clip", use_container_width=True)
            with c_ctrl2:
                c_idx = st.slider("Scrub Uploaded Video", 0, len(c_df) - 1, 0)

            c_img_col, c_stat_col = st.columns([1.4, 1])
            c_img_box = c_img_col.empty()
            c_stat_box = c_stat_col.empty()

            def render_custom_frame(idx: int):
                row = c_df.iloc[idx]
                c_img_box.image(c_frames[idx], caption=f"{uploaded_file.name} — Step {idx}", use_container_width=True)
                with c_stat_box.container():
                    st.metric("Gate Decision", "OPEN (18.5 ms)" if row["action"] == 1 else "CLOSED (1.5 ms)")
                    st.metric("Estimated Obstacle Distance", f"{row['est_dist_m']:.1f} m")
                    st.metric("TTC Risk Score", f"{row['risk']:.3f}")
                    st.write("**Epistemic Uncertainty**")
                    st.progress(float(min(1.0, row["uncertainty"])))

            if play_custom:
                for i in range(len(c_df)):
                    render_custom_frame(i)
                    time.sleep(1.0 / playback_fps)
            else:
                render_custom_frame(c_idx)

            # Summary chart of Vision Gating across uploaded video
            fig_c, ax_c = plt.subplots(figsize=(10, 3.0))
            ax_c.plot(c_df["step"], c_df["est_dist_m"], color="#2E7D32", lw=1.8, label="Estimated Distance (m)")
            opens = c_df[c_df["action"] == 1]
            ax_c.scatter(opens["step"], opens["est_dist_m"], color="limegreen", s=20, zorder=5, label="Vision Gate Open (a=1)")
            ax_c.set_title(f"Active Perception Gating Timeline — {uploaded_file.name}")
            ax_c.set_xlabel("Processed Frame Step")
            ax_c.set_ylabel("Estimated Distance (m)")
            ax_c.legend(loc="upper right", fontsize=8)
            ax_c.grid(True, alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig_c)
            plt.close(fig_c)
    else:
        st.info("Upload a dashcam `.mp4` (such as Udacity's `project_video.mp4` or `test_video.mp4`) to run live PPO gating.")