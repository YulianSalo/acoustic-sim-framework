"""
All visualisation: 3D terrain plot, top-down contour, profile time-series, and summary.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm

from acoustic_tracking.environment.terrain import TerrainModel
from .simulation import SimConfig, SimResult
from acoustic_tracking.environment.propagation import FREQ_LOW, FREQ_HIGH
from acoustic_tracking.sound_source.models.piston_fixed_wing import EngineSignature


# ── Plot 1: 3D terrain + UAV trajectories ─────────────────────

def plot_3d(terrain: TerrainModel, res: SimResult, cfg: SimConfig):
    step_plot = max(1, len(terrain.x_m) // 150)
    X, Y = np.meshgrid(terrain.x_m[::step_plot], terrain.y_m[::step_plot])
    Z = terrain.elev[::step_plot, ::step_plot]

    fig = plt.figure(figsize=(16, 12))
    ax = fig.add_subplot(111, projection="3d")
    ax.plot_surface(X, Y, Z, cmap="terrain", alpha=0.5,
                    linewidth=0, antialiased=True, zorder=0)

    ax.plot(*res.src_log.T, "b-", lw=2, label="Source UAV", zorder=5)
    ax.plot(*res.uav_log.T, "r-", lw=2, label="Follower UAV", zorder=5)

    # Ground shadows
    src_gz = np.array([terrain.terrain_z(p[0], p[1]) for p in res.src_log])
    uav_gz = np.array([terrain.terrain_z(p[0], p[1]) for p in res.uav_log])
    ax.plot(res.src_log[:, 0], res.src_log[:, 1], src_gz,
            "b:", lw=0.8, alpha=0.4, label="Source ground track")
    ax.plot(res.uav_log[:, 0], res.uav_log[:, 1], uav_gz,
            "r:", lw=0.8, alpha=0.4, label="Follower ground track")

    # AGL lines
    every = max(1, len(res.uav_log) // 20)
    for i in range(0, len(res.uav_log), every):
        ax.plot([res.uav_log[i, 0]] * 2, [res.uav_log[i, 1]] * 2,
                [uav_gz[i], res.uav_log[i, 2]], "r-", lw=0.5, alpha=0.3)
        ax.plot([res.src_log[i, 0]] * 2, [res.src_log[i, 1]] * 2,
                [src_gz[i], res.src_log[i, 2]], "b-", lw=0.5, alpha=0.3)

    ax.scatter(*res.src_log[0], color="blue", s=100, marker="^", zorder=10, label="Source start")
    ax.scatter(*res.uav_log[0], color="red", s=100, marker="^", zorder=10, label="Follower start")
    ax.scatter(*res.src_log[-1], color="blue", s=150, marker="*", zorder=10)
    ax.scatter(*res.uav_log[-1], color="red", s=150, marker="*", zorder=10)
    ax.scatter(res.waypoints[:, 0], res.waypoints[:, 1], res.waypoints[:, 2],
               color="grey", s=50, alpha=0.7, label="Waypoints")

    for i, gs in enumerate(res.ground_stations):
        ax.scatter(*gs, color="green", s=120, marker="s", zorder=10,
                   label="Ground station" if i == 0 else None)
        ax.text(gs[0], gs[1], gs[2] + 40, f"GS{i}", fontsize=8,
                color="green", fontweight="bold")

    for sec in range(0, int(res.times[-1]) + 1, max(1, int(res.times[-1]) // 8)):
        idx = np.argmin(np.abs(res.times - sec))
        ax.text(res.src_log[idx, 0], res.src_log[idx, 1],
                res.src_log[idx, 2] + 30, f"{sec}s", fontsize=7, color="blue")
        ax.text(res.uav_log[idx, 0], res.uav_log[idx, 1],
                res.uav_log[idx, 2] + 30, f"{sec}s", fontsize=7, color="red")

    tag = "✓ RENDEZVOUS" if res.reached else "✗ NOT reached"
    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_zlabel("Elevation (m)")
    ax.set_title(
        f"UAV-vs-UAV Acoustic Follow — North of Kraków\n"
        f"Source: {res.source_speed:.0f} m/s @ {res.source_altitude_agl:.0f}m AGL | "
        f"Follower: {res.uav_speed:.0f} m/s @ {res.uav_altitude_agl:.0f}m AGL | "
        f"{tag} @ {res.times[-1]:.0f}s", fontsize=12,
    )
    ax.legend(fontsize=8, loc="upper left")
    plt.savefig("terrain_uav_poc_3d.png", dpi=300, bbox_inches="tight")
    print("Saved: terrain_uav_poc_3d.png")


# ── Plot 2: Top-down with contours ────────────────────────────

def plot_topdown(terrain: TerrainModel, res: SimResult, cfg: SimConfig):
    step_plot = max(1, len(terrain.x_m) // 150)
    X, Y = np.meshgrid(terrain.x_m[::step_plot], terrain.y_m[::step_plot])
    Z = terrain.elev[::step_plot, ::step_plot]

    fig, ax = plt.subplots(figsize=(12, 10))
    cf = ax.contourf(X, Y, Z, levels=25, cmap="terrain", alpha=0.7)
    plt.colorbar(cf, ax=ax, label="Elevation (m)", shrink=0.8)
    ax.contour(X, Y, Z, levels=15, colors="brown", linewidths=0.3, alpha=0.5)

    ax.plot(res.src_log[:, 0], res.src_log[:, 1], "b-", lw=2, label="Source UAV")
    ax.plot(res.uav_log[:, 0], res.uav_log[:, 1], "r--", lw=2, label="Follower UAV")

    for i in range(len(res.los_log)):
        if not res.los_log[i]:
            ax.plot(res.uav_log[i, 0], res.uav_log[i, 1], "kx", markersize=2, alpha=0.4)

    ax.scatter(*res.src_log[0, :2], color="blue", s=80, marker="^", zorder=5, label="Source start")
    ax.scatter(*res.uav_log[0, :2], color="red", s=80, marker="^", zorder=5, label="Follower start")
    ax.scatter(res.waypoints[:, 0], res.waypoints[:, 1],
               color="grey", s=40, alpha=0.6, label="Waypoints")

    for i, gs in enumerate(res.ground_stations):
        ax.scatter(gs[0], gs[1], color="green", s=120, marker="s", zorder=10,
                   label="Ground station" if i == 0 else None)
        ax.annotate(f"GS{i}", (gs[0], gs[1]), fontsize=8, color="green",
                    fontweight="bold", xytext=(5, 5), textcoords="offset points")

    ax.set_xlabel("East (m)")
    ax.set_ylabel("North (m)")
    ax.set_title("Top-Down: UAV Follow North of Kraków\n(× = rare shadow zones)", fontsize=12)
    ax.legend(fontsize=9)
    ax.set_aspect("equal")
    plt.savefig("terrain_uav_poc_topdown.png", dpi=300, bbox_inches="tight")
    print("Saved: terrain_uav_poc_topdown.png")


# ── Plot 3: Profile time-series ───────────────────────────────

def plot_profiles(terrain: TerrainModel, res: SimResult, cfg: SimConfig):
    fig, axes = plt.subplots(10, 1, figsize=(14, 30), sharex=True)
    t = res.times

    # Distance
    axes[0].plot(t, res.dist_log, "k-", lw=1.5)
    axes[0].axhline(cfg.rendezvous_radius, color="green", ls="--", lw=1,
                     label=f"Rendezvous ({cfg.rendezvous_radius}m)")
    axes[0].set_ylabel("3D Distance (m)")
    axes[0].set_title("UAV-vs-UAV Follow Dynamics over Terrain")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Intensity
    db_int = 10 * np.log10(np.maximum(res.int_log, 1e-30) / 1e-12)
    axes[1].plot(t, db_int, "r-", lw=1.5)
    axes[1].set_ylabel("Intensity (dB)")
    axes[1].grid(True, alpha=0.3)

    # LOS
    axes[2].fill_between(t, 0, res.los_log.astype(float),
                          color="green", alpha=0.4, label="LOS clear")
    axes[2].fill_between(t, 0, (~res.los_log).astype(float),
                          color="red", alpha=0.4, label="Shadow")
    axes[2].set_ylabel("LOS Status")
    axes[2].set_yticks([0, 1])
    axes[2].set_yticklabels(["Blocked", "Clear"])
    axes[2].legend(fontsize=8)

    # AGL
    axes[3].plot(t, res.agl_log, "r-", lw=1.5, label="Follower AGL")
    axes[3].plot(t, res.src_agl_log, "b-", lw=1.5, label="Source AGL")
    axes[3].axhline(res.uav_altitude_agl, color="red", ls=":", lw=1,
                     label=f"Follower target ({res.uav_altitude_agl:.0f}m)")
    axes[3].axhline(res.source_altitude_agl, color="blue", ls=":", lw=1,
                     label=f"Source base ({res.source_altitude_agl:.0f}m ±50%)")
    axes[3].axhline(30, color="grey", ls="--", lw=0.8, label="Safety floor (30m)")
    axes[3].set_ylabel("Altitude AGL (m)")
    axes[3].legend(fontsize=7)
    axes[3].grid(True, alpha=0.3)

    # Elevation (absolute)
    terrain_under_src = res.src_log[:, 2] - res.src_agl_log
    terrain_under_uav = res.uav_log[:, 2] - res.agl_log
    axes[4].plot(t, res.src_log[:, 2], "b-", lw=1.5, label="Source UAV")
    axes[4].plot(t, res.uav_log[:, 2], "r-", lw=1.5, label="Follower UAV")
    axes[4].fill_between(t, terrain_under_src, res.src_log[:, 2],
                          alpha=0.1, color="blue", label="Source AGL gap")
    axes[4].fill_between(t, terrain_under_uav, res.uav_log[:, 2],
                          alpha=0.1, color="red", label="Follower AGL gap")
    axes[4].set_ylabel("Elevation (m)")
    axes[4].legend(fontsize=8)
    axes[4].grid(True, alpha=0.3)

    # GS triangulation error
    axes[5].plot(t, res.gs_triang_error_log, "g-", lw=1.5, label="Triangulation error")
    axes[5].axhline(cfg.rendezvous_radius, color="orange", ls="--", lw=1,
                     label=f"Rendezvous radius ({cfg.rendezvous_radius}m)")
    axes[5].set_ylabel("GS Triang. Error (m)")
    axes[5].set_title("Ground Station Validation")
    axes[5].legend(fontsize=8)
    axes[5].grid(True, alpha=0.3)

    # Per-station intensity
    gs_int_db = 10 * np.log10(np.maximum(res.gs_intensity_log, 1e-30) / 1e-12)
    n_gs = res.ground_stations.shape[0]
    colors = plt.cm.Set2(np.linspace(0, 1, n_gs))
    for i in range(n_gs):
        axes[6].plot(t, gs_int_db[:, i], lw=1.2, color=colors[i], label=f"GS{i}")
    axes[6].plot(t, db_int, "k--", lw=1, alpha=0.6, label="Follower")
    axes[6].set_ylabel("Station Intensity (dB)")
    axes[6].legend(fontsize=7, ncol=min(n_gs + 1, 4))
    axes[6].grid(True, alpha=0.3)

    # Speed (source + follower)
    axes[7].plot(t, res.src_speed_log, "b-", lw=1.5, label="Source speed")
    axes[7].axhline(res.source_speed, color="blue", ls=":", lw=1,
                     label=f"Src base ({res.source_speed:.0f} m/s)")
    axes[7].axhline(res.source_speed * 1.2, color="blue", ls="--", lw=0.8, alpha=0.3)
    axes[7].axhline(res.source_speed * 0.8, color="blue", ls="--", lw=0.8, alpha=0.3)
    axes[7].plot(t, res.uav_speed_log, "r-", lw=1.5, label="Follower speed")
    axes[7].axhline(res.uav_speed, color="red", ls=":", lw=1,
                     label=f"Follower base speed ({res.uav_speed:.0f} m/s)")
    axes[7].axhline(res.uav_speed * 1.2, color="red", ls="--", lw=0.8, alpha=0.3)
    axes[7].axhline(res.uav_speed * 0.8, color="red", ls="--", lw=0.8, alpha=0.3)
    axes[7].set_ylabel("Speed (m/s)")
    axes[7].legend(fontsize=7)
    axes[7].grid(True, alpha=0.3)

    # SNR breakdown at follower
    signal_db = 10 * np.log10(np.maximum(res.int_log, 1e-30) / 1e-12)
    axes[8].plot(t, res.snr_log, "k-", lw=1.5, label="Net SNR")
    axes[8].plot(t, signal_db, "b-", lw=1, alpha=0.6, label="Signal (dB)")
    axes[8].plot(t, res.self_noise_spl_log, "r-", lw=1, alpha=0.6,
                 label="Self-noise SPL")
    axes[8].axhline(0, color="orange", ls="--", lw=1.5,
                     label="Detection threshold (0 dB)")
    axes[8].axhline(10, color="green", ls=":", lw=1,
                     label="Follow phase threshold (10 dB)")
    axes[8].set_ylabel("SNR / Level (dB)")
    axes[8].set_title("Signal-to-Noise Ratio at Follower Mic Array")
    axes[8].legend(fontsize=7, ncol=2)
    axes[8].grid(True, alpha=0.3)

    # Doppler shift
    axes[9].plot(t, res.doppler_log, "m-", lw=1.5, label="Doppler ratio f_obs/f_src")
    axes[9].axhline(1.0, color="grey", ls="--", lw=1, label="No shift")
    # Show what fraction of 150–250 Hz band is covered after Doppler
    f_lo_shifted = FREQ_LOW / np.maximum(res.doppler_log, 0.01)
    f_hi_shifted = FREQ_HIGH / np.maximum(res.doppler_log, 0.01)
    ax9r = axes[9].twinx()
    ax9r.fill_between(t, f_lo_shifted, f_hi_shifted,
                       alpha=0.15, color="purple", label="Emitted band for detection")
    ax9r.axhline(FREQ_LOW, color="blue", ls=":", lw=0.8, alpha=0.5)
    ax9r.axhline(FREQ_HIGH, color="blue", ls=":", lw=0.8, alpha=0.5)
    ax9r.set_ylabel("Source freq (Hz)", fontsize=8)
    axes[9].set_xlabel("Time (s)")
    axes[9].set_ylabel("Doppler Ratio")
    axes[9].set_title("Doppler Shift & Effective Detection Band")
    axes[9].legend(fontsize=7, loc="upper left")
    axes[9].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("terrain_uav_poc_profiles.png", dpi=300, bbox_inches="tight")
    print("Saved: terrain_uav_poc_profiles.png")


# ── Summary ────────────────────────────────────────────────────

def print_summary(res: SimResult, cfg: SimConfig):
    tag = "✓ RENDEZVOUS" if res.reached else "✗ NOT reached"
    los_pct = 100 * res.los_log.sum() / len(res.los_log)
    snr_pos_pct = 100 * np.sum(res.snr_log > 0) / len(res.snr_log)
    print(f"\n{'='*60}")
    print(f"  Source UAV:      {res.source_speed:.1f} m/s ±20% "
          f"({np.min(res.src_speed_log):.0f}–{np.max(res.src_speed_log):.0f}), "
          f"{res.source_altitude_agl:.0f}m AGL ±25% "
          f"({np.min(res.src_agl_log):.0f}–{np.max(res.src_agl_log):.0f}m)")
    print(f"  Follower UAV:      {res.uav_speed:.1f} m/s ±20%+maneuver "
          f"({np.min(res.uav_speed_log):.0f}–{np.max(res.uav_speed_log):.0f}), "
          f"{res.uav_altitude_agl:.0f}m AGL "
          f"(mean: {np.mean(res.agl_log):.0f}m)")
    print(f"  Simulation:      {res.times[-1]:.0f}s ({len(res.times)} steps)")
    print(f"  LOS clear:       {los_pct:.1f}% of time")
    print(f"  SNR at follower:   mean={np.mean(res.snr_log):.1f} dB, "
          f"min={np.min(res.snr_log):.1f} dB, "
          f"max={np.max(res.snr_log):.1f} dB  "
          f"(>0 dB: {snr_pos_pct:.0f}% of time)")
    print(f"  Self-noise SPL:  mean={np.mean(res.self_noise_spl_log):.1f} dB, "
          f"range={np.min(res.self_noise_spl_log):.0f}–"
          f"{np.max(res.self_noise_spl_log):.0f} dB")
    print(f"  Doppler ratio:   {np.min(res.doppler_log):.3f}–"
          f"{np.max(res.doppler_log):.3f} "
          f"(mean={np.mean(res.doppler_log):.3f})")
    print(f"  GS triang err:   mean={np.mean(res.gs_triang_error_log):.0f}m, "
          f"min={np.min(res.gs_triang_error_log):.0f}m, "
          f"max={np.max(res.gs_triang_error_log):.0f}m")
    print(f"  Ground stations: {len(res.ground_stations)}")
    print(f"  Initial dist:    {res.dist_log[0]:.0f} m")
    print(f"  Final dist:      {res.dist_log[-1]:.1f} m")
    print(f"  {tag}")
    print(f"{'='*60}")


def plot_engine_spectrum(cfg: SimConfig):
    """Plot the source engine spectral lines at v_min, mid and v_max (any ``EngineSignature``)."""
    sig: EngineSignature = cfg.engine_signature
    speeds = [sig.v_min, 0.5 * (sig.v_min + sig.v_max), sig.v_max]
    labels = [f"{v:.0f} m/s  (f₀={sig.fundamental(v):.0f} Hz)" for v in speeds]
    colors = ["#2196F3", "#FF9800", "#F44336"]
    f_top = 1.1 * max(f for v in speeds for f, _ in sig.spectral_lines(v))

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Source UAV engine spectral signature ({type(sig).__name__})",
                 fontsize=12, fontweight="bold")

    # ── Left panel: stem plot (discrete spectral lines) ──────────
    ax = axes[0]
    for speed, label, color in zip(speeds, labels, colors):
        lines = sig.spectral_lines(speed)
        markerline, stemlines, _ = ax.stem([f for f, _ in lines], [w for _, w in lines],
                                           linefmt=color, markerfmt="o", basefmt="k-", label=label)
        markerline.set_color(color)
        markerline.set_markersize(5)
        plt.setp(stemlines, linewidth=1.2)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Intensity weight (sum 1)")
    ax.set_title("Discrete spectral lines")
    ax.legend(fontsize=8)
    ax.set_xlim(0, f_top)
    ax.grid(True, alpha=0.3)

    # ── Right panel: lines in dB re the strongest ─────────────────
    ax2 = axes[1]
    f_dense = np.linspace(0, f_top, 2000)
    for speed, label, color in zip(speeds, labels, colors):
        envelope = np.zeros_like(f_dense)
        for fc, wc in sig.spectral_lines(speed):
            envelope += wc * np.exp(-0.5 * ((f_dense - fc) / 4.0) ** 2)   # display smoothing only
        envelope_db = 10 * np.log10(np.maximum(envelope, 1e-12))
        ax2.plot(f_dense, envelope_db - envelope_db.max(), color=color, lw=1.5, label=label)
    ax2.set_xlabel("Frequency (Hz)")
    ax2.set_ylabel("Level (dB re strongest line)")
    ax2.set_title("Lines (Gaussian-smoothed, σ = 4 Hz)")
    ax2.set_ylim(-30, 2)
    ax2.set_xlim(0, f_top)
    ax2.legend(fontsize=8)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("terrain_uav_poc_engine_spectrum.png", dpi=300, bbox_inches="tight")
    print("Saved: terrain_uav_poc_engine_spectrum.png")


def generate_all_plots(terrain: TerrainModel, res: SimResult, cfg: SimConfig):
    """Convenience: generate all plots and print summary."""
    plot_3d(terrain, res, cfg)
    plot_topdown(terrain, res, cfg)
    plot_profiles(terrain, res, cfg)
    plot_engine_spectrum(cfg)
    print_summary(res, cfg)
