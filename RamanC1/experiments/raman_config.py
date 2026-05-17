DATA_PATH = "data/RamanC_scarf_binary_ready.csv"

TARGET_COL = "target_compensation_needed"
RUN_COL = "Run"
SHOT_ORDER_COL = "shot_index"

STAT_FEATURES = [
    "omega_x_mean",
    "omega_x_std",
    "omega_x_min",
    "omega_x_max",
    "omega_x_range",
    "omega_abs_mrad_s",
    "omega_x_rms_mrad_s",
    "domega_x_between_shots_mrad_s",
    "acc_y_mean",
    "acc_y_std",
    "acc_y_min",
    "acc_y_max",
    "acc_z_mean",
    "acc_z_std",
    "acc_z_min",
    "acc_z_max",
    "theta_yz_deg",
    "theta_yz_abs_deg",
    "acc_yz_norm_m_s2",
    "vibration_rms_m_s2",
    "rt_phase_rad",
    "phase_rad",
    "ratio",
    "kU",
]

PHYSICS_FEATURES = [
    "rho_omega",
    "rho_vib",
    "rho_theta",
    "delta_g",
    "rho_delta_omega",
    "pg_risk_score",
]

ALL_FEATURES = STAT_FEATURES + PHYSICS_FEATURES

OMEGA_THR = 85.0
THETA_MAX_DEG = 30.0
GRAVITY = 9.806
EPS = 1e-8

RANDOM_STATE = 42
TEST_SIZE = 0.2

# --- Time-series windowing ---
# Each training sample is a sliding window of WINDOW_SIZE consecutive shots
# from a single Run, advancing by STRIDE shots between windows. The label
# of a window is the target_compensation_needed value of the LAST shot
# in the window.
WINDOW_SIZE = 32
STRIDE = 1
