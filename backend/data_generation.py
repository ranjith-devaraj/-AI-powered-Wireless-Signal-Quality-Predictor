"""
data_generation.py
------------------
Generates a wireless channel dataset for training the signal quality predictor.

In a full GPU-accelerated 6G workflow, NVIDIA Sionna (`sionna.channel.tr38901`)
simulates 3GPP TR 38.901 Urban Micro (UMi) / Urban Macro (UMa) link-level
channels, OFDM resource grids, and LDPC/QAM bit-error-rate or SNR metrics.

This script:
1. Attempts to import NVIDIA Sionna if installed (optional).
2. Provides a clean, physics-grounded synthetic channel generator based on
   log-distance path loss, frequency-dependent attenuation (sub-6 GHz vs mmWave),
   interference degradation, and log-normal shadow fading.
3. Saves the resulting dataset to `wireless_channel_data.csv`.
"""

from pathlib import Path
import numpy as np
import pandas as pd

# Optional Sionna import: if Sionna + TensorFlow are installed, you can wire
# the full 3GPP TR 38.901 channel simulation inside `simulate_with_sionna()`.
try:
    import sionna  # noqa: F401
    SIONNA_AVAILABLE = True
except ImportError:
    SIONNA_AVAILABLE = False

OUTPUT_CSV = Path(__file__).parent / "wireless_channel_data.csv"


def simulate_with_sionna(
    distances: np.ndarray,
    interference_levels: np.ndarray,
    frequency_bands: np.ndarray,
) -> np.ndarray | None:
    """
    Placeholder for full NVIDIA Sionna link-level channel simulation.

    Where real Sionna calls plug in:
    --------------------------------
    1. Define carrier frequency:
       - sub-6GHz -> 3.5e9 Hz
       - mmWave   -> 28.0e9 Hz
    2. Configure antenna arrays using `sionna.channel.tr38901.PanelArray`:
       `bs_array = PanelArray(num_rows_per_panel=4, num_cols_per_panel=4, ...)`
       `ut_array = PanelArray(num_rows_per_panel=1, num_cols_per_panel=2, ...)`
    3. Instantiate a 3GPP channel model (`UMi` or `UMa`):
       `channel_model = UMi(carrier_frequency=fc, o2i_model="low", ...)`
       `channel_model.set_topology(ut_loc, bs_loc, ut_orientations, ...)`
    4. Generate channel impulse responses (`cir = channel_model(batch_size, num_time_steps)`)
       and pass an OFDM signal (`sionna.ofdm.OFDMModulator`) through `sionna.channel.OFDMChannel`
       with AWGN + interference noise variance `no`.
    5. Compute post-equalization SNR (dB) and map SNR to a 0-100 signal quality score.

    Returns None when Sionna is not configured so the physics-based generator runs.
    """
    if not SIONNA_AVAILABLE:
        return None

    # Return None by default so this script runs fast without requiring a GPU
    # or TensorFlow runtime; replace with the Sionna pipeline above when ready.
    return None


def compute_physics_signal_quality(
    distance_m: float,
    interference: float,
    frequency_band: str,
    rng: np.random.Generator,
) -> float:
    """
    Computes a realistic 0-100 signal quality score using wireless propagation
    physics (log-distance path loss + interference + shadow fading).

    - sub-6GHz (~3.5 GHz): better wall/obstacle penetration and longer range.
    - mmWave (~28 GHz): higher free-space path loss and steeper distance decay.
    """
    # Band-specific propagation parameters
    if frequency_band == "sub-6GHz":
        base_snr_db = 36.0        # Reference SNR at 10m
        path_loss_exp = 2.6       # Urban macro/micro path-loss exponent
        interference_penalty = 22.0
        shadow_std_db = 2.2
    elif frequency_band == "mmWave":
        base_snr_db = 32.0        # Higher atmospheric/penetration loss
        path_loss_exp = 3.4       # Steeper distance attenuation at 28 GHz
        interference_penalty = 26.0
        shadow_std_db = 3.0
    else:
        raise ValueError(f"Unsupported frequency_band: {frequency_band}")

    # Log-distance path loss relative to 10m reference distance
    safe_distance = max(distance_m, 10.0)
    path_loss_db = 10.0 * path_loss_exp * np.log10(safe_distance / 10.0) / 3.0

    # Shadow fading (Gaussian in dB)
    shadowing_db = rng.normal(0.0, shadow_std_db)

    # Effective SNR in dB
    snr_db = base_snr_db - path_loss_db - (interference * interference_penalty) + shadowing_db

    # Map SNR (roughly -10 dB to +35 dB) onto a 0-100 signal quality score
    quality_score = ((snr_db + 10.0) / 45.0) * 100.0
    return float(np.clip(np.round(quality_score, 2), 0.0, 100.0))


def generate_dataset(num_samples: int = 3000, seed: int = 42) -> pd.DataFrame:
    """Generate a balanced synthetic wireless channel dataset."""
    rng = np.random.default_rng(seed)

    distances = rng.uniform(10.0, 5000.0, size=num_samples)
    interference_levels = rng.uniform(0.0, 1.0, size=num_samples)
    frequency_bands = rng.choice(["sub-6GHz", "mmWave"], size=num_samples)

    # Check if full Sionna simulation is wired up
    sionna_scores = simulate_with_sionna(distances, interference_levels, frequency_bands)

    if sionna_scores is not None:
        signal_qualities = sionna_scores
    else:
        signal_qualities = np.array([
            compute_physics_signal_quality(d, i, b, rng)
            for d, i, b in zip(distances, interference_levels, frequency_bands)
        ])

    df = pd.DataFrame({
        "distance_from_tower": np.round(distances, 2),
        "interference_level": np.round(interference_levels, 4),
        "frequency_band": frequency_bands,
        "signal_quality": signal_qualities,
    })
    return df


if __name__ == "__main__":
    print("Generating wireless channel dataset...")
    dataset = generate_dataset(num_samples=3000, seed=42)
    dataset.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(dataset)} rows to {OUTPUT_CSV}")
    print(dataset.head())
