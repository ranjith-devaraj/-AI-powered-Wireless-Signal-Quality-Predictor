"""
sionna_data_generation.py
-------------------------
Generates wireless channel training data using REAL NVIDIA Sionna
(PyTorch-based `sionna.phy.channel.tr38901`) 3GPP TR 38.901 Urban Microcell
(UMi) channel simulation.

Designed to run on consumer GPUs (e.g., NVIDIA RTX 3050 6GB VRAM) by
processing samples in small batches and gracefully handling CUDA OOM errors,
with automatic fallback to CPU if CUDA is unavailable.

Link-Budget & Physical-Layer Assumptions (for reference / interviews):
----------------------------------------------------------------------
- Channel Model      : 3GPP TR 38.901 UMi (Urban Microcell), Downlink
- Carrier Frequencies: 3.5 GHz ("sub-6GHz") and 28.0 GHz ("mmWave")
- Antenna Config     : Single-polarization ("V") omni-directional PanelArray
                       (1x1 baseline at both BS and UT)
- BS Height          : 10.0 m (fixed at origin [0, 0, 10])
- UT Height          : 1.5 m (randomly placed at 10 m - 5000 m, random angle)
- Tx Power (P_tx)    : 30.0 dBm (1 W microcell BS reference transmit power)
- Bandwidth (B)      : 20 MHz (20e6 Hz)
- Noise Figure (NF)  : 7.0 dB (typical UE receiver noise figure)
- Thermal Noise (N)  : -174 dBm/Hz + 10*log10(B) + NF ≈ -93.99 dBm
- Interference Model : Normalized interference_level (0.0 - 1.0) subtracts up
                       to 25.0 dB from SNR to yield effective SINR (dB).
- Quality Mapping    : Smooth logistic sigmoid maps SINR (dB) -> [0, 100] score.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch

from sionna.phy.channel.tr38901 import PanelArray, UMi

OUTPUT_CSV = Path(__file__).parent / "wireless_channel_data.csv"

# ---------------------------------------------------------------------------
# Link-budget constants
# ---------------------------------------------------------------------------
TX_POWER_DBM = 30.0                # 1 W base station transmit power
BANDWIDTH_HZ = 20e6                # 20 MHz channel bandwidth
THERMAL_NOISE_DBM_HZ = -174.0      # kTB thermal noise density at 290 K
NOISE_FIGURE_DB = 7.0              # Receiver noise figure
NOISE_FLOOR_DBM = (
    THERMAL_NOISE_DBM_HZ + 10.0 * np.log10(BANDWIDTH_HZ) + NOISE_FIGURE_DB
)
INTERFERENCE_PENALTY_MAX_DB = 25.0

# Sigmoid mapping parameters: SINR (dB) -> 0-100 signal_quality
SIGMOID_MIDPOINT_DB = -10.0         # SINR = 10 dB maps to score = 50
SIGMOID_SLOPE = 0.14               # Controls steepness of quality transition

CARRIER_FREQUENCIES = {
    "sub-6GHz": 3.5e9,             # 3.5 GHz mid-band 5G
    "mmWave": 28.0e9,              # 28 GHz FR2 mmWave
}


def get_compute_device() -> str:
    """Auto-detect CUDA GPU; fall back to CPU with a warning if unavailable."""
    if torch.cuda.is_available():
        device = "cuda:0"          # plain string, not torch.device(...)
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[Device] Using CUDA GPU: {gpu_name}")
    else:
        device = "cpu"             # plain string
        print(
            "[WARNING] CUDA GPU not detected. Falling back to CPU — "
            "simulation will run slower."
        )
    return device


def sinr_to_quality_score(sinr_db: np.ndarray) -> np.ndarray:
    """Map SINR (dB) smoothly onto a [0, 100] signal quality score via sigmoid."""
    scores = 100.0 / (1.0 + np.exp(-SIGMOID_SLOPE * (sinr_db - SIGMOID_MIDPOINT_DB)))
    return np.clip(np.round(scores, 2), 0.0, 100.0)


def build_umi_channel(carrier_frequency: float, device: torch.device) -> UMi:
    """Create a 3GPP TR 38.901 UMi channel model with omni single-pol arrays."""
    bs_array = PanelArray(
        num_rows_per_panel=1,
        num_cols_per_panel=1,
        polarization="single",
        polarization_type="V",
        antenna_pattern="omni",
        carrier_frequency=carrier_frequency,
        device=device,
    )
    ut_array = PanelArray(
        num_rows_per_panel=1,
        num_cols_per_panel=1,
        polarization="single",
        polarization_type="V",
        antenna_pattern="omni",
        carrier_frequency=carrier_frequency,
        device=device,
    )
    return UMi(
        carrier_frequency=carrier_frequency,
        o2i_model="low",
        ut_array=ut_array,
        bs_array=bs_array,
        direction="downlink",
        enable_pathloss=True,
        enable_shadow_fading=True,
        device=device,
    )


def simulate_band_batch(
    channel_model: UMi,
    distances_m: np.ndarray,
    interference_levels: np.ndarray,
    device: torch.device,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run Sionna UMi channel simulation for one mini-batch of UT positions.

    Returns:
        (signal_qualities, estimated_snrs_db) as 1D NumPy arrays.
    """
    batch_size = len(distances_m)
    angles = rng.uniform(0.0, 2.0 * np.pi, size=batch_size)

    # UT coordinates: [batch_size, num_ut=1, 3] at 1.5 m height
    ut_x = distances_m * np.cos(angles)
    ut_y = distances_m * np.sin(angles)
    ut_z = np.full(batch_size, 1.5)
    ut_coords = np.stack([ut_x, ut_y, ut_z], axis=-1)[:, np.newaxis, :]
    ut_loc = torch.tensor(ut_coords, dtype=torch.float32, device=device)

    # BS coordinates: [batch_size, num_bs=1, 3] fixed at origin, 10 m height
    bs_loc = torch.tensor(
        [0.0, 0.0, 10.0], dtype=torch.float32, device=device
    ).view(1, 1, 3).expand(batch_size, 1, 3).clone()

    # Static orientations, velocities, and outdoor state (in_state = False)
    ut_orientations = torch.zeros((batch_size, 1, 3), dtype=torch.float32, device=device)
    bs_orientations = torch.zeros((batch_size, 1, 3), dtype=torch.float32, device=device)
    ut_velocities = torch.zeros((batch_size, 1, 3), dtype=torch.float32, device=device)
    in_state = torch.zeros((batch_size, 1), dtype=torch.bool, device=device)

    channel_model.reset_topology()
    channel_model.set_topology(
        ut_loc,
        bs_loc,
        ut_orientations,
        bs_orientations,
        ut_velocities,
        in_state,
    )

    with torch.no_grad():
        # Sample 1 time step of the Channel Impulse Response (CIR)
        # `a` shape: [batch_size, num_rx, num_rx_ant, num_tx, num_tx_ant, num_paths, num_time_steps]
        a, _tau = channel_model(num_time_samples=1, sampling_frequency=1.0)

        # Total linear channel power gain |h|^2 summed across multipath components
        path_gain_linear = (
            torch.abs(a)
            .pow(2)
            .reshape(batch_size, -1)
            .sum(dim=1)
            .cpu()
            .numpy()
        )

    # Convert linear path gain -> dB -> Rx power -> SNR -> SINR
    path_gain_db = 10.0 * np.log10(np.maximum(path_gain_linear, 1e-15))
    rx_power_dbm = TX_POWER_DBM + path_gain_db
    snr_db = rx_power_dbm - NOISE_FLOOR_DBM
    sinr_db = snr_db - (interference_levels * INTERFERENCE_PENALTY_MAX_DB)

    quality_scores = sinr_to_quality_score(sinr_db)
    return quality_scores, np.round(sinr_db, 2)


def generate_sionna_dataset(
    num_samples: int = 400,
    batch_size: int = 50,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a balanced sub-6GHz / mmWave dataset using NVIDIA Sionna."""
    device = get_compute_device()
    rng = np.random.default_rng(seed)

    distances = rng.uniform(10.0, 800.0, size=num_samples)
    interference_levels = rng.uniform(0.0, 1.0, size=num_samples)
    frequency_bands = rng.choice(["sub-6GHz", "mmWave"], size=num_samples)

    signal_qualities = np.zeros(num_samples, dtype=np.float64)
    estimated_snrs_db = np.zeros(num_samples, dtype=np.float64)

    for band_name, carrier_freq in CARRIER_FREQUENCIES.items():
        band_indices = np.where(frequency_bands == band_name)[0]
        if len(band_indices) == 0:
            continue

        print(f"Simulating {len(band_indices)} '{band_name}' samples ({carrier_freq / 1e9:.1f} GHz)...")
        channel_model = build_umi_channel(carrier_freq, device)

        for start in range(0, len(band_indices), batch_size):
            batch_idx = band_indices[start : start + batch_size]
            try:
                scores, snrs = simulate_band_batch(
                    channel_model=channel_model,
                    distances_m=distances[batch_idx],
                    interference_levels=interference_levels[batch_idx],
                    device=device,
                    rng=rng,
                )
                signal_qualities[batch_idx] = scores
                estimated_snrs_db[batch_idx] = snrs
            except torch.cuda.OutOfMemoryError as exc:
                torch.cuda.empty_cache()
                raise RuntimeError(
                    f"CUDA out of memory while simulating batch_size={len(batch_idx)}. "
                    f"Try reducing --batch-size (e.g., --batch-size 25 or --batch-size 10)."
                ) from exc

    return pd.DataFrame(
        {
            "distance_from_tower": np.round(distances, 2),
            "interference_level": np.round(interference_levels, 4),
            "frequency_band": frequency_bands,
            "signal_quality": signal_qualities,
            "estimated_snr_db": estimated_snrs_db,
        }
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate 3GPP TR 38.901 UMi wireless dataset using NVIDIA Sionna."
    )
    parser.add_argument(
        "--num-samples",
        type=int,
        default=400,
        help="Total number of channel samples to simulate (default: 400).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=50,
        help="Mini-batch size for GPU memory control (default: 50).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42).",
    )
    args = parser.parse_args()

    df = generate_sionna_dataset(
        num_samples=args.num_samples,
        batch_size=args.batch_size,
        seed=args.seed,
    )
    df.to_csv(OUTPUT_CSV, index=False)
    print(f"Saved {len(df)} Sionna-simulated rows to {OUTPUT_CSV}")
    print(df.head())
