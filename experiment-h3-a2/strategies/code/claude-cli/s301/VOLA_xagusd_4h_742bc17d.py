import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (20, 80, "int"),
    "pico_k": (1.5, 4.0, "float"),
    "pico_n": (2, 10, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, vol_n, pico_k, pico_n, hold_max):
    rng = df["high"] - df["low"]
    med_rng = rng.rolling(vol_n, min_periods=vol_n).median()
    med_vol = df["volume"].rolling(vol_n, min_periods=vol_n).median()

    spike = (rng > pico_k * med_rng) & (df["volume"] > pico_k * med_vol)
    bearish_spike = spike & (df["close"] < df["open"])

    normalized = (df["volume"] < med_vol) & True  # placeholder, se completa abajo

    out = pd.DataFrame(index=df.index)
    out["range"] = rng
    out["med_range"] = med_rng
    out["med_volume"] = med_vol
    out["spike"] = spike.astype(float)
    out["bearish_spike"] = bearish_spike.astype(float)
    out["vol_below_median"] = (df["volume"] < med_vol).astype(float)
    return out


def generate_signals(df, vol_n, pico_k, pico_n, hold_max):
    n = len(df)
    rng = df["high"] - df["low"]
    med_rng = rng.rolling(vol_n, min_periods=vol_n).median()
    med_vol = df["volume"].rolling(vol_n, min_periods=vol_n).median()

    spike = (rng > pico_k * med_rng) & (df["volume"] > pico_k * med_vol)
    bearish_spike = spike & (df["close"] < df["open"])

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    open_arr = df["open"].to_numpy()
    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    low_arr = df["low"].to_numpy()
    rng_arr = rng.to_numpy()
    vol_arr = df["volume"].to_numpy()
    med_vol_arr = med_vol.to_numpy()
    bearish_spike_arr = bearish_spike.to_numpy()

    in_position = False
    bars_held = 0
    target_price = np.nan
    entry_idx = -1

    for i in range(n):
        if np.isnan(med_vol_arr[i]) or np.isnan(rng_arr[i]):
            continue

        if in_position:
            bars_held += 1
            hit_target = high_arr[i] >= target_price
            timed_out = bars_held >= hold_max
            if hit_target or timed_out:
                exits.iloc[i] = True
                in_position = False
            continue

        # Buscar pico bajista en las ultimas pico_n barras (excluyendo la actual)
        lo = max(0, i - pico_n)
        found_spike_idx = -1
        for j in range(i - 1, lo - 1, -1):
            if j < 0:
                break
            if bearish_spike_arr[j]:
                found_spike_idx = j
                break

        if found_spike_idx == -1:
            continue

        # Confirmar normalizacion en la barra actual
        vol_normalized = vol_arr[i] < med_vol_arr[i]
        range_normalized = rng_arr[i] < rng_arr[found_spike_idx]

        if vol_normalized and range_normalized:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            entry_idx = i
            spike_range = high_arr[found_spike_idx] - low_arr[found_spike_idx]
            target_price = low_arr[found_spike_idx] + 0.5 * spike_range

    return entries, exits