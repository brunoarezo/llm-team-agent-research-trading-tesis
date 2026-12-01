import numpy as np
import pandas as pd

PARAM_SPACE = {
    "vol_lookback": (20, 80, "int"),
    "z_drop": (1.0, 3.5, "float"),
    "vol_mult": (1.1, 2.5, "float"),
    "ma_slow": (30, 150, "int"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, vol_lookback, z_drop, vol_mult, ma_slow, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    k = 3  # ventana fija corta para la caída acumulada (parte de la definición del estrés, no un parámetro libre)

    log_close = np.log(close)
    ret_k = log_close - log_close.shift(k)

    sigma = ret_k.rolling(vol_lookback, min_periods=vol_lookback).std()
    z_score = ret_k / sigma.replace(0.0, np.nan)

    vol_median = volume.rolling(vol_lookback, min_periods=vol_lookback).median()
    vol_ratio = volume / vol_median.replace(0.0, np.nan)

    stress = (z_score < -z_drop) & (vol_ratio > vol_mult)

    # Barra de agotamiento: la SIGUIENTE tras el estrés, usando solo datos ya cerrados
    stress_prev = stress.shift(1).fillna(False)
    vol_prev = volume.shift(1)
    low_prev = low.shift(1)

    exhaustion_volume = volume < vol_prev
    no_new_low = close >= low_prev

    ma_slow_series = close.rolling(ma_slow, min_periods=ma_slow).mean()
    regime_ok = close > ma_slow_series

    exhaustion = stress_prev & exhaustion_volume & no_new_low & regime_ok

    atr_n = 14  # ventana fija estándar de ATR, no forma parte de los grados de libertad de la estrategia
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    stress_mid = (high.shift(1) + low.shift(1)) / 2.0
    stress_low = low.shift(1)

    out = pd.DataFrame(index=df.index)
    out["ret_k"] = ret_k
    out["sigma"] = sigma
    out["z_score"] = z_score
    out["vol_ratio"] = vol_ratio
    out["stress"] = stress.astype(float)
    out["exhaustion"] = exhaustion.astype(float)
    out["ma_slow"] = ma_slow_series
    out["regime_ok"] = regime_ok.astype(float)
    out["atr"] = atr
    out["stress_mid"] = stress_mid
    out["stress_low"] = stress_low

    return out


def generate_signals(df, vol_lookback, z_drop, vol_mult, ma_slow, hold_max):
    close = df["close"]
    ind = indicators(df, vol_lookback, z_drop, vol_mult, ma_slow, hold_max)

    entries = ind["exhaustion"].fillna(0).astype(bool)

    stop_atr = 1.0  # margen fijo de stop en múltiplos de ATR bajo el mínimo de la barra de estrés
    atr_n = 14

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    mid_vals = ind["stress_mid"].to_numpy()
    low_vals = ind["stress_low"].to_numpy()
    atr_vals = ind["atr"].to_numpy()

    for i in entry_idx:
        target_mid = mid_vals[i]
        ref_low = low_vals[i]
        ref_atr = atr_vals[i]

        if np.isnan(target_mid) or np.isnan(ref_low) or np.isnan(ref_atr):
            stop_level = -np.inf
        else:
            stop_level = ref_low - stop_atr * ref_atr

        exit_j = None
        j_end = min(i + hold_max, n - 1)
        for j in range(i + 1, j_end + 1):
            c = close_vals[j]
            if np.isnan(c):
                continue
            if not np.isnan(target_mid) and c >= target_mid:
                exit_j = j
                break
            if c <= stop_level:
                exit_j = j
                break
        if exit_j is None:
            exit_j = j_end

        exits.iloc[exit_j] = True

    return entries, exits