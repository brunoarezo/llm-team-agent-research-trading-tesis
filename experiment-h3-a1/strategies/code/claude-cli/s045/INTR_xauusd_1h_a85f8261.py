import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_hist": (20, 120, "int"),
    "k_ext": (1.5, 4.0, "float"),
    "vol_max": (1.2, 3.0, "float"),
    "hold_bars": (4, 12, "int"),
    "k_stop": (1.0, 3.0, "float"),
}


def _hourly_scale(r, hours, n_hist):
    # Mediana de |r| de las últimas n_hist barras con la MISMA hora UTC,
    # excluyendo la barra actual. Solo usa información pasada.
    n = len(r)
    abs_r = r.abs().values
    hours_arr = hours.values
    scale = np.full(n, np.nan)

    # Para cada hora del día, mantenemos el historial de |r| observado
    # hasta el momento (excluye la barra actual porque se actualiza después).
    buckets = {h: [] for h in range(24)}

    for i in range(n):
        h = hours_arr[i]
        buf = buckets[h]
        if len(buf) > 0:
            hist = buf[-n_hist:] if len(buf) > n_hist else buf
            scale[i] = np.median(hist)
        buf.append(abs_r[i])

    return pd.Series(scale, index=r.index)


def indicators(df, n_hist, k_ext, vol_max, hold_bars, k_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    log_ret = np.log(close / close.shift(1))

    hours = pd.Series(df.index.hour, index=df.index)
    s_h = _hourly_scale(log_ret, hours, n_hist)

    # ATR(24) clásico con true range, usando solo datos pasados.
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr24 = tr.rolling(window=24, min_periods=24).mean()

    atr_median500 = atr24.rolling(window=500, min_periods=100).median()
    atr_ratio = atr24 / atr_median500

    # Ventana de baja liquidez asiática: 22:00-06:00 UTC (envuelve medianoche)
    low_liq_window = (hours >= 22) | (hours <= 6)

    excess_drop = -log_ret / s_h  # cuanto más positivo, mayor caída anómala

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["hourly_scale"] = s_h
    out["excess_drop"] = excess_drop
    out["atr24"] = atr24
    out["atr_ratio"] = atr_ratio
    out["low_liq_window"] = low_liq_window.astype(float)
    out["prev_close"] = prev_close
    return out


def generate_signals(df, n_hist, k_ext, vol_max, hold_bars, k_stop):
    close = df["close"]
    n = len(df)

    ind = indicators(df, n_hist, k_ext, vol_max, hold_bars, k_stop)

    valid = ind["hourly_scale"].notna() & ind["atr_ratio"].notna()

    raw_signal = (
        valid
        & ind["low_liq_window"].astype(bool)
        & (ind["log_ret"] < -k_ext * ind["hourly_scale"])
        & (ind["atr_ratio"] <= vol_max)
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    signal_prev_close = np.nan

    raw_signal_vals = raw_signal.values
    close_vals = close.values
    atr_vals = ind["atr24"].values
    prev_close_vals = ind["prev_close"].values

    for i in range(n):
        if not in_position:
            # La señal se detecta en barra i (cerrada); se entra en apertura de i+1,
            # lo que en este contrato de señales booleanas equivale a marcar
            # entries en la barra i+1.
            if i > 0 and raw_signal_vals[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = close_vals[i]
                signal_prev_close = prev_close_vals[i - 1]
            continue
        else:
            bars_held = i - entry_idx
            atr_at_entry = atr_vals[entry_idx]
            stop_hit = (
                not np.isnan(atr_at_entry)
                and close_vals[i] < entry_price - k_stop * atr_at_entry
            )
            reversion_target = (
                not np.isnan(signal_prev_close)
                and close_vals[i] >= signal_prev_close
            )
            time_exit = bars_held >= hold_bars

            if stop_hit or reversion_target or time_exit:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                signal_prev_close = np.nan

    return entries, exits