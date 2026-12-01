import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (8, 18, "int"),
    "dur_ventana": (2, 8, "int"),
    "k_atr": (0.1, 1.5, "float"),
    "n_ret": (2, 6, "int"),
    "hold_max": (2, 10, "int"),
}


def _atr(df, periodo=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(periodo, min_periods=periodo).mean()
    return atr


def indicators(df, hora_ini, dur_ventana, k_atr, n_ret, hold_max):
    close = df["close"]
    low = df["low"]
    hour = df.index.hour
    day = df.index.normalize()

    atr14 = _atr(df, 14)

    in_window = (hour >= hora_ini) & (hour < hora_ini + dur_ventana)
    in_window = pd.Series(in_window, index=df.index)

    # close de la última barra antes de hora_ini, del mismo día
    pre_window_mask = hour < hora_ini
    pre_close = pd.Series(np.where(pre_window_mask, close.values, np.nan), index=df.index)
    pre_close_df = pd.DataFrame({"day": day, "pre_close": pre_close})
    # último valor conocido de pre_close por día, propagado hacia adelante dentro del día
    pre_close_ffill = pre_close_df.groupby("day")["pre_close"].ffill()
    pre_close_ffill.index = df.index

    session_drift = close - pre_close_ffill
    session_drift = session_drift.where(in_window, np.nan)

    prev_close = close.shift(1)
    is_pullback = close < prev_close

    rolling_min_low = low.shift(1).rolling(n_ret, min_periods=n_ret).min()
    structure_intact = low >= rolling_min_low

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["in_window"] = in_window.astype(float)
    out["pre_close"] = pre_close_ffill
    out["session_drift"] = session_drift
    out["is_pullback"] = is_pullback.astype(float)
    out["rolling_min_low"] = rolling_min_low
    out["structure_intact"] = structure_intact.astype(float)
    out["hour"] = pd.Series(hour, index=df.index).astype(float)
    return out


def generate_signals(df, hora_ini, dur_ventana, k_atr, n_ret, hold_max):
    ind = indicators(df, hora_ini, dur_ventana, k_atr, n_ret, hold_max)
    close = df["close"]
    low = df["low"]
    hour = ind["hour"]

    in_window = ind["in_window"] > 0.5
    drift_ok = ind["session_drift"] > (k_atr * ind["atr14"])
    pullback_ok = ind["is_pullback"] > 0.5
    structure_ok = ind["structure_intact"] > 0.5

    entries = in_window & drift_ok & pullback_ok & structure_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx_list = np.flatnonzero(entries.values)
    rolling_min_low = ind["rolling_min_low"].values
    close_vals = close.values
    hour_vals = hour.values

    hora_fin = hora_ini + dur_ventana

    for idx in entry_idx_list:
        stop_level = rolling_min_low[idx]
        exit_idx = None
        limit = min(n - 1, idx + hold_max)
        for j in range(idx + 1, limit + 1):
            # salida por fin de ventana horaria
            if hour_vals[j] >= hora_fin or hour_vals[j] < hora_ini:
                exit_idx = j
                break
            # salida por ruptura de estructura
            if not np.isnan(stop_level) and close_vals[j] < stop_level:
                exit_idx = j
                break
        if exit_idx is None:
            exit_idx = limit
        exits.iloc[exit_idx] = True

    return entries, exits