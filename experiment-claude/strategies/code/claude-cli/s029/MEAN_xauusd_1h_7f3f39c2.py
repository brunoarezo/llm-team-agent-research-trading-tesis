import pandas as pd
import numpy as np

PARAM_SPACE = {
    "range_len": (10, 40, "int"),
    "k1": (1.3, 3.0, "float"),
    "c_pct": (0.2, 0.6, "float"),
    "v_mult": (1.1, 2.5, "float"),
    "trend_len": (20, 100, "int"),
}


def indicators(df, range_len, k1, c_pct, v_mult, trend_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = high - low
    avg_range = bar_range.rolling(range_len).mean()

    # posición del cierre dentro del rango de la barra (0=low, 1=high)
    range_safe = bar_range.replace(0, np.nan)
    close_pos = (close - low) / range_safe

    avg_vol = volume.rolling(range_len).mean()

    ma_trend = close.rolling(trend_len).mean()

    hour = df.index.hour
    in_session = (hour >= 9) & (hour < 21)

    out = pd.DataFrame(index=df.index)
    out["bar_range"] = bar_range
    out["avg_range"] = avg_range
    out["close_pos"] = close_pos
    out["avg_vol"] = avg_vol
    out["ma_trend"] = ma_trend
    out["in_session"] = in_session.astype(float)
    return out


def generate_signals(df, range_len, k1, c_pct, v_mult, trend_len):
    ind = indicators(df, range_len, k1, c_pct, v_mult, trend_len)

    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    bar_range = ind["bar_range"]
    avg_range = ind["avg_range"]
    close_pos = ind["close_pos"]
    avg_vol = ind["avg_vol"]
    ma_trend = ind["ma_trend"]
    in_session = ind["in_session"] > 0.5

    lower_bound = 0.5 - c_pct / 2.0
    upper_bound = 0.5 + c_pct / 2.0

    cond_range = bar_range > (k1 * avg_range)
    cond_close_center = (close_pos >= lower_bound) & (close_pos <= upper_bound)
    cond_volume = volume > (v_mult * avg_vol)
    cond_uptrend = close > ma_trend

    entries = cond_range & cond_close_center & cond_volume & in_session & cond_uptrend
    entries = entries.fillna(False)

    # Salida: h barras fijas tras la señal, o TP por múltiplo de rango medio,
    # o stop si se pierde el mínimo de la barra de señal.
    h = 6  # horizonte fijo de salida temporal (no es parámetro libre; ver stop/TP dinámicos abajo)
    k2 = 1.0  # múltiplo de rango medio para TP

    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    n = len(df)
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()
    avg_range_arr = avg_range.to_numpy()

    for i in entry_idx:
        entry_price = close_arr[i]
        stop_level = low_arr[i]
        tp_target = entry_price + k2 * avg_range_arr[i] if not np.isnan(avg_range_arr[i]) else np.nan

        exit_i = min(i + h, n - 1)
        for j in range(i + 1, min(i + h, n - 1) + 1):
            if not np.isnan(tp_target) and close_arr[j] >= tp_target:
                exit_i = j
                break
            if close_arr[j] < stop_level:
                exit_i = j
                break
        exits.iloc[exit_i] = True

    return entries, exits