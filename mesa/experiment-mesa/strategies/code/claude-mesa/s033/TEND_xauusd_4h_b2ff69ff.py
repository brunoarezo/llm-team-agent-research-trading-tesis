import pandas as pd
import numpy as np

PARAM_SPACE = {
    "cpos_min": (0.40, 0.85, "float"),
    "rng_max": (0.60, 1.40, "float"),
    "hold": (3, 18, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, cpos_min, rng_max, hold, stop_atr):
    k = 3

    high = df["high"]
    low = df["low"]
    close = df["close"]

    rng = (high - low)
    clv = (close - low) / rng.replace(0.0, np.nan)
    clv = clv.fillna(0.5)

    tr = _true_range(df)
    atr20_raw = tr.rolling(window=20, min_periods=20).mean()
    # ATR20 debe terminar en t-3, estrictamente anterior a la ventana de k=3 barras.
    atr20 = atr20_raw.shift(k)

    clv_mean3 = clv.rolling(window=k, min_periods=k).mean()
    clv_min3 = clv.rolling(window=k, min_periods=k).min()
    tr_mean3 = tr.rolling(window=k, min_periods=k).mean()

    rng_thresh = rng_max * atr20

    out = pd.DataFrame(index=df.index)
    out["clv"] = clv
    out["clv_mean3"] = clv_mean3
    out["clv_min3"] = clv_min3
    out["tr_mean3"] = tr_mean3
    out["atr20"] = atr20
    out["rng_thresh"] = rng_thresh
    out["cond_cpos"] = clv_mean3 >= cpos_min
    out["cond_floor"] = clv_min3 >= 0.30
    out["cond_rng"] = tr_mean3 <= rng_thresh
    out["signal_raw"] = (
        out["cond_cpos"] & out["cond_floor"] & out["cond_rng"]
    ).fillna(False)

    return out


def generate_signals(df, cpos_min, rng_max, hold, stop_atr):
    ind = indicators(df, cpos_min, rng_max, hold, stop_atr)
    n = len(df)

    signal_raw = ind["signal_raw"].to_numpy()
    atr20 = ind["atr20"].to_numpy()
    close = df["close"].to_numpy()

    # La condición se evalúa en el cierre de la barra t; la entrada ocurre en
    # la apertura de la barra t+1 (shift(1) sobre la señal cruda, sin mirar al futuro).
    entry_signal = pd.Series(signal_raw, index=df.index).shift(1).fillna(False).to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    entry_atr = np.nan

    hold_i = int(round(hold))

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                entry_idx = i
                entry_price = close[i]
                entry_atr = atr20[entry_idx - 1] if entry_idx - 1 >= 0 else np.nan
        else:
            bars_held = i - entry_idx
            stop_hit = False
            if not np.isnan(entry_atr):
                stop_hit = close[i] < (entry_price - stop_atr * entry_atr)

            time_hit = bars_held >= hold_i

            if stop_hit or time_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                entry_atr = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits