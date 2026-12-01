import pandas as pd
import numpy as np

PARAM_SPACE = {
    "londres_n": (4, 10, "int"),
    "k_atr": (0.2, 2.0, "float"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (0.5, 3.0, "float"),
    "ny_open_hour": (11, 14, "int"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, londres_n, k_atr, hold_bars, stop_atr, ny_open_hour):
    atr14 = _atr(df, 14)

    # Retorno del tramo de Londres ya cerrado (últimas londres_n barras),
    # medido en la barra que precede al inicio del solapamiento.
    london_ret = df["close"] - df["close"].shift(londres_n)

    # Umbral en unidades de precio: k_atr * ATR
    threshold = k_atr * atr14

    # Marca de la barra de referencia: la última barra ANTES de la apertura
    # de Nueva York (inicio del solapamiento), sobre la que se mide el tramo.
    hour = df.index.hour
    is_pre_overlap_bar = (hour == (ny_open_hour - 1) % 24)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr14
    out["london_ret"] = london_ret
    out["threshold"] = threshold
    out["is_pre_overlap_bar"] = is_pre_overlap_bar
    out["signal_strength"] = london_ret - threshold
    return out


def generate_signals(df, londres_n, k_atr, hold_bars, stop_atr, ny_open_hour):
    ind = indicators(df, londres_n, k_atr, hold_bars, stop_atr, ny_open_hour)

    atr14 = ind["atr14"]
    london_ret = ind["london_ret"]
    threshold = ind["threshold"]
    is_pre_overlap_bar = ind["is_pre_overlap_bar"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    valid = is_pre_overlap_bar & atr14.notna() & london_ret.notna()
    # Condición de entrada evaluada en la barra pre-solapamiento; la entrada
    # real se ejecuta en la barra siguiente (apertura del solapamiento NY-Londres).
    raw_signal = valid & (london_ret > 0) & (london_ret > threshold)

    entry_candidate = raw_signal.shift(1, fill_value=False)

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    close = df["close"].values
    atr_vals = atr14.values

    for i in range(n):
        if not in_position:
            if entry_candidate.iloc[i]:
                entries.iloc[i] = True
                in_position = True
                entry_price = close[i]
                entry_idx = i
        else:
            bars_held = i - entry_idx
            stop_level = entry_price - stop_atr * atr_vals[entry_idx] if not np.isnan(atr_vals[entry_idx]) else -np.inf
            hit_stop = close[i] <= stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1

    return entries, exits