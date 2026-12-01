import pandas as pd
import numpy as np

PARAM_SPACE = {
    "caida_umbral": (0.005, 0.03, "float"),
    "hold_bars": (1, 6, "int"),
    "atr_n": (5, 30, "int"),
    "take_mult": (0.5, 4.0, "float"),
    "tercio": (0.15, 0.5, "float"),
}


def _session_first_close(df):
    fecha = df.index.normalize()
    fecha_arr = fecha.to_numpy()
    close_arr = df["close"].to_numpy(dtype=float)
    n = len(df)
    first_close = np.empty(n)
    first_close[:] = np.nan
    current_day = None
    current_first = np.nan
    for i in range(n):
        d = fecha_arr[i]
        if d != current_day:
            current_day = d
            current_first = close_arr[i]
        first_close[i] = current_first
    return pd.Series(first_close, index=df.index)


def indicators(df, caida_umbral, hold_bars, atr_n, take_mult, tercio):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    first_close = _session_first_close(df)
    ret_dia = close / first_close - 1.0

    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango
    pos_en_rango = pos_en_rango.fillna(1.0)

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()
    atr_pct = atr / close

    out = pd.DataFrame(index=df.index)
    out["ret_dia"] = ret_dia
    out["pos_en_rango"] = pos_en_rango
    out["atr_pct"] = atr_pct
    out["caida_senal"] = (ret_dia < -caida_umbral) & (pos_en_rango < tercio)
    return out


def generate_signals(df, caida_umbral, hold_bars, atr_n, take_mult, tercio):
    ind = indicators(df, caida_umbral, hold_bars, atr_n, take_mult, tercio)
    n = len(df)
    close = df["close"].to_numpy(dtype=float)
    caida_senal = ind["caida_senal"].to_numpy(dtype=bool)
    atr_pct = ind["atr_pct"].to_numpy(dtype=float)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    entry_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            take_level = entry_price * (1.0 + take_mult * atr_pct[entry_idx]) if not np.isnan(atr_pct[entry_idx]) else np.inf
            hit_take = close[i] >= take_level if np.isfinite(take_level) else False
            time_exit = bars_held >= hold_bars
            if hit_take or time_exit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
            continue

        if caida_senal[i] and not np.isnan(atr_pct[i]):
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_price = close[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s