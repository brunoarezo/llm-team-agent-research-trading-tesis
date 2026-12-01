import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (5, 30, "int"),
    "cola_frac": (0.3, 0.8, "float"),
    "pct_vol": (70.0, 97.0, "float"),
    "hold_max": (4, 40, "int"),
    "atr_mult": (0.1, 1.0, "float"),
}


def _atr(high, low, close, periodo=14):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, lookback, cola_frac, pct_vol, hold_max, atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rango = (high - low).replace(0, np.nan)
    cola_inferior = close - low
    cola_ratio = (cola_inferior / rango).fillna(0.0)

    min_prev = low.shift(1).rolling(lookback, min_periods=lookback).min()
    barrido = low < min_prev

    # percentil de volumen de tics respecto a las ultimas 100 barras CERRADAS
    # (excluye la barra actual para no mirar al futuro relativo a si misma)
    vol_prev = volume.shift(1)

    def _pct_rank(window):
        if np.isnan(window[-1]):
            return np.nan
        actual = window[-1]
        return 100.0 * (window < actual).sum() / len(window)

    vol_concat = pd.concat([vol_prev, volume], axis=1)
    vol_pct_rank = volume.rolling(100, min_periods=100).apply(
        lambda w: 100.0 * (w < w[-1]).sum() / len(w), raw=True
    )

    atr = _atr(high, low, close, periodo=14)

    out = pd.DataFrame(index=df.index)
    out["cola_ratio"] = cola_ratio
    out["min_prev"] = min_prev
    out["barrido"] = barrido.astype(float)
    out["vol_pct_rank"] = vol_pct_rank
    out["atr"] = atr
    return out


def generate_signals(df, lookback, cola_frac, pct_vol, hold_max, atr_mult):
    ind = indicators(df, lookback, cola_frac, pct_vol, hold_max, atr_mult)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    cond_barrido = ind["barrido"] > 0
    cond_cola = ind["cola_ratio"] >= cola_frac
    cond_vol = ind["vol_pct_rank"] >= pct_vol

    entry_signal = (cond_barrido & cond_cola & cond_vol).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_high = close.values * np.nan
    entry_low = close.values * np.nan
    atr_vals = ind["atr"].values
    high_vals = high.values
    low_vals = low.values
    close_vals = close.values
    sig_vals = entry_signal.values

    in_position = False
    bars_since_entry = 0
    target_high = np.nan
    stop_level = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            hit_target = close_vals[i] > target_high
            hit_stop = low_vals[i] <= stop_level
            timed_out = bars_since_entry >= hold_max
            if hit_target or hit_stop or timed_out:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                target_high = np.nan
                stop_level = np.nan
        else:
            if sig_vals[i] and not np.isnan(atr_vals[i]):
                entries[i] = True
                in_position = True
                bars_since_entry = 0
                target_high = high_vals[i]
                stop_level = low_vals[i] - atr_mult * atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits