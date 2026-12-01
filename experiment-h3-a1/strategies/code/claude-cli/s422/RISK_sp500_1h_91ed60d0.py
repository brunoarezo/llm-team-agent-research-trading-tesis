import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_lookback": (10, 30, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "k_tics": (1.0, 2.5, "float"),
    "frac_rec": (0.2, 0.8, "float"),
    "hold_bars": (4, 30, "int"),
}


def _atr(df, period=24):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, n_lookback, k_caida, k_tics, frac_rec, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    atr24 = _atr(df, 24)
    # pico previo a la barra actual (no incluye la barra actual => sin look-ahead)
    rolling_max = high.rolling(n_lookback, min_periods=n_lookback).max().shift(1)
    nivel_caida = rolling_max - k_caida * atr24

    vol_mediana = volume.rolling(120, min_periods=120).median()
    ratio_tics = volume / vol_mediana

    rango = (high - low).replace(0, np.nan)
    frac_cierre = (close - low) / rango

    caida_magnitud = rolling_max - low

    out = pd.DataFrame(index=df.index)
    out["atr24"] = atr24
    out["rolling_max"] = rolling_max
    out["nivel_caida"] = nivel_caida
    out["vol_mediana"] = vol_mediana
    out["ratio_tics"] = ratio_tics
    out["frac_cierre"] = frac_cierre
    out["caida_magnitud"] = caida_magnitud
    return out


def generate_signals(df, n_lookback, k_caida, k_tics, frac_rec, hold_bars):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    ind = indicators(df, n_lookback, k_caida, k_tics, frac_rec, hold_bars)
    rolling_max = ind["rolling_max"]
    nivel_caida = ind["nivel_caida"]
    ratio_tics = ind["ratio_tics"]
    atr24 = ind["atr24"]

    cond1 = close <= nivel_caida
    cond2 = ratio_tics >= k_tics
    cond3 = ((close - low) >= 0.5 * (high - low)) & (close > low.shift(1))

    raw_entry = (cond1 & cond2 & cond3).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_v = close.values
    low_v = low.values
    rolling_max_v = rolling_max.values
    atr_v = atr24.values
    raw_entry_v = raw_entry.values

    in_pos = False
    bars_held = 0
    entry_price = 0.0
    target = 0.0
    invalid_level = 0.0

    for i in range(n):
        if in_pos:
            bars_held += 1
            c = close_v[i]
            if c >= target or bars_held >= hold_bars or c <= invalid_level:
                exits.iloc[i] = True
                in_pos = False
            continue

        if raw_entry_v[i]:
            peak = rolling_max_v[i]
            atr_i = atr_v[i]
            if np.isnan(peak) or np.isnan(atr_i):
                continue
            low_entry = low_v[i]
            drop = peak - low_entry
            if drop <= 0:
                continue
            entries.iloc[i] = True
            in_pos = True
            bars_held = 0
            entry_price = close_v[i]
            target = low_entry + frac_rec * drop
            invalid_level = entry_price - (k_caida / 2.0) * atr_i

    return entries, exits