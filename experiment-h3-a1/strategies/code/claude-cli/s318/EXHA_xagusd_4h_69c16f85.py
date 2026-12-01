import pandas as pd
import numpy as np

PARAM_SPACE = {
    "p": (4, 20, "int"),
    "g": (0.3, 2.5, "float"),
    "ma_len": (20, 100, "int"),
    "hold_max": (5, 60, "int"),
    "s": (0.5, 3.0, "float"),
}


def indicators(df, p, g, ma_len, hold_max, s):
    close = df["close"]
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(p)

    tr = pd.concat([
        (high - low),
        (high - close.shift(1)).abs(),
        (low - close.shift(1)).abs(),
    ], axis=1).max(axis=1)
    atr50 = tr.rolling(50, min_periods=50).mean()

    # caída de p barras: cierre actual por debajo del cierre de hace p barras
    # en más de g veces el atr
    downmove = prev_close - close
    downmove_strength = downmove / atr50

    # volumen medio de tics de las ultimas p barras vs las p anteriores
    vol_recent = volume.rolling(p, min_periods=p).mean()
    vol_prior = vol_recent.shift(p)
    vol_declining = vol_recent < vol_prior

    # patron bajista completo con actividad decreciente
    bearish_exhaustion = (downmove_strength > g) & vol_declining

    # primera barra alcista (cierra por encima de su apertura) tras el patron
    bullish_bar = close > open_

    ma50 = close.rolling(ma_len, min_periods=ma_len).mean()

    out = pd.DataFrame(index=df.index)
    out["atr50"] = atr50
    out["downmove_strength"] = downmove_strength
    out["vol_recent"] = vol_recent
    out["vol_prior"] = vol_prior
    out["vol_declining"] = vol_declining.astype(float)
    out["bearish_exhaustion"] = bearish_exhaustion.astype(float)
    out["bullish_bar"] = bullish_bar.astype(float)
    out["ma50"] = ma50
    return out


def generate_signals(df, p, g, ma_len, hold_max, s):
    close = df["close"]
    open_ = df["open"]
    low = df["low"]

    ind = indicators(df, p, g, ma_len, hold_max, s)
    atr50 = ind["atr50"]
    ma50 = ind["ma50"]

    # patron: caida de p barras con actividad decreciente completada en la
    # barra anterior (evita mirar el futuro), seguida de la primera barra
    # que cierra por encima de su apertura hoy
    pattern_ready = ind["bearish_exhaustion"].shift(1).fillna(0).astype(bool)
    bullish_today = close > open_

    entries = pattern_ready & bullish_today & atr50.notna() & ma50.notna()
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_low = np.nan
    entry_atr = np.nan
    bars_since_entry = None

    close_vals = close.values
    low_vals = low.values
    ma50_vals = ma50.values
    atr50_vals = atr50.values
    entries_vals = entries.values

    in_position = False
    for i in range(n):
        if not in_position and entries_vals[i]:
            in_position = True
            entry_low = low_vals[i]
            entry_atr = atr50_vals[i]
            bars_since_entry = 0
            continue

        if in_position:
            bars_since_entry += 1
            hit_ma = (not np.isnan(ma50_vals[i])) and (close_vals[i] > ma50_vals[i])
            hit_time = bars_since_entry >= hold_max
            hit_stop = (not np.isnan(entry_atr)) and (close_vals[i] < entry_low - s * entry_atr)

            if hit_ma or hit_time or hit_stop:
                exits.iloc[i] = True
                in_position = False
                entry_low = np.nan
                entry_atr = np.nan
                bars_since_entry = None

    return entries, exits