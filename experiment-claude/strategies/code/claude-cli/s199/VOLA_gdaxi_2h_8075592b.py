import pandas as pd
import numpy as np

PARAM_SPACE = {
    "contr_mult": (0.4, 1.0, "float"),
    "rango_n": (5, 30, "int"),
    "ma_n": (10, 100, "int"),
    "hold_bars": (2, 12, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, contr_mult, rango_n, ma_n, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # Rango de cada barra cerrada y su media móvil (sin adelantar información)
    rango = high - low
    avg_rango = rango.rolling(rango_n, min_periods=rango_n).mean()

    # Filtro de contracción: barra actual y anterior por debajo de la media de rango
    contraction_now = rango < (contr_mult * avg_rango)
    contraction_prev = rango.shift(1) < (contr_mult * avg_rango.shift(1))
    contraction = (contraction_now & contraction_prev).astype(float)

    # Sesgo estructural alcista
    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    above_ma = (close > ma).astype(float)

    # ATR(14) clásico sobre barras cerradas, para el stop de salida
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["rango"] = rango
    out["avg_rango"] = avg_rango
    out["contraction"] = contraction
    out["ma"] = ma
    out["above_ma"] = above_ma
    out["atr14"] = atr14
    return out


def generate_signals(df, contr_mult, rango_n, ma_n, hold_bars, stop_atr):
    ind = indicators(df, contr_mult, rango_n, ma_n, hold_bars, stop_atr)

    close = df["close"]
    low = df["low"]

    raw_entry = (
        (ind["contraction"] > 0.5)
        & (close > ind["ma"])
        & ind["ma"].notna()
        & ind["avg_rango"].notna()
        & ind["atr14"].notna()
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_trade = 0
    stop_level = -np.inf

    close_vals = close.values
    low_vals = low.values
    atr_vals = ind["atr14"].values
    raw_entry_vals = raw_entry.values

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close_vals[i]
            hit_stop = c < stop_level
            hit_time = bars_in_trade >= hold_bars
            if hit_stop or hit_time:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                stop_level = -np.inf
                continue

        if (not in_position) and raw_entry_vals[i]:
            entries.iloc[i] = True
            in_position = True
            bars_in_trade = 0
            stop_level = low_vals[i] - stop_atr * atr_vals[i]

    return entries, exits