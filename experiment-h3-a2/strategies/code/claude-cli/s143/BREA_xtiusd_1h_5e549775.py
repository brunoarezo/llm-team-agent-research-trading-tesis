import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (20, 100, "int"),
    "n_comp": (3, 15, "int"),
    "comp_pct": (0.4, 0.9, "float"),
    "break_n": (5, 30, "int"),
    "trail_atr": (1.5, 5.0, "float"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr


def indicators(df, n_tendencia, n_comp, comp_pct, break_n, trail_atr):
    close = df["close"]
    high = df["high"]

    tr = _true_range(df)
    atr_n = 14
    atr = tr.rolling(atr_n).mean()

    sma_tendencia = close.rolling(n_tendencia).mean()

    # Compresion previa: se calcula sobre TR DESPLAZADO una barra, de modo
    # que la propia barra de ruptura (con TR grande por definicion) nunca
    # entra en el promedio de compresion. Evita la contradiccion de exigir
    # a la vez "rango comprimido" y "ruptura fuerte" en la misma barra.
    tr_prev = tr.shift(1)
    avg_tr_comp = tr_prev.rolling(n_comp).mean()
    median_tr_200 = tr_prev.rolling(200, min_periods=50).median()
    compression_ratio = avg_tr_comp / median_tr_200

    # Nivel de ruptura: maximo de high de las break_n barras ANTERIORES,
    # excluyendo la barra actual (shift(1) antes del rolling).
    breakout_level = high.shift(1).rolling(break_n).max()

    out = pd.DataFrame(index=df.index)
    out["sma_tendencia"] = sma_tendencia
    out["atr"] = atr
    out["avg_tr_comp"] = avg_tr_comp
    out["median_tr_200"] = median_tr_200
    out["compression_ratio"] = compression_ratio
    out["breakout_level"] = breakout_level
    return out


def generate_signals(df, n_tendencia, n_comp, comp_pct, break_n, trail_atr):
    ind = indicators(df, n_tendencia, n_comp, comp_pct, break_n, trail_atr)
    close = df["close"]
    high = df["high"]

    regime = close > ind["sma_tendencia"]
    compression = ind["compression_ratio"] < comp_pct
    breakout = close > ind["breakout_level"]

    raw_entry = (regime & compression & breakout).fillna(False)

    atr = ind["atr"]
    hold_max = 300  # barras maximas de exposicion (constante interna, acota el trailing en lateral)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    max_high = -np.inf
    bars_held = 0

    raw_entry_vals = raw_entry.values
    high_vals = high.values
    close_vals = close.values
    atr_vals = atr.values

    for i in range(n):
        if in_position:
            if high_vals[i] > max_high:
                max_high = high_vals[i]
            bars_held += 1

            a = atr_vals[i]
            trail_hit = (not np.isnan(a)) and (close_vals[i] < max_high - trail_atr * a)
            time_hit = bars_held >= hold_max

            if trail_hit or time_hit:
                exits[i] = True
                in_position = False
                max_high = -np.inf
                bars_held = 0
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                max_high = high_vals[i]
                bars_held = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s