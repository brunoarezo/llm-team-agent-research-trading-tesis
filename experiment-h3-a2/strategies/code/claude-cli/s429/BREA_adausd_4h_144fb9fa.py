import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "comp_len": (8, 45, "int"),
    "comp_ratio": (0.4, 1.0, "float"),
    "buffer_atr": (0.0, 0.6, "float"),
    "atr_len": (10, 50, "int"),
    "trail_atr": (1.5, 5.0, "float"),
}


def indicators(df, comp_len, comp_ratio, buffer_atr, atr_len, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    # True range y ATR (solo datos pasados/actuales)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_len).mean()

    # Rango de compresión: amplitud relativa de las últimas comp_len barras (incluye la actual)
    roll_high = high.rolling(comp_len).max()
    roll_low = low.rolling(comp_len).min()
    rango_comp = (roll_high - roll_low) / close

    # Mediana de rango_comp en una ventana mas larga (comp_len * 5) para definir "estrecho"
    med_window = max(comp_len * 5, comp_len + 1)
    mediana_rango = rango_comp.rolling(med_window).median()

    comprimido = rango_comp <= (comp_ratio * mediana_rango)

    # Niveles de ruptura: máximo/mínimo de las comp_len barras PREVIAS (excluida la actual)
    max_prev = high.shift(1).rolling(comp_len).max()
    min_prev = low.shift(1).rolling(comp_len).min()

    nivel_entrada = max_prev + buffer_atr * atr
    nivel_fallo = min_prev

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["rango_comp"] = rango_comp
    out["mediana_rango_comp"] = mediana_rango
    out["comprimido"] = comprimido.astype(float)
    out["max_prev"] = max_prev
    out["min_prev"] = min_prev
    out["nivel_entrada"] = nivel_entrada
    out["nivel_fallo"] = nivel_fallo
    return out


def generate_signals(df, comp_len, comp_ratio, buffer_atr, atr_len, trail_atr):
    ind = indicators(df, comp_len, comp_ratio, buffer_atr, atr_len, trail_atr)
    close = df["close"]

    comprimido_prev = ind["comprimido"].shift(1).fillna(0).astype(bool)
    nivel_entrada = ind["nivel_entrada"]
    nivel_fallo = ind["nivel_fallo"]
    atr = ind["atr"]

    valid = nivel_entrada.notna() & nivel_fallo.notna() & atr.notna()

    breakout = (close > nivel_entrada) & comprimido_prev & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    max_close_since_entry = -np.inf
    fail_level = np.nan

    close_vals = close.values
    breakout_vals = breakout.values
    fail_vals = nivel_fallo.values
    atr_vals = atr.values

    for i in range(n):
        if not in_position:
            if breakout_vals[i]:
                entries.iloc[i] = True
                in_position = True
                max_close_since_entry = close_vals[i]
                fail_level = fail_vals[i]
        else:
            c = close_vals[i]
            if c > max_close_since_entry:
                max_close_since_entry = c
            trail_stop = max_close_since_entry - trail_atr * atr_vals[i]

            exit_now = False
            if not np.isnan(trail_stop) and c <= trail_stop:
                exit_now = True
            if not np.isnan(fail_level) and c < fail_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                max_close_since_entry = -np.inf
                fail_level = np.nan

    return entries, exits