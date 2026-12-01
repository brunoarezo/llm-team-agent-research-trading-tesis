import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "r_mult": (1.2, 3.5, "float"),
    "pos_max": (0.2, 0.6, "float"),
    "tp_mult": (0.5, 3.0, "float"),
    "hold_max": (3, 40, "int"),
}


def indicators(df, atr_n, r_mult, pos_max, tp_mult, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)

    rango = high - low
    denom = rango.replace(0, np.nan)
    pos = (close - low) / denom

    umbral_rango = r_mult * atr

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["rango"] = rango
    out["pos_cierre"] = pos
    out["umbral_rango"] = umbral_rango
    out["cond_expansion"] = rango >= umbral_rango
    out["cond_pos_baja"] = pos <= pos_max
    return out


def generate_signals(df, atr_n, r_mult, pos_max, tp_mult, hold_max):
    ind = indicators(df, atr_n, r_mult, pos_max, tp_mult, hold_max)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    señal_valida = (ind["cond_expansion"] & ind["cond_pos_baja"]).fillna(False).to_numpy()

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    atr = ind["atr"].to_numpy()

    en_posicion = False
    barras_en_pos = 0
    precio_entrada = np.nan
    objetivo_tp = np.nan
    low_barra_señal = np.nan

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salir = False

            if close[i] >= objetivo_tp:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            elif close[i] < low_barra_señal:
                salir = True

            if salir:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                precio_entrada = np.nan
                objetivo_tp = np.nan
                low_barra_señal = np.nan
            continue

        # No estamos en posición: ¿se generó una señal válida en la barra anterior (i-1)
        # para entrar en la apertura de esta barra i?
        if i >= 1 and señal_valida[i - 1] and not np.isnan(atr[i - 1]):
            entries_arr[i] = True
            en_posicion = True
            barras_en_pos = 0
            precio_entrada = df["open"].to_numpy()[i]
            objetivo_tp = precio_entrada + tp_mult * atr[i - 1]
            low_barra_señal = low[i - 1]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits