import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_n": (10, 60, "int"),
    "hora_ini": (0, 23, "int"),
    "ventana_h": (2, 10, "int"),
    "hold_bars": (2, 20, "int"),
    "pos_rango": (0.5, 0.85, "float"),
}


def indicators(df, ma_n, hora_ini, ventana_h, hold_bars, pos_rango):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()

    rng = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rng

    hora = pd.Series(df.index.hour, index=df.index)
    ini = int(hora_ini) % 24
    fin = (ini + int(ventana_h)) % 24
    if ini < fin:
        en_ventana = (hora >= ini) & (hora < fin)
    else:
        en_ventana = (hora >= ini) | (hora < fin)

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["pos_en_rango"] = pos_en_rango
    out["en_ventana_asiatica"] = en_ventana.astype(float)
    out["close_sobre_ma"] = (close > ma).astype(float)
    out["cierre_fuerte_previo"] = (pos_en_rango.shift(1) > pos_rango).astype(float)
    return out


def generate_signals(df, ma_n, hora_ini, ventana_h, hold_bars, pos_rango):
    ind = indicators(df, ma_n, hora_ini, ventana_h, hold_bars, pos_rango)

    close = df["close"]
    ma = ind["ma"]

    cierre_fuerte_previo = ind["cierre_fuerte_previo"] > 0.5
    close_sobre_ma = ind["close_sobre_ma"] > 0.5
    en_ventana = ind["en_ventana_asiatica"] > 0.5

    entries = cierre_fuerte_previo & close_sobre_ma & en_ventana
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_bajo_ma = (close < ma).fillna(False)

    en_posicion = False
    barras_en_pos = 0
    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            if close_bajo_ma.iloc[i] or barras_en_pos >= hold_bars:
                exits.iloc[i] = True
                en_posicion = False
                barras_en_pos = 0
            continue

        if entries.iloc[i]:
            en_posicion = True
            barras_en_pos = 0

    return entries, exits