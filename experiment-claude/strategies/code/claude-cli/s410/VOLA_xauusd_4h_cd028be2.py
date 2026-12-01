import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vent_vol": (10, 40, "int"),
    "ratio_compresion": (0.8, 1.0, "float"),
    "vent_rango": (15, 40, "int"),
    "umbral_bajo": (0.15, 0.35, "float"),
    "hold_max": (4, 12, "int"),
}


def indicators(df, vent_vol, ratio_compresion, vent_rango, umbral_bajo, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    rango_relativo = (high - low) / close
    media_movil_rv = rango_relativo.rolling(vent_vol, min_periods=vent_vol).mean()

    # percentil movil (mediana) de la media movil sobre 250 barras pasadas,
    # usando solo datos hasta la barra actual (incluida), sin lookahead
    percentil_movil = media_movil_rv.rolling(250, min_periods=vent_vol).median()
    umbral_compresion = percentil_movil * ratio_compresion

    compresion = media_movil_rv < umbral_compresion

    # posicion_en_rango: usa min/max de low/high sobre las vent_rango barras
    # cerradas ANTERIORES a la actual (shift(1) antes del rolling)
    roll_low_prev = low.shift(1).rolling(vent_rango, min_periods=vent_rango).min()
    roll_high_prev = high.shift(1).rolling(vent_rango, min_periods=vent_rango).max()

    rango_total = (roll_high_prev - roll_low_prev).replace(0, np.nan)
    posicion_en_rango = (close - roll_low_prev) / rango_total

    barra_alcista = close > open_

    out = pd.DataFrame(index=df.index)
    out["rango_relativo"] = rango_relativo
    out["media_movil_rv"] = media_movil_rv
    out["umbral_compresion"] = umbral_compresion
    out["compresion"] = compresion.astype(float)
    out["posicion_en_rango"] = posicion_en_rango
    out["barra_alcista"] = barra_alcista.astype(float)
    return out


def generate_signals(df, vent_vol, ratio_compresion, vent_rango, umbral_bajo, hold_max):
    ind = indicators(df, vent_vol, ratio_compresion, vent_rango, umbral_bajo, hold_max)

    compresion = ind["compresion"] > 0.5
    posicion_en_rango = ind["posicion_en_rango"]
    barra_alcista = ind["barra_alcista"] > 0.5
    rango_relativo = ind["rango_relativo"]
    media_movil_rv = ind["media_movil_rv"]

    entries_raw = (
        compresion
        & (posicion_en_rango < umbral_bajo)
        & barra_alcista
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_en_posicion = 0

    pos_vals = posicion_en_rango.to_numpy()
    rango_vals = rango_relativo.to_numpy()
    media_vals = media_movil_rv.to_numpy()
    entries_vals = entries_raw.to_numpy()

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if entries_vals[i]:
                en_posicion = True
                barras_en_posicion = 0
                entries_out[i] = True
        else:
            barras_en_posicion += 1
            salir = False

            pos_i = pos_vals[i]
            if not np.isnan(pos_i) and pos_i > 0.5:
                salir = True

            if barras_en_posicion >= hold_max:
                salir = True

            media_i = media_vals[i]
            rango_i = rango_vals[i]
            if not np.isnan(media_i) and media_i > 0 and rango_i > 3 * media_i:
                salir = True

            if salir:
                exits_out[i] = True
                en_posicion = False
                barras_en_posicion = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)

    return entries, exits