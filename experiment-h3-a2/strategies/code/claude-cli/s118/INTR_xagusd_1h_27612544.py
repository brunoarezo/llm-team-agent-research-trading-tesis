import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_ref": (0, 6, "int"),
    "hora_entrada": (5, 11, "int"),
    "umbral_ret": (0.3, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 8, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, hora_ref, hora_entrada, umbral_ret, atr_n, hold_bars):
    idx = df.index
    horas = idx.hour

    atr = _atr(df, atr_n)

    # Cierre de la última barra cuya hora coincide con hora_ref (ya cerrada,
    # calculado día a día usando solo información pasada/actual).
    close_ref = df["close"].where(horas == hora_ref).ffill()

    ret_desde_ref = (df["close"] - close_ref) / close_ref
    ret_en_atr = (df["close"] - close_ref) / atr.replace(0, np.nan)

    es_hora_entrada = pd.Series(horas == hora_entrada, index=idx)

    out = pd.DataFrame(
        {
            "atr": atr,
            "close_ref": close_ref,
            "ret_desde_ref": ret_desde_ref,
            "ret_en_atr": ret_en_atr,
            "es_hora_entrada": es_hora_entrada,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_ref, hora_entrada, umbral_ret, atr_n, hold_bars):
    ind = indicators(df, hora_ref, hora_entrada, umbral_ret, atr_n, hold_bars)

    condicion_desplazamiento = ind["ret_en_atr"] < -umbral_ret
    entries = (ind["es_hora_entrada"] & condicion_desplazamiento).fillna(False)

    n = len(df)
    close = df["close"].to_numpy()
    close_ref = ind["close_ref"].to_numpy()
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    en_posicion = False
    barras_en_pos = 0
    ref_objetivo = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            salida_tiempo = barras_en_pos >= hold_bars
            salida_reversion = (
                not np.isnan(ref_objetivo) and close[i] > ref_objetivo
            )
            if salida_tiempo or salida_reversion:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
                ref_objetivo = np.nan

        if entries_arr[i] and not en_posicion:
            en_posicion = True
            barras_en_pos = 0
            ref_objetivo = close_ref[i]

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits