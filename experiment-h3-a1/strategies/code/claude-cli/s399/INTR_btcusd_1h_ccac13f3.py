import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (0, 6, "int"),
    "ventanas_prev": (4, 14, "int"),
    "umbral_debil": (0.3, 2.0, "float"),
    "ventana_vol": (30, 220, "int"),
    "hold_barras": (2, 16, "int"),
}


def _ret_prev_window(df, ventanas_prev):
    ret = df["close"].pct_change()
    return ret.rolling(ventanas_prev).sum()


def indicators(df, hora_entrada, ventanas_prev, umbral_debil, ventana_vol, hold_barras):
    ret = df["close"].pct_change()
    suma_prev = _ret_prev_window(df, ventanas_prev)
    vol_ret = ret.rolling(ventana_vol).std()
    umbral_abs = umbral_debil * vol_ret
    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    close_inicio_tramo = df["close"].shift(ventanas_prev)

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["suma_prev"] = suma_prev
    out["vol_ret"] = vol_ret
    out["umbral_abs"] = umbral_abs
    out["es_hora_entrada"] = es_hora_entrada
    out["close_inicio_tramo"] = close_inicio_tramo
    return out


def generate_signals(df, hora_entrada, ventanas_prev, umbral_debil, ventana_vol, hold_barras):
    ind = indicators(df, hora_entrada, ventanas_prev, umbral_debil, ventana_vol, hold_barras)

    condicion_debilidad = ind["suma_prev"] < -ind["umbral_abs"]
    entries = ind["es_hora_entrada"] & condicion_debilidad
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)
    close = df["close"].values
    close_inicio_tramo = ind["close_inicio_tramo"].values
    entries_arr = entries.values

    entrada_idx = -1
    objetivo = np.nan

    for i in range(n):
        if entrada_idx >= 0:
            barras_desde_entrada = i - entrada_idx
            objetivo_alcanzado = (not np.isnan(objetivo)) and (close[i] > objetivo)
            if barras_desde_entrada >= hold_barras or objetivo_alcanzado:
                exits.iloc[i] = True
                entrada_idx = -1
                objetivo = np.nan

        if entries_arr[i] and entrada_idx < 0:
            entrada_idx = i
            objetivo = close_inicio_tramo[i]

    return entries, exits