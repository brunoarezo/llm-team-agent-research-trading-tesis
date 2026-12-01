import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (5, 30, "int"),
    "caida_max": (0.5, 4.0, "float"),
    "stop_atr": (1.0, 6.0, "float"),
    "hold_barras": (4, 24, "int"),
}


def _atr(df, n_atr):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(n_atr, min_periods=n_atr).mean()
    return atr


def indicators(df, n_atr, caida_max, stop_atr, hold_barras):
    idx = df.index
    hour = idx.hour

    # Apertura y cierre de la sesion de contado de Nueva York (hora fija, no optimizada).
    # 09:30-16:00 hora de NY -> en barras horarias se aproxima a 9 y 15/16.
    es_apertura = hour == 9
    es_cierre = hour == 15

    atr = _atr(df, n_atr)

    # Retorno intradia acumulado desde la ultima apertura de sesion hasta la barra actual.
    dia = idx.normalize()
    apertura_precio = df["open"].where(es_apertura)
    apertura_precio = apertura_precio.groupby(dia).transform(lambda s: s.ffill())
    ret_sesion = df["close"] - apertura_precio

    caida_en_atr = (-ret_sesion) / atr

    out = pd.DataFrame(index=idx)
    out["atr"] = atr
    out["es_apertura"] = es_apertura.astype(int)
    out["es_cierre"] = es_cierre.astype(int)
    out["apertura_precio"] = apertura_precio
    out["ret_sesion"] = ret_sesion
    out["caida_en_atr"] = caida_en_atr
    return out


def generate_signals(df, n_atr, caida_max, stop_atr, hold_barras):
    ind = indicators(df, n_atr, caida_max, stop_atr, hold_barras)
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    es_cierre = ind["es_cierre"].values.astype(bool)
    caida_en_atr = ind["caida_en_atr"].values
    atr = ind["atr"].values
    close = df["close"].values

    valido = ~np.isnan(caida_en_atr) & ~np.isnan(atr)

    entrada_candidata = es_cierre & valido & (caida_en_atr <= caida_max)

    en_posicion = False
    barras_en_pos = 0
    precio_entrada = 0.0
    atr_entrada = 0.0
    i = 0
    while i < n:
        if not en_posicion:
            if entrada_candidata[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_en_pos = 0
                precio_entrada = close[i]
                atr_entrada = atr[i]
        else:
            barras_en_pos += 1
            stop_tocado = (
                atr_entrada > 0
                and not np.isnan(atr_entrada)
                and (precio_entrada - close[i]) >= stop_atr * atr_entrada
            )
            tiempo_cumplido = barras_en_pos >= hold_barras
            if stop_tocado or tiempo_cumplido:
                exits.iloc[i] = True
                en_posicion = False
        i += 1

    return entries, exits