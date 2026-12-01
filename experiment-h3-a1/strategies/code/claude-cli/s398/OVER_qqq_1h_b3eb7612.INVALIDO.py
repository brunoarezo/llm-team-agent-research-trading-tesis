import pandas as pd
import numpy as np

PARAM_SPACE = {
    "rango_max_mult": (1.0, 3.0, "float"),
    "ventana_atr": (10, 40, "int"),
    "hold_barras": (1, 7, "int"),
}


def indicators(df, rango_max_mult, ventana_atr, hold_barras):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_media = tr.rolling(window=ventana_atr, min_periods=ventana_atr).mean()

    fecha = df.index.normalize()
    fecha_sig = pd.Series(fecha, index=df.index).shift(-1)
    es_ultima_barra_sesion = fecha != fecha_sig
    es_ultima_barra_sesion = es_ultima_barra_sesion.fillna(False)

    pos_en_sesion = pd.Series(fecha, index=df.index).groupby(fecha).cumcount()

    out = pd.DataFrame(index=df.index)
    out["true_range"] = tr
    out["atr_media"] = atr_media
    out["rango_ratio"] = tr / atr_media
    out["es_ultima_barra_sesion"] = es_ultima_barra_sesion.astype(float)
    out["pos_en_sesion"] = pos_en_sesion.astype(float)
    return out


def generate_signals(df, rango_max_mult, ventana_atr, hold_barras):
    ind = indicators(df, rango_max_mult, ventana_atr, hold_barras)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    fecha = df.index.normalize()
    es_ultima_barra_sesion = ind["es_ultima_barra_sesion"].astype(bool)
    rango_ratio = ind["rango_ratio"]

    filtro_rango_ok = rango_ratio.fillna(np.inf) <= rango_max_mult

    entrada_mask = (es_ultima_barra_sesion & filtro_rango_ok).to_numpy()

    fechas_unicas = pd.Index(fecha.unique()).sort_values()
    fecha_a_idx = {}
    for i, f in enumerate(fecha):
        fecha_a_idx.setdefault(f, []).append(i)

    dias_ordenados = list(fechas_unicas)
    dia_a_pos = {d: i for i, d in enumerate(dias_ordenados)}

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not entrada_mask[i]:
            continue
        entries_arr[i] = True

        dia_actual = fecha[i]
        pos_dia = dia_a_pos[dia_actual]

        salida_idx = None
        dias_buscados = 0
        for j in range(pos_dia + 1, len(dias_ordenados)):
            if dias_buscados >= 5:
                break
            dias_buscados += 1
            dia_sig = dias_ordenados[j]
            barras_dia_sig = fecha_a_idx[dia_sig]
            objetivo_pos = hold_barras - 1
            if objetivo_pos < len(barras_dia_sig):
                salida_idx = barras_dia_sig[objetivo_pos]
                break
            else:
                if dias_buscados >= 5:
                    salida_idx = barras_dia_sig[-1]
                    break

        if salida_idx is None:
            dias_restantes = dias_ordenados[pos_dia + 1: pos_dia + 1 + 5]
            if dias_restantes:
                ultimo_dia = dias_restantes[-1]
                salida_idx = fecha_a_idx[ultimo_dia][-1]
            else:
                salida_idx = n - 1

        exits_arr[salida_idx] = True

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits