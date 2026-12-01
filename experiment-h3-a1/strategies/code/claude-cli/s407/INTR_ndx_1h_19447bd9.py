import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 4, "int"),
    "umbral_prev": (0.0, 1.5, "float"),
    "max_rango": (0.01, 0.05, "float"),
    "hold_bars": (1, 8, "int"),
}


def indicators(df, dia_semana, umbral_prev, max_rango, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    fecha = df.index.normalize()
    dia = pd.Series(df.index.dayofweek, index=df.index)

    es_primera_barra = pd.Series(fecha != fecha.to_series(index=df.index).shift(1), index=df.index)
    es_primera_barra.iloc[0] = True

    dia_id = fecha.factorize()[0]
    dia_id_series = pd.Series(dia_id, index=df.index)

    close_sesion = close.groupby(dia_id_series).last()
    high_sesion = high.groupby(dia_id_series).max()
    low_sesion = low.groupby(dia_id_series).min()

    close_prev_sesion = close_sesion.shift(1)
    high_prev_sesion = high_sesion.shift(1)
    low_prev_sesion = low_sesion.shift(1)
    close_prev_prev_sesion = close_sesion.shift(2)

    ret_prev_pct = (close_prev_sesion - close_prev_prev_sesion) / close_prev_prev_sesion * 100.0
    rango_prev = (high_prev_sesion - low_prev_sesion) / close_prev_sesion

    ret_prev_map = ret_prev_pct.reindex(dia_id_series).values
    rango_prev_map = rango_prev.reindex(dia_id_series).values

    ret_prev_full = pd.Series(ret_prev_map, index=df.index)
    rango_prev_full = pd.Series(rango_prev_map, index=df.index)

    posicion_en_dia = df.groupby(dia_id_series).cumcount() if hasattr(df.groupby(dia_id_series), "cumcount") else None
    if posicion_en_dia is None:
        posicion_en_dia = pd.Series(np.arange(len(df)), index=df.index)
        posicion_en_dia = posicion_en_dia - posicion_en_dia.groupby(dia_id_series).transform("min")

    out = pd.DataFrame(index=df.index)
    out["dia_semana_actual"] = dia
    out["ret_prev_sesion_pct"] = ret_prev_full
    out["rango_prev_sesion"] = rango_prev_full
    out["es_primera_barra"] = es_primera_barra.astype(float)
    out["posicion_en_dia"] = posicion_en_dia.astype(float)
    out["dia_id"] = dia_id_series.astype(float)

    return out


def generate_signals(df, dia_semana, umbral_prev, max_rango, hold_bars):
    ind = indicators(df, dia_semana, umbral_prev, max_rango, hold_bars)

    cond_dia = ind["dia_semana_actual"] == dia_semana
    cond_primera_barra = ind["es_primera_barra"] == 1.0
    cond_ret = ind["ret_prev_sesion_pct"] < -umbral_prev
    cond_rango = ind["rango_prev_sesion"] < max_rango

    entries = cond_primera_barra & cond_dia & cond_ret & cond_rango
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    dia_id = ind["dia_id"]
    pos_en_dia = ind["posicion_en_dia"]

    entry_idx_positions = np.where(entries.values)[0]

    for pos in entry_idx_positions:
        dia_id_entrada = dia_id.iloc[pos]
        mismo_dia_mask = (dia_id.values == dia_id_entrada)
        indices_mismo_dia = np.where(mismo_dia_mask)[0]
        ultima_barra_dia = indices_mismo_dia.max()

        salida_pos = pos + hold_bars
        if salida_pos > ultima_barra_dia:
            salida_pos = ultima_barra_dia
        if salida_pos >= n:
            salida_pos = n - 1

        exits.iloc[salida_pos] = True

    return entries, exits