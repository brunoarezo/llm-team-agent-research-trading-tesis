import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_semana": (0, 2, "int"),
    "umbral": (-2.0, 2.0, "float"),
    "hold_bars": (2, 12, "int"),
    "dias_lookback": (3, 10, "int"),
}


def _bars_por_dia(df):
    dias = df.index.normalize()
    conteos = pd.Series(1, index=df.index).groupby(dias).transform("size")
    return int(conteos.median())


def indicators(df, dia_semana, umbral, hold_bars, dias_lookback):
    close = df["close"]

    bpd = max(_bars_por_dia(df), 1)
    n_barras = max(int(dias_lookback * bpd), 1)

    ret_semana_previa = close.shift(1) / close.shift(1 + n_barras) - 1.0
    ret_semana_previa_pct = ret_semana_previa * 100.0

    dow = df.index.dayofweek.to_series(index=df.index)
    fecha = df.index.normalize()
    es_primera_barra_dia = fecha.to_series(index=df.index).ne(
        fecha.to_series(index=df.index).shift(1)
    )
    es_dia_objetivo = (dow == dia_semana)

    out = pd.DataFrame(index=df.index)
    out["ret_semana_previa_pct"] = ret_semana_previa_pct
    out["dow"] = dow.astype(float)
    out["es_primera_barra_dia"] = es_primera_barra_dia.astype(float)
    out["es_dia_objetivo"] = es_dia_objetivo.astype(float)
    return out


def generate_signals(df, dia_semana, umbral, hold_bars, dias_lookback):
    close = df["close"]
    low = df["low"]
    n = len(df)

    ind = indicators(df, dia_semana, umbral, hold_bars, dias_lookback)
    ret_prev = ind["ret_semana_previa_pct"]
    es_primera_barra_dia = ind["es_primera_barra_dia"].astype(bool)
    es_dia_objetivo = ind["es_dia_objetivo"].astype(bool)

    condicion_entrada = (
        es_dia_objetivo
        & es_primera_barra_dia
        & (ret_prev < umbral)
        & ret_prev.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    idx_entradas = np.flatnonzero(condicion_entrada.to_numpy())

    low_entrada_pendiente = None
    salida_pendiente_idx = None

    valores_low = low.to_numpy()
    valores_close = close.to_numpy()

    for i in range(n):
        if salida_pendiente_idx is not None:
            condicion_stop = valores_close[i] < low_entrada_pendiente
            if i >= salida_pendiente_idx or condicion_stop:
                exits.iloc[i] = True
                salida_pendiente_idx = None
                low_entrada_pendiente = None

        if condicion_entrada.iloc[i] and salida_pendiente_idx is None:
            entries.iloc[i] = True
            low_entrada_pendiente = valores_low[i]
            salida_pendiente_idx = i + hold_bars

    if salida_pendiente_idx is not None and n > 0:
        exits.iloc[n - 1] = True

    return entries, exits