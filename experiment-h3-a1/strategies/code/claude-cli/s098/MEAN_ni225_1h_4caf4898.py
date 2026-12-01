import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "umbral_gap": (0.2, 2.0, "float"),
    "barras_us": (3, 12, "int"),
    "hold_bars": (2, 12, "int"),
}


def _session_marks(df):
    """Detecta la primera barra de cada sesion de trading (cambio de dia)."""
    dias = df.index.normalize()
    es_primera_barra = dias != dias.to_series().shift(1).values
    es_primera_barra = pd.Series(es_primera_barra, index=df.index)
    return dias, es_primera_barra


def indicators(df, atr_n, umbral_gap, barras_us, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]

    prev_close = close.shift(1)

    # ATR clasico (rolling, solo con datos pasados)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    dias, es_primera_barra = _session_marks(df)

    # close de la sesion anterior: el ultimo close disponible antes de que
    # comience la sesion actual. Se propaga con ffill usando solo el pasado.
    close_sesion_anterior = prev_close.where(es_primera_barra).ffill()
    close_sesion_anterior = close_sesion_anterior.shift(1).where(
        es_primera_barra, np.nan
    )
    # Simplificado: el close de la sesion previa es el ultimo close antes
    # de la primera barra de la sesion actual, propagado (ya cerrado).
    close_sesion_anterior = prev_close.where(es_primera_barra).ffill()

    # open de la sesion actual: open de la primera barra de esa sesion,
    # propagado hacia adelante dentro de la sesion (dato ya fijado al abrir).
    open_sesion = open_.where(es_primera_barra).ffill()

    gap_norm = (open_sesion - close_sesion_anterior) / atr

    # Retorno acumulado de las ultimas barras_us barras YA CERRADAS antes de
    # la barra actual (tramo nocturno / horario americano visto desde ni225).
    ret_barra = close.pct_change()
    ret_acum_us = ret_barra.rolling(barras_us, min_periods=barras_us).sum()
    # Se usa shift(1) para asegurar que, en la primera barra de la sesion,
    # el retorno acumulado corresponde estrictamente a barras cerradas
    # anteriores a la apertura de esa sesion.
    ret_acum_us_cerrado = ret_acum_us.shift(1)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["close_sesion_anterior"] = close_sesion_anterior
    out["open_sesion"] = open_sesion
    out["gap_norm"] = gap_norm
    out["ret_acum_us_cerrado"] = ret_acum_us_cerrado
    out["es_primera_barra"] = es_primera_barra.astype(int)
    out["hold_bars_param"] = hold_bars
    return out


def generate_signals(df, atr_n, umbral_gap, barras_us, hold_bars):
    ind = indicators(df, atr_n, umbral_gap, barras_us, hold_bars)

    es_primera_barra = ind["es_primera_barra"].astype(bool)
    gap_norm = ind["gap_norm"]
    ret_us = ind["ret_acum_us_cerrado"]
    close_sesion_anterior = ind["close_sesion_anterior"]
    close = df["close"]

    condicion_hueco = gap_norm <= -umbral_gap
    condicion_no_confirmado = ret_us >= 0

    entries = es_primera_barra & condicion_hueco & condicion_no_confirmado
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    idx_entradas = np.flatnonzero(entries.values)
    for i in idx_entradas:
        limite = min(i + hold_bars, n - 1)
        objetivo = close_sesion_anterior.iloc[i]
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            if not pd.isna(objetivo) and close.iloc[j] >= objetivo:
                exits.iloc[j] = True
                salida_hecha = True
                break
        if not salida_hecha:
            exits.iloc[limite] = True

    return entries, exits