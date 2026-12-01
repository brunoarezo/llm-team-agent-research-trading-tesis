import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_barras": (2, 6, "int"),
    "umbral_atr": (0.05, 0.6, "float"),
    "h_barras": (4, 10, "int"),
    "periodo_atr": (5, 20, "int"),
}


def _session_bar_index(df):
    # Numero de barra dentro de cada sesion (dia de calendario), empezando en 0
    day = df.index.normalize()
    return day, df.groupby(day).cumcount()


def indicators(df, k_barras, umbral_atr, h_barras, periodo_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    day, bar_idx = _session_bar_index(df)

    # ATR diario (Wilder simplificado) calculado sobre barras intradía agregadas por día,
    # usando solo información de días completos anteriores (shift(1)) para no mirar el futuro.
    daily_high = high.groupby(day).max()
    daily_low = low.groupby(day).min()
    daily_close = close.groupby(day).last()
    prev_close_daily = daily_close.shift(1)

    tr_daily = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close_daily).abs(),
            (daily_low - prev_close_daily).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr_daily = tr_daily.rolling(periodo_atr, min_periods=periodo_atr).mean()
    # El ATR del día D solo puede usar información hasta el cierre del día D-1
    atr_daily_shifted = atr_daily.shift(1)

    atr_por_barra = day.map(atr_daily_shifted)
    atr_por_barra = pd.Series(atr_por_barra.values, index=df.index)

    # Precio de apertura de la sesion (primera barra del dia) propagado hacia adelante
    open_sesion = close.groupby(day).transform(
        lambda s: df.loc[s.index, "open"].iloc[0]
    )

    # Retorno acumulado desde la apertura de la sesion hasta el cierre de la barra actual
    retorno_acumulado = close - open_sesion

    # Retorno acumulado del primer tramo (k_barras), materializado solo tras cerrar
    # la barra k_barras-1 (indice 0-based). Para barras posteriores se mantiene fijo
    # (valor conocido, no se actualiza con datos futuros).
    ret_tramo_inicial = retorno_acumulado.where(bar_idx == (k_barras - 1))
    ret_tramo_inicial = ret_tramo_inicial.groupby(day).ffill()

    umbral_valor = umbral_atr * atr_por_barra

    out = pd.DataFrame(index=df.index)
    out["bar_idx"] = bar_idx
    out["atr_diario_prev"] = atr_por_barra
    out["ret_tramo_inicial"] = ret_tramo_inicial
    out["umbral_valor"] = umbral_valor
    out["dispara_entrada_barra"] = (bar_idx == k_barras)
    out["dispara_salida_barra"] = (bar_idx == (k_barras + h_barras))
    return out


def generate_signals(df, k_barras, umbral_atr, h_barras, periodo_atr):
    ind = indicators(df, k_barras, umbral_atr, h_barras, periodo_atr)

    ret_tramo = ind["ret_tramo_inicial"]
    umbral_valor = ind["umbral_valor"]

    condicion_fuerza = (ret_tramo > 0) & (ret_tramo > umbral_valor)

    entries = ind["dispara_entrada_barra"] & condicion_fuerza.fillna(False)
    exits = ind["dispara_salida_barra"]

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits