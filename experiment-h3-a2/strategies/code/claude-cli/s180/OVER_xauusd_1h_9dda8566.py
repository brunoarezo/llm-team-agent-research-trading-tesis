import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_cierre": (17, 23, "int"),
    "ventana_ny": (4, 10, "int"),
    "pct_act": (0.2, 0.7, "float"),
    "atr_mult": (0.5, 2.5, "float"),
    "hold_bars": (4, 16, "int"),
}


def _atr_diario_sin_futuro(df):
    # ATR(14) calculado sobre barras DIARIAS ya cerradas, y desplazado un
    # dia completo antes de proyectarlo sobre las barras horarias, de modo
    # que el valor visible en cualquier hora del dia D solo use informacion
    # de dias anteriores (D-1, D-2, ...), nunca del dia en curso.
    daily_high = df["high"].resample("D").max()
    daily_low = df["low"].resample("D").min()
    daily_close = df["close"].resample("D").last()
    daily_prev_close = daily_close.shift(1)

    tr1 = daily_high - daily_low
    tr2 = (daily_high - daily_prev_close).abs()
    tr3 = (daily_low - daily_prev_close).abs()
    tr_diario = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)

    atr_diario = tr_diario.rolling(14, min_periods=5).mean()
    atr_diario_conocido = atr_diario.shift(1)
    atr_horario = atr_diario_conocido.reindex(df.index, method="ffill")
    return atr_horario


def indicators(df, hora_cierre, ventana_ny, pct_act, atr_mult, hold_bars):
    hora_cierre = int(round(hora_cierre))
    ventana_ny = int(round(ventana_ny))
    min_p = max(2, ventana_ny // 2)

    # actividad (tics) y rango de la sesion americana, medidos sobre las
    # ultimas 'ventana_ny' barras horarias ya cerradas (incluida la actual)
    vol_sesion = df["volume"].rolling(ventana_ny, min_periods=min_p).sum()
    max_sesion = df["high"].rolling(ventana_ny, min_periods=min_p).max()
    min_sesion = df["low"].rolling(ventana_ny, min_periods=min_p).min()
    rango_sesion = max_sesion - min_sesion

    atr_diario_h = _atr_diario_sin_futuro(df)
    rango_max_permitido = atr_mult * atr_diario_h

    # solo la barra que marca el cierre de la sesion americana es candidata
    es_cierre = pd.Series(df.index.hour == hora_cierre, index=df.index)

    # percentil de actividad calculado unicamente sobre la serie de barras
    # de cierre de sesiones pasadas (una por dia habil), nunca sobre horas
    # intermedias que no representan un cierre de sesion
    vol_sesion_cierre = vol_sesion.where(es_cierre)
    solo_cierres = vol_sesion_cierre.dropna()
    umbral_vol = solo_cierres.rolling(60, min_periods=20).quantile(pct_act)
    umbral_vol_full = umbral_vol.reindex(df.index)

    out = pd.DataFrame(index=df.index)
    out["vol_sesion"] = vol_sesion
    out["rango_sesion"] = rango_sesion
    out["atr_diario"] = atr_diario_h
    out["rango_max_permitido"] = rango_max_permitido
    out["umbral_vol_percentil"] = umbral_vol_full
    out["es_barra_cierre"] = es_cierre.astype(int)
    return out


def generate_signals(df, hora_cierre, ventana_ny, pct_act, atr_mult, hold_bars):
    hold_bars = int(round(hold_bars))

    ind = indicators(df, hora_cierre, ventana_ny, pct_act, atr_mult, hold_bars)

    es_cierre = ind["es_barra_cierre"].astype(bool)
    actividad_baja = ind["vol_sesion"] < ind["umbral_vol_percentil"]
    rango_controlado = ind["rango_sesion"] <= ind["rango_max_permitido"]

    entries = (es_cierre & actividad_baja & rango_controlado).fillna(False)
    entries = entries.astype(bool)

    # salida mecanica: exactamente 'hold_bars' barras despues de la entrada,
    # desplazamiento causal (hacia adelante en el indice), sin mirar futuro
    exits = entries.shift(hold_bars).fillna(False).astype(bool)

    return entries, exits