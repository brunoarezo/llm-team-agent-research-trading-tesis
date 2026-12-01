import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_drawdown": (0.2, 1.3, "float"),
    "barras_min_sesion": (4, 16, "int"),
    "barras_hold": (6, 30, "int"),
    "stop_atr": (0.4, 1.8, "float"),
}


def indicators(df, umbral_drawdown, barras_min_sesion, barras_hold, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    dia = df.index.normalize()

    # ATR diario (14 periodos) calculado sobre barras diarias ya cerradas,
    # propagado hacia las barras intradía del día siguiente (sin usar el día actual).
    daily_high = high.groupby(dia).max()
    daily_low = low.groupby(dia).min()
    daily_close = close.groupby(dia).last()
    prev_close = daily_close.shift(1)
    tr = pd.concat(
        [
            daily_high - daily_low,
            (daily_high - prev_close).abs(),
            (daily_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_d_daily = tr.rolling(14, min_periods=14).mean()
    # Se usa el ATR calculado con el cierre del día anterior (shift(1)): disponible
    # desde la apertura del día actual, nunca con datos del propio día en curso.
    atr_d_daily_shifted = atr_d_daily.shift(1)
    atr_d = dia.map(atr_d_daily_shifted)
    atr_d = pd.Series(atr_d, index=df.index)

    # Apertura del día (primera barra de 15min de la sesión)
    open_d_daily = open_.groupby(dia).first()
    open_d = dia.map(open_d_daily)
    open_d = pd.Series(open_d, index=df.index)

    # Máximo intradía acumulado hasta la barra cerrada actual (incluyéndola), sin mirar al futuro
    max_d = high.groupby(dia).cummax()

    # Número de barra dentro de la sesión (0 = primera barra del día)
    barra_num = df.groupby(dia).cumcount()

    # Volumen medio de las últimas 20 barras (excluye la barra actual)
    vol_media20 = volume.rolling(20, min_periods=20).mean().shift(1)

    drawdown_atr = (max_d - close) / atr_d.replace(0, np.nan)

    out = pd.DataFrame(
        {
            "atr_d": atr_d,
            "open_d": open_d,
            "max_d": max_d,
            "drawdown_atr": drawdown_atr,
            "barra_num": barra_num,
            "vol_media20": vol_media20,
            "volume": volume,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, umbral_drawdown, barras_min_sesion, barras_hold, stop_atr):
    ind = indicators(df, umbral_drawdown, barras_min_sesion, barras_hold, stop_atr)

    close = df["close"]
    dia = df.index.normalize()

    cond_drawdown = ind["drawdown_atr"] > umbral_drawdown
    cond_dia_rojo = close < ind["open_d"]
    cond_sesion_avanzada = ind["barra_num"] >= barras_min_sesion
    cond_volumen = ind["volume"] > ind["vol_media20"]

    señal_cruda = cond_drawdown & cond_dia_rojo & cond_sesion_avanzada & cond_volumen
    señal_cruda = señal_cruda.fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dia_arr = dia.values
    es_ultima_barra_dia = np.zeros(n, dtype=bool)
    # marca True en la última barra de cada día
    dia_codes = pd.Series(dia_arr).astype("category").cat.codes.values
    for i in range(n - 1):
        if dia_codes[i] != dia_codes[i + 1]:
            es_ultima_barra_dia[i] = True
    es_ultima_barra_dia[n - 1] = True

    en_posicion = False
    dia_entrada = None
    barra_entrada_idx = -1
    precio_entrada = 0.0
    atr_entrada = 0.0
    ya_opero_hoy = False

    open_d_vals = ind["open_d"].values
    atr_d_vals = ind["atr_d"].values
    close_vals = close.values

    dia_actual_track = None

    for i in range(n):
        if dia_actual_track is None or dia_arr[i] != dia_actual_track:
            dia_actual_track = dia_arr[i]
            ya_opero_hoy = False

        if en_posicion:
            salida = False
            # (a) recupera la apertura del día
            if close_vals[i] >= open_d_vals[i]:
                salida = True
            # (b) barras_hold transcurridas
            if (i - barra_entrada_idx) >= barras_hold:
                salida = True
            # (c) última barra del día (no mantener posición entre sesiones)
            if es_ultima_barra_dia[i]:
                salida = True
            # stop de pérdidas
            if not np.isnan(atr_entrada) and close_vals[i] < (precio_entrada - stop_atr * atr_entrada):
                salida = True

            if salida:
                exits.iloc[i] = True
                en_posicion = False
        else:
            if (not ya_opero_hoy) and bool(señal_cruda.iloc[i]):
                entries.iloc[i] = True
                en_posicion = True
                ya_opero_hoy = True
                barra_entrada_idx = i
                precio_entrada = close_vals[i]
                atr_entrada = atr_d_vals[i]

    return entries, exits