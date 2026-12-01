import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_cierre_ny": (18, 22, "int"),
    "horas_hold": (6, 14, "int"),
    "umbral_retorno": (-0.005, 0.002, "float"),
    "atr_periodo": (10, 30, "int"),
    "atr_mult_salida": (1.0, 4.0, "float"),
}


def _sesion_ny_returns(df, hora_cierre_ny):
    horas = df.index.hour
    es_cierre_ny = (horas == hora_cierre_ny)
    hora_apertura_ny = (hora_cierre_ny - 8) % 24
    es_apertura_ny = (horas == hora_apertura_ny)

    close_apertura = df["close"].where(es_apertura_ny).ffill()
    close_apertura_prev = close_apertura.shift(1)
    close_apertura_efectivo = close_apertura_prev.where(
        close_apertura.isna() | (close_apertura.index.to_series().dt.date
                                  != close_apertura.index.to_series().dt.date),
        close_apertura,
    )
    return es_cierre_ny, close_apertura


def indicators(df, hora_cierre_ny, horas_hold, umbral_retorno, atr_periodo, atr_mult_salida):
    horas = df.index.hour
    es_cierre_ny = (horas == hora_cierre_ny).astype(int)
    hora_apertura_ny = (hora_cierre_ny - 8) % 24
    es_apertura_ny = horas == hora_apertura_ny

    # Precio de apertura de la sesion americana (ultima barra con esa hora, propagado hacia adelante)
    close_en_apertura = df["close"].where(es_apertura_ny).ffill()

    # Retorno de la sesion americana ya cerrada, medido en la barra de cierre
    retorno_sesion_ny = (df["close"] / close_en_apertura) - 1.0
    retorno_sesion_ny = retorno_sesion_ny.where(es_cierre_ny.astype(bool))

    # ATR de atr_periodo barras (usando solo datos pasados/actuales)
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_periodo, min_periods=atr_periodo).mean()

    out = pd.DataFrame(index=df.index)
    out["es_cierre_ny"] = es_cierre_ny
    out["close_apertura_ny"] = close_en_apertura
    out["retorno_sesion_ny"] = retorno_sesion_ny
    out["umbral_retorno"] = umbral_retorno
    out["atr"] = atr
    out["atr_mult_salida"] = atr_mult_salida
    out["horas_hold"] = horas_hold
    return out


def generate_signals(df, hora_cierre_ny, horas_hold, umbral_retorno, atr_periodo, atr_mult_salida):
    ind = indicators(df, hora_cierre_ny, horas_hold, umbral_retorno, atr_periodo, atr_mult_salida)

    horas = df.index.hour
    es_cierre_ny = horas == hora_cierre_ny

    retorno_sesion_ny = ind["retorno_sesion_ny"]
    condicion_debilidad = retorno_sesion_ny <= umbral_retorno

    entries = (es_cierre_ny & condicion_debilidad.fillna(False)).fillna(False)
    entries = entries.astype(bool)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    atr_vals = ind["atr"].values
    entry_idx = np.where(entries.values)[0]

    for i in entry_idx:
        precio_entrada = close[i]
        limite = min(i + horas_hold, n - 1)
        salida_hecha = False
        for j in range(i + 1, limite + 1):
            atr_ref = atr_vals[i]
            if not np.isnan(atr_ref) and atr_ref > 0:
                retorno_acumulado = close[j] - precio_entrada
                if retorno_acumulado >= atr_mult_salida * atr_ref:
                    exits.iloc[j] = True
                    salida_hecha = True
                    break
        if not salida_hecha:
            exits.iloc[limite] = True

    return entries, exits