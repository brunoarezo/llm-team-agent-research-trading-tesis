import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_sigma": (0.3, 2.5, "float"),
    "n_vol": (5, 60, "int"),
    "n_filtro": (5, 60, "int"),
}


def indicators(df, k_sigma, n_vol, n_filtro):
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)

    # Barra de cierre de contado: última barra completa antes de 21:00 UTC (20:00-21:00)
    mask_cash_close = hour == 20
    # Barra de apertura de contado: primera barra completa tras la apertura 14:30 UTC (15:00-16:00)
    mask_cash_open = hour == 15

    # Cierre de contado propagado hacia adelante: en cualquier instante posterior a
    # las 21:00 UTC de un día y anterior a las 21:00 UTC del siguiente, este valor
    # es exactamente "el cierre de contado del día previo". Solo usa información pasada.
    prev_cash_close = close.where(mask_cash_close).ffill()

    # Cierre de la primera barra completa tras la apertura de contado, propagado
    # durante el resto de la sesión (solo usa el propio dato ya materializado).
    cash_open_ref = close.where(mask_cash_open).ffill()

    # Retorno overnight: desde el cierre de contado previo hasta la apertura de contado.
    overnight_return = cash_open_ref / prev_cash_close - 1.0

    # Serie diaria (una observación por sesión, en la barra de apertura de contado)
    # para estimar la volatilidad reciente del tramo overnight, usando solo sesiones
    # PREVIAS (shift(1)) a la que se está evaluando.
    daily_overnight = overnight_return[mask_cash_open]
    overnight_vol_daily = daily_overnight.shift(1).rolling(n_vol, min_periods=n_vol).std()
    overnight_vol = overnight_vol_daily.reindex(df.index).ffill()

    # Filtro de tendencia: SMA de los cierres de contado (una barra por sesión),
    # propagada hacia adelante hasta el siguiente cierre de contado.
    daily_close = close[mask_cash_close]
    sma_daily = daily_close.rolling(n_filtro, min_periods=n_filtro).mean()
    sma_filtro = sma_daily.reindex(df.index).ffill()

    out = pd.DataFrame(index=df.index)
    out["overnight_return"] = overnight_return
    out["overnight_vol"] = overnight_vol
    out["sma_filtro"] = sma_filtro
    out["prev_cash_close"] = prev_cash_close
    out["cash_open_ref"] = cash_open_ref
    out["umbral_k_sigma"] = k_sigma * overnight_vol
    return out


def generate_signals(df, k_sigma, n_vol, n_filtro):
    ind = indicators(df, k_sigma, n_vol, n_filtro)
    close = df["close"]
    hour = pd.Series(df.index.hour, index=df.index)

    overnight_return = ind["overnight_return"]
    overnight_vol = ind["overnight_vol"]
    sma_filtro = ind["sma_filtro"]
    prev_cash_close = ind["prev_cash_close"]

    datos_validos = (
        overnight_return.notna()
        & overnight_vol.notna()
        & sma_filtro.notna()
        & prev_cash_close.notna()
    )

    # (a) el retorno overnight es negativo y anormalmente grande frente a su propia
    # volatilidad reciente
    caida_anormal = (overnight_return < 0) & (
        overnight_return.abs() > (k_sigma * overnight_vol)
    )
    # (b) el cierre de contado previo está por encima de su media móvil: no se compra
    # caída dentro de un mercado ya roto a la baja
    tendencia_ok = prev_cash_close > sma_filtro

    condicion = (caida_anormal & tendencia_ok & datos_validos).fillna(False)

    # Se entra en la apertura de la barra siguiente a la de apertura de contado (hour 16)
    entries = condicion & (hour == 16)

    # Salida por recuperación: el precio vuelve a alcanzar el cierre de contado del
    # día anterior durante la sesión (antes del cierre forzado)
    recuperacion = (close >= prev_cash_close) & hour.isin([16, 17, 18, 19])

    # Tope duro: cierre en la barra de cierre de contado del mismo día, sin excepción
    cierre_forzado = hour == 20

    exits = (recuperacion | cierre_forzado).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits