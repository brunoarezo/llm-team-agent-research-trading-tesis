import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "tramo_bars": (1, 6, "int"),
    "vol_lookback": (20, 80, "int"),
    "k_umbral": (0.5, 2.5, "float"),
    "ma_period": (100, 300, "int"),
}

_CASH_CLOSE_HOUR = 15
_CASH_CLOSE_MINUTE = 30
_CASH_OPEN_HOUR = 9
_CASH_OPEN_MINUTE = 30


def _session_masks(df):
    hh = df.index.hour
    mm = df.index.minute
    is_close_bar = (hh == _CASH_CLOSE_HOUR) & (mm == _CASH_CLOSE_MINUTE)
    is_open_bar = (hh == _CASH_OPEN_HOUR) & (mm == _CASH_OPEN_MINUTE)
    return (
        pd.Series(is_close_bar, index=df.index),
        pd.Series(is_open_bar, index=df.index),
    )


def indicators(df, tramo_bars, vol_lookback, k_umbral, ma_period):
    close = df["close"]
    is_close_bar, is_open_bar = _session_masks(df)

    # retorno crudo del tramo final de la sesión (solo usa el propio close
    # y el close de 'tramo_bars' barras atrás: nada posterior a la barra actual)
    r_tramo = close / close.shift(tramo_bars) - 1.0

    # precio de referencia previo al tramo de venta, para la salida anticipada
    ref_price = close.shift(tramo_bars)

    # serie compacta: un valor de r_tramo por sesión, solo en la barra de
    # cierre del contado. Se compacta (dropna) antes de aplicar la ventana
    # móvil para que 'vol_lookback' cuente sesiones y no barras vacías.
    r_cierre_sesiones = r_tramo.where(is_close_bar).dropna()

    # volatilidad de ese retorno de tramo usando solo sesiones PREVIAS
    # (shift(1) antes del rolling: la sesión actual nunca entra en su propia
    # normalización)
    vol_sesiones = (
        r_cierre_sesiones.shift(1)
        .rolling(window=vol_lookback, min_periods=vol_lookback)
        .std()
    )
    r_norm_sesiones = r_cierre_sesiones / vol_sesiones

    # se reexpanden a la resolución de barras de 30min de forma causal
    # (ffill solo propaga hacia adelante valores ya conocidos)
    vol_tramo = vol_sesiones.reindex(df.index).ffill()
    r_tramo_norm = r_norm_sesiones.reindex(df.index).ffill()

    sma_regime = close.rolling(window=ma_period, min_periods=ma_period).mean()

    out = pd.DataFrame(index=df.index)
    out["r_tramo"] = r_tramo
    out["ref_price"] = ref_price
    out["vol_tramo"] = vol_tramo
    out["r_tramo_norm"] = r_tramo_norm
    out["sma_regime"] = sma_regime
    out["is_close_bar"] = is_close_bar.astype(float)
    out["is_open_bar"] = is_open_bar.astype(float)
    return out


def generate_signals(df, tramo_bars, vol_lookback, k_umbral, ma_period):
    close = df["close"]
    ind = indicators(df, tramo_bars, vol_lookback, k_umbral, ma_period)

    is_close_bar = ind["is_close_bar"].astype(bool)
    is_open_bar = ind["is_open_bar"].astype(bool)

    # filtro de régimen: solo absorber la venta forzada si el mercado de
    # fondo está estructuralmente alcista
    regime_ok = close > ind["sma_regime"]

    # venta de última hora anormalmente intensa respecto a su propia norma
    venta_anomala = ind["r_tramo_norm"] < -k_umbral

    entries = (is_close_bar & venta_anomala & regime_ok).fillna(False).astype(bool)

    # nivel de referencia (cierre previo al tramo de venta) fijado en la
    # barra de entrada y mantenido de forma causal mientras no haya una
    # nueva entrada
    ref_level = ind["ref_price"].where(entries).ffill()
    recupero_nivel = close >= ref_level

    # salida programada: primera barra de la sesión de contado siguiente,
    # o salida anticipada si el precio recupera el nivel previo al desplome
    exits = (is_open_bar | recupero_nivel).fillna(False).astype(bool)

    return entries, exits