import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_tokio": (0, 23, "int"),
    "hora_us_ini": (0, 23, "int"),
    "hora_us_fin": (0, 23, "int"),
    "umbral_us": (0.0, 2.0, "float"),
    "hold_bars": (1, 48, "int"),
}

_ATR_N = 14  # ventana fija de ATR (no es parámetro libre: solo normaliza el umbral)


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (df["high"] - df["low"]).abs(),
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, hora_tokio, hora_us_ini, hora_us_fin, umbral_us, hold_bars):
    hour = df.index.hour

    # ATR causal: usa solo barras ya cerradas hasta t-1 (shift(1) evita usar
    # el high/low de la propia barra de entrada, que aún no está cerrada
    # en el instante de decisión).
    tr = _true_range(df)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()
    atr_shift = atr.shift(1)

    # Apertura del tramo americano (barra hora_us_ini, ya cerrada) y cierre
    # del tramo americano (barra hora_us_fin, ya cerrada). ffill solo
    # propaga hacia adelante valores pasados/actuales, nunca futuros.
    us_ini_open = df["open"].where(hour == hora_us_ini).ffill()
    us_fin_close = df["close"].where(hour == hora_us_fin).ffill()

    us_return = us_fin_close - us_ini_open
    umbral_nivel = umbral_us * atr_shift

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["tr"] = tr
    out["atr"] = atr
    out["atr_shift"] = atr_shift
    out["us_ini_open"] = us_ini_open
    out["us_fin_close"] = us_fin_close
    out["us_return"] = us_return
    out["umbral_nivel"] = umbral_nivel
    return out


def generate_signals(df, hora_tokio, hora_us_ini, hora_us_fin, umbral_us, hold_bars):
    ind = indicators(df, hora_tokio, hora_us_ini, hora_us_fin, umbral_us, hold_bars)

    es_barra_tokio = ind["hour"] == hora_tokio
    condicion_flujo = (ind["us_return"] > 0) & (ind["us_return"] > ind["umbral_nivel"])

    entries = (es_barra_tokio & condicion_flujo).fillna(False)
    entries = entries.astype(bool)

    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits