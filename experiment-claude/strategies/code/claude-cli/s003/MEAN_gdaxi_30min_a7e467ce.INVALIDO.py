import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "G_min": (0.2, 1.8, "float"),
    "G_max": (2.0, 4.0, "float"),
    "sma_period": (200, 600, "int"),
    "stop_mult": (0.2, 1.8, "float"),
    "hold_bars": (4, 16, "int"),
}

# Barras de 30min que aproximan una sesión de contado completa (8h),
# usadas para escalar la desviación típica de retornos a un ATR proxy.
_N_SESSION_BARS = 16


def _compute(df, G_min, G_max, sma_period, stop_mult, hold_bars):
    close = df["close"]
    idx_hour = df.index.hour
    idx_minute = df.index.minute

    # Primera barra de la sesión de contado alemana (07:00-07:30 UTC).
    is_open_bar = pd.Series((idx_hour == 7) & (idx_minute == 0), index=df.index)

    # Cierre de la sesión previa: última barra completa antes de las 21:00 UTC
    # (la barra 20:30-21:00). Se propaga hacia adelante (ffill), lo que usa
    # solo información ya conocida, nunca futura.
    is_prev_close_bar = (idx_hour == 20) & (idx_minute == 30)
    session_close = close.where(is_prev_close_bar).ffill()

    # ATR proxy: desviación típica de retornos de 30min (200 barras) escalada
    # a la volatilidad esperada de una sesión completa.
    ret = close.pct_change()
    atr_proxy = ret.rolling(200).std() * math.sqrt(_N_SESSION_BARS)

    # Hueco normalizado, solo tiene sentido en la barra de apertura.
    gap = (close - session_close) / atr_proxy

    # Filtro de tendencia de fondo.
    sma_trend = close.rolling(int(sma_period)).mean()

    entries = (
        is_open_bar
        & (gap < -G_min)
        & (gap > -G_max)
        & (close > sma_trend)
    ).fillna(False)

    entry_group = entries.cumsum()
    bars_since_entry = df.groupby(entry_group).cumcount()
    has_entry = entry_group > 0

    entry_price = close.where(entries).ffill()
    entry_ref = session_close.where(entries).ffill()
    entry_atr = atr_proxy.where(entries).ffill()
    stop_level = entry_price - stop_mult * entry_atr

    time_exit = bars_since_entry >= int(hold_bars)
    gap_closed = close >= entry_ref
    stop_hit = close <= stop_level

    exits = (has_entry & (time_exit | gap_closed | stop_hit)).fillna(False)

    return {
        "gap": gap,
        "atr_proxy": atr_proxy,
        "sma_trend": sma_trend,
        "session_close": session_close,
        "bars_since_entry": bars_since_entry.astype(float).where(has_entry),
        "entry_price": entry_price,
        "stop_level": stop_level,
        "entries": entries.astype(bool),
        "exits": exits.astype(bool),
    }


def indicators(df, G_min, G_max, sma_period, stop_mult, hold_bars):
    vals = _compute(df, G_min, G_max, sma_period, stop_mult, hold_bars)
    return pd.DataFrame(
        {
            "gap": vals["gap"],
            "atr_proxy": vals["atr_proxy"],
            "sma_trend": vals["sma_trend"],
            "session_close": vals["session_close"],
            "bars_since_entry": vals["bars_since_entry"],
            "entry_price": vals["entry_price"],
            "stop_level": vals["stop_level"],
        },
        index=df.index,
    )


def generate_signals(df, G_min, G_max, sma_period, stop_mult, hold_bars):
    vals = _compute(df, G_min, G_max, sma_period, stop_mult, hold_bars)
    return vals["entries"], vals["exits"]