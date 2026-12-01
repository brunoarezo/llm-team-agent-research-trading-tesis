import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (0.3, 2.5, "float"),          # umbral de caida de la ventana de Tokio, en unidades de ATR
    "s": (0.5, 3.0, "float"),          # multiplo de ATR para el stop
    "sma_period": (100, 300, "int"),   # periodo de la media movil de tendencia
    "atr_period": (5, 30, "int"),      # periodo del ATR
}


def _atr(df, atr_period):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_period, min_periods=atr_period).mean()


def indicators(df, k, s, sma_period, atr_period):
    close = df["close"]
    hour = df.index.hour
    date = df.index.floor("D")

    atr = _atr(df, atr_period)
    sma = close.rolling(sma_period, min_periods=sma_period).mean()

    # Valor de cierre en la barra que cierra a las 00:00 UTC, propagado
    # hacia adelante durante el resto del dia (solo usa el propio dia,
    # nunca informacion futura).
    close_h0_raw = close.where(hour == 0)
    close_h0 = close_h0_raw.groupby(date).ffill()

    # Valor de cierre, ATR y SMA en la barra que cierra a las 06:00 UTC,
    # propagados hacia adelante durante el resto del dia.
    close_h6_raw = close.where(hour == 6)
    close_h6 = close_h6_raw.groupby(date).ffill()

    atr_h6_raw = atr.where(hour == 6)
    atr_h6 = atr_h6_raw.groupby(date).ffill()

    sma_h6_raw = sma.where(hour == 6)
    sma_h6 = sma_h6_raw.groupby(date).ffill()

    ret_tokio = np.log(close_h6) - np.log(close_h0)
    atr_frac = (atr_h6 / close_h6).replace(0, np.nan)
    z_tokio = ret_tokio / atr_frac

    entry_price_ref = close_h6  # precio de entrada = cierre de la barra de las 06:00
    stop_level = entry_price_ref - s * atr_h6
    target_level = close_h0

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "close_h0": close_h0,
            "close_h6": close_h6,
            "atr_h6": atr_h6,
            "sma_h6": sma_h6,
            "ret_tokio": ret_tokio,
            "z_tokio": z_tokio,
            "entry_price_ref": entry_price_ref,
            "stop_level": stop_level,
            "target_level": target_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, s, sma_period, atr_period):
    ind = indicators(df, k, s, sma_period, atr_period)
    close = df["close"]
    hour = df.index.hour

    # Condicion evaluada exclusivamente en la barra que cierra a las 06:00 UTC,
    # usando solo datos ya conocidos en ese momento (ventana de Tokio cerrada).
    condition_h6 = (
        (ind["z_tokio"] < -k)
        & (ind["close_h6"] > ind["sma_h6"])
        & (hour == 6)
    ).fillna(False)

    # La entrada se dispara en la barra inmediatamente siguiente (apertura de
    # la barra 06:00-07:00 UTC), usando shift(1): solo informacion pasada.
    entries = condition_h6.shift(1, fill_value=False)

    # Ventana de salida activa: desde la barra de entrada (07:00) hasta la
    # barra que cierra a las 16:00 UTC del mismo dia.
    active_window = (hour >= 7) & (hour <= 16)

    exit_time = (hour == 16)
    exit_target = active_window & (close >= ind["target_level"])
    exit_stop = active_window & (close < ind["stop_level"])

    exits = (exit_time | exit_target | exit_stop).fillna(False)

    entries = entries.reindex(df.index).fillna(False).astype(bool)
    exits = exits.reindex(df.index).fillna(False).astype(bool)

    return entries, exits