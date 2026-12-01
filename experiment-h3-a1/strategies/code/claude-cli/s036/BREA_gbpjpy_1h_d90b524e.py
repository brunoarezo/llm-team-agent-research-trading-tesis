import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "atr_period": (5, 30, "int"),
    "compression_ratio": (0.3, 1.2, "float"),
    "asian_end_hour": (5, 9, "int"),
    "exit_hour": (13, 20, "int"),
    "mid_exit_fraction": (0.3, 0.7, "float"),
}


def indicators(df, atr_period, compression_ratio, asian_end_hour, exit_hour, mid_exit_fraction):
    idx = df.index
    hour = idx.hour
    date = idx.normalize()

    high = df["high"]
    low = df["low"]

    asian_mask = hour < asian_end_hour

    masked_high = high.where(asian_mask)
    masked_low = low.where(asian_mask)

    # Rango asiatico acumulado (causal): crece barra a barra dentro de la
    # ventana 00:00-asian_end_hour y luego se mantiene fijo (ffill) el resto
    # del dia, usando unicamente informacion ya conocida en ese momento.
    asian_high = masked_high.groupby(date).cummax().groupby(date).ffill()
    asian_low = masked_low.groupby(date).cummin().groupby(date).ffill()

    asian_range = asian_high - asian_low
    asian_mid = asian_low + mid_exit_fraction * asian_range

    # ATR(14) "diario equivalente": construido con velas diarias y desplazado
    # un dia completo, de modo que al comparar la compresion del rango
    # asiatico de HOY solo se usa informacion de dias YA cerrados.
    daily = df.resample("D").agg({"high": "max", "low": "min", "close": "last"}).dropna(how="all")
    prev_close = daily["close"].shift(1)
    tr = pd.concat(
        [
            daily["high"] - daily["low"],
            (daily["high"] - prev_close).abs(),
            (daily["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_daily = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_daily_lagged = atr_daily.shift(1)

    atr_map = atr_daily_lagged.to_dict()
    atr_on_bar = pd.Series(date, index=idx).map(atr_map)

    compression_threshold = compression_ratio * atr_on_bar

    out = pd.DataFrame(
        {
            "asian_high": asian_high,
            "asian_low": asian_low,
            "asian_range": asian_range,
            "asian_mid": asian_mid,
            "atr_daily_lagged": atr_on_bar,
            "compression_threshold": compression_threshold,
        },
        index=idx,
    )
    return out


def generate_signals(df, atr_period, compression_ratio, asian_end_hour, exit_hour, mid_exit_fraction):
    ind = indicators(df, atr_period, compression_ratio, asian_end_hour, exit_hour, mid_exit_fraction)
    idx = df.index
    hour = idx.hour
    date = idx.normalize()
    close = df["close"]

    is_post_session = hour >= asian_end_hour
    compressed = ind["asian_range"] < ind["compression_threshold"]
    breakout = close > ind["asian_high"]

    raw_entry = (
        is_post_session
        & compressed
        & breakout
        & ind["asian_high"].notna()
        & ind["compression_threshold"].notna()
    )
    raw_entry = raw_entry.fillna(False)

    # Solo la primera barra de ruptura de cada dia cuenta como entrada.
    date_series = pd.Series(date, index=idx)
    day_cum = raw_entry.groupby(date_series).cumsum()
    entries = raw_entry & (day_cum == 1)

    # Salida por tiempo (fin del solapamiento Londres-NY) o por reversion
    # por debajo del punto medio del rango asiatico, lo que ocurra primero.
    time_exit = is_post_session & (hour >= exit_hour)
    mid_exit = is_post_session & (close < ind["asian_mid"])

    exits = (time_exit | mid_exit).fillna(False)
    entries = entries.fillna(False).astype(bool)
    exits = exits.astype(bool)

    return entries, exits