import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_period": (10, 40, "int"),
    "sma_period": (100, 300, "int"),
    "k": (0.5, 2.5, "float"),
    "s": (0.5, 3.0, "float"),
    "max_hold_bars": (8, 30, "int"),
}


def indicators(df, atr_period, sma_period, k, s, max_hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_period, min_periods=atr_period).mean()

    sma = close.rolling(window=sma_period, min_periods=sma_period).mean()

    hour = pd.Series(df.index.hour, index=df.index)
    day = df.index.normalize()

    # Cierre de referencia de las 21:00 UTC (barra que abre a las 20:00 UTC),
    # propagado hacia adelante SOLO dentro del mismo día (usa datos pasados).
    close_20 = close.where(hour == 20)
    close_21_level = close_20.groupby(day).ffill()

    atr_close_ratio = atr / close
    ret_vacio = np.log(close) - np.log(close_21_level)
    z = ret_vacio / atr_close_ratio

    stop_level = close - s * atr
    signal_strength = (-z) - k  # > 0 cuando la caida del vacio supera el umbral k
    hold_limit = pd.Series(float(max_hold_bars), index=df.index)

    out = pd.DataFrame(
        {
            "atr": atr,
            "sma": sma,
            "close_21": close_21_level,
            "ret_vacio": ret_vacio,
            "z": z,
            "stop_level": stop_level,
            "signal_strength": signal_strength,
            "hold_limit": hold_limit,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_period, sma_period, k, s, max_hold_bars):
    ind = indicators(df, atr_period, sma_period, k, s, max_hold_bars)

    close = df["close"]
    open_ = df["open"]
    hour = pd.Series(df.index.hour, index=df.index)

    z = ind["z"]
    sma = ind["sma"]
    atr = ind["atr"]
    close_21 = ind["close_21"]

    # Condicion evaluada en la barra que cierra a las 00:00 UTC (index.hour == 23):
    # caida del vacio nocturno mayor a k desviaciones-ATR, con el metal aun por
    # encima de su tendencia estructural de 200 barras.
    raw_signal = (
        (z < -k)
        & (close > sma)
        & (hour == 23)
        & z.notna()
        & sma.notna()
        & atr.notna()
        & close_21.notna()
    )

    # La entrada se ejecuta en la apertura de la barra 00:00-01:00 UTC siguiente,
    # usando solo informacion de la barra ya cerrada (hour == 23).
    entry_trigger = raw_signal.shift(1, fill_value=False) & (hour == 0)

    ref_level_at_entry = close_21.shift(1)
    atr_at_entry_series = atr.shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    open_vals = open_.values
    trigger_vals = entry_trigger.values
    ref_level_vals = ref_level_at_entry.values
    atr_entry_vals = atr_at_entry_series.values

    in_position = False
    entry_price = np.nan
    ref_level = np.nan
    atr_at_entry = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            c = close_vals[i]
            exit_now = False

            # (a) reversion completa del hueco: recupera el cierre de las 21:00 UTC
            if not np.isnan(ref_level) and c >= ref_level:
                exit_now = True
            # (b) la tesis esta agotada: cierre de la barra de 15:00 UTC del dia de entrada
            elif bars_held >= max_hold_bars:
                exit_now = True
            # (c) stop de proteccion
            elif not np.isnan(atr_at_entry) and c < (entry_price - s * atr_at_entry):
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False

        if (not in_position) and trigger_vals[i]:
            rl = ref_level_vals[i]
            ae = atr_entry_vals[i]
            if not np.isnan(rl) and not np.isnan(ae):
                entries.iloc[i] = True
                in_position = True
                entry_price = open_vals[i]
                ref_level = rl
                atr_at_entry = ae
                bars_held = 0

    return entries, exits