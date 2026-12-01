import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),          # periodo del ATR
    "comp_q": (0.1, 0.5, "float"),    # cuantil de compresion del ATR
    "lookback": (50, 300, "int"),     # ventana historica para el cuantil de ATR
    "break_n": (5, 40, "int"),        # longitud del canal de ruptura
    "stop_atr": (1.0, 5.0, "float"),  # multiplo de ATR para el trailing stop
}

# Limite fijo de barras en posicion (no es un parametro libre: no cambia
# la logica cualitativa de entrada/salida, solo acota el tiempo maximo).
_HOLD_MAX = 60


def indicators(df, atr_n, comp_q, lookback, break_n, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr = tr.rolling(atr_n).mean()
    atr_quantile = atr.rolling(lookback).quantile(comp_q)
    compression = (atr < atr_quantile).astype(float)

    # Canales calculados con datos estrictamente anteriores a la barra actual
    # (shift(1) antes del rolling) para no incluir el propio maximo/minimo
    # de la barra que se evalua.
    upper_channel = high.shift(1).rolling(break_n).max()
    lower_channel = low.shift(1).rolling(break_n).min()

    return pd.DataFrame(
        {
            "atr": atr,
            "atr_quantile": atr_quantile,
            "compression": compression,
            "upper_channel": upper_channel,
            "lower_channel": lower_channel,
        },
        index=df.index,
    )


def generate_signals(df, atr_n, comp_q, lookback, break_n, stop_atr):
    ind = indicators(df, atr_n, comp_q, lookback, break_n, stop_atr)
    close = df["close"]

    compression_prev = ind["compression"].shift(1).fillna(0).astype(bool)
    breakout_raw = close > ind["upper_channel"]
    breakdown_raw = close < ind["lower_channel"]

    entry_signal = (breakout_raw & compression_prev).fillna(False).to_numpy()
    breakdown_sig = breakdown_raw.fillna(False).to_numpy()
    atr_values = ind["atr"].to_numpy()
    close_values = close.to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0
    max_since_entry = np.nan

    for i in range(n):
        if not in_position:
            if entry_signal[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                max_since_entry = close_values[i]
            continue

        bars_held += 1
        if close_values[i] > max_since_entry:
            max_since_entry = close_values[i]

        atr_i = atr_values[i]
        trailing_hit = (not np.isnan(atr_i)) and (
            close_values[i] < max_since_entry - stop_atr * atr_i
        )
        time_hit = bars_held >= _HOLD_MAX

        if breakdown_sig[i] or trailing_hit or time_hit:
            exits[i] = True
            in_position = False
            bars_held = 0
            max_since_entry = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits