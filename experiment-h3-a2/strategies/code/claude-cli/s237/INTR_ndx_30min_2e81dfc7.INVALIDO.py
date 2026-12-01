import pandas as pd
import numpy as np

PARAM_SPACE = {
    "move_mult": (0.5, 3.0, "float"),   # umbral de desplazamiento en múltiplos de ATR
    "atr_n": (5, 30, "int"),            # ventana del ATR
    "tick_pct": (0.05, 0.40, "float"),  # percentil de volumen de tics considerado "bajo"
    "vol_n": (10, 60, "int"),           # ventana para el percentil de volumen de tics
    "hold_bars": (2, 20, "int"),        # barras máximas de permanencia en la operación
}


def indicators(df, move_mult, atr_n, tick_pct, vol_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    ret = close.pct_change()
    move_ratio = ret.abs() / atr.replace(0.0, np.nan)

    vol_threshold = volume.rolling(vol_n, min_periods=vol_n).quantile(tick_pct)

    # barra de desplazamiento sin participación (grande vs ATR, tics escasos)
    disloc = (move_ratio > move_mult) & (volume < vol_threshold)
    # solo interesa el caso bajista, que es el que se opera en largo
    bearish_disloc = disloc & (ret < 0)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret"] = ret
    out["move_ratio"] = move_ratio
    out["vol_threshold"] = vol_threshold
    out["disloc"] = disloc.astype(float)
    out["bearish_disloc"] = bearish_disloc.astype(float)
    return out


def generate_signals(df, move_mult, atr_n, tick_pct, vol_n, hold_bars):
    ind = indicators(df, move_mult, atr_n, tick_pct, vol_n, hold_bars)
    bearish_disloc = ind["bearish_disloc"].fillna(0.0).astype(bool)

    close = df["close"]
    low = df["low"]
    prev_close = close.shift(1)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    pending_entry = False
    entry_bar = -1
    disloc_low = np.nan
    disloc_prev_close = np.nan

    for i in range(n):
        # ejecutar entrada pendiente en la apertura de esta barra (la siguiente
        # a la barra de dislocación)
        if pending_entry and not in_position:
            entries.iloc[i] = True
            in_position = True
            entry_bar = i
            pending_entry = False

        if in_position and not entries.iloc[i]:
            bars_held = i - entry_bar
            recovered = (
                (not np.isnan(disloc_prev_close)) and close.iloc[i] >= disloc_prev_close
            )
            forced = (not np.isnan(disloc_low)) and close.iloc[i] < disloc_low
            timed_out = bars_held >= hold_bars

            if recovered or forced or timed_out:
                exits.iloc[i] = True
                in_position = False
                disloc_low = np.nan
                disloc_prev_close = np.nan

        # buscar una nueva barra de dislocación solo cuando no hay posición
        # abierta ni una entrada ya pendiente de ejecutarse
        if not in_position and not pending_entry and bearish_disloc.iloc[i]:
            pending_entry = True
            disloc_low = low.iloc[i]
            disloc_prev_close = prev_close.iloc[i]

    return entries, exits