import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "caida_atr": (0.5, 3.0, "float"),
    "recuperacion_pct": (0.3, 0.9, "float"),
    "banda_n": (10, 60, "int"),
    "hold_max": (3, 30, "int"),
}


def indicators(df, atr_n, caida_atr, recuperacion_pct, banda_n, hold_max):
    close = df["close"]
    open_ = df["open"]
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
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Retorno de la barra en unidades de volatilidad reciente (ATR)
    bar_return_atr = (close - open_) / atr.replace(0, np.nan)

    # Fracción del rango de la barra recuperada hacia el cierre
    rng = (high - low).replace(0, np.nan)
    recovery_ratio = (close - low) / rng

    # Media y banda inferior de referencia
    ma = close.rolling(banda_n, min_periods=banda_n).mean()
    std = close.rolling(banda_n, min_periods=banda_n).std()
    lower_band = ma - std

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["bar_return_atr"] = bar_return_atr
    out["recovery_ratio"] = recovery_ratio
    out["ma"] = ma
    out["lower_band"] = lower_band
    return out


def generate_signals(df, atr_n, caida_atr, recuperacion_pct, banda_n, hold_max):
    ind = indicators(df, atr_n, caida_atr, recuperacion_pct, banda_n, hold_max)
    close = df["close"]

    # Condiciones evaluadas SOBRE LA BARRA DEL DESPLOME (bar i-1):
    # 1) caída brusca medida en desviaciones de ATR
    cond_caida = ind["bar_return_atr"] < -caida_atr
    # 2) la propia barra del desplome ya cierra recuperando parte de su rango
    cond_recuperacion = ind["recovery_ratio"] > recuperacion_pct
    # 3) el cierre de esa barra queda por debajo de la banda inferior (extremo, no un retroceso normal)
    cond_extremo = close < ind["lower_band"]

    crash_bar = (cond_caida & cond_recuperacion & cond_extremo).fillna(False)

    # La entrada se dispara en la barra SIGUIENTE al desplome (no se compra la mecha):
    # usamos el desplome ya confirmado y cerrado (shift(1)), y se ejecuta al cierre
    # de la barra actual.
    entry_trigger = crash_bar.shift(1).fillna(False)

    # Señal de reversión completada: el cierre actual vuelve a superar la media móvil
    exit_trend = (close > ind["ma"]).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    entry_trigger_vals = entry_trigger.to_numpy()
    exit_trend_vals = exit_trend.to_numpy()

    for i in range(n):
        if not in_position:
            if entry_trigger_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if exit_trend_vals[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False
                bars_held = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits