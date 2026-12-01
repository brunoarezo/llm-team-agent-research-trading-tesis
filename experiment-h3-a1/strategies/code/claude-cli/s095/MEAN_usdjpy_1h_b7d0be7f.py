import numpy as np
import pandas as pd

PARAM_SPACE = {
    "canal_n": (20, 120, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, canal_n, pullback_atr, atr_n, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Canal largo: techo y suelo de las últimas canal_n barras (solo pasado + presente)
    channel_max = high.rolling(canal_n).max()
    channel_min = low.rolling(canal_n).min()

    # Nº de barras transcurridas desde que se marcó el máximo dentro de la ventana
    bars_since_high = high.rolling(canal_n).apply(
        lambda x: len(x) - 1 - np.argmax(x), raw=True
    )

    # ATR clásico (True Range suavizado con media móvil simple)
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

    pullback_depth = channel_max - close
    pullback_threshold = pullback_atr * atr

    out = pd.DataFrame(
        {
            "channel_max": channel_max,
            "channel_min": channel_min,
            "bars_since_high": bars_since_high,
            "atr": atr,
            "pullback_depth": pullback_depth,
            "pullback_threshold": pullback_threshold,
        },
        index=df.index,
    )
    return out


def generate_signals(df, canal_n, pullback_atr, atr_n, hold_max):
    ind = indicators(df, canal_n, pullback_atr, atr_n, hold_max)
    close = df["close"]
    open_ = df["open"]

    # Tendencia alcista: precio por encima del suelo del canal largo
    trend_up = close > ind["channel_min"]

    # El máximo del canal se marcó recientemente (mitad de la ventana del canal)
    recent_new_high = ind["bars_since_high"] <= (canal_n / 2.0)

    # Retroceso suficiente medido en múltiplos de ATR respecto al máximo del canal
    pullback_cond = ind["pullback_depth"] >= ind["pullback_threshold"]

    # Barra de giro ya cerrada y alcista (confirmación)
    bullish_bar = close > open_

    valid = ind["channel_max"].notna() & ind["atr"].notna()

    raw_entry = trend_up & recent_new_high & pullback_cond & bullish_bar & valid

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    raw_entry_vals = raw_entry.values
    channel_max_vals = ind["channel_max"].values
    close_vals = close.values

    in_position = False
    target_level = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            if close_vals[i] > target_level:
                # Recuperación del máximo previo al retroceso
                exits.iat[i] = True
                in_position = False
                target_level = np.nan
                bars_in_trade = 0
            elif bars_in_trade >= hold_max:
                # Tiempo máximo de espera agotado sin recuperación
                exits.iat[i] = True
                in_position = False
                target_level = np.nan
                bars_in_trade = 0
        else:
            if raw_entry_vals[i]:
                entries.iat[i] = True
                in_position = True
                target_level = channel_max_vals[i]
                bars_in_trade = 0

    return entries, exits