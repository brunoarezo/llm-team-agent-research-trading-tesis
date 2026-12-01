import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_atr": (10, 50, "int"),        # ventana del ATR usado como referencia de volatilidad
    "k_atr": (1.2, 4.0, "float"),    # múltiplo del ATR que define un rango "de choque"
    "lower_third": (0.15, 0.50, "float"),  # fracción superior del rango que debe ocupar el cierre para considerarse "bajista"
    "hold_bars": (5, 60, "int"),     # barras máximas en la posición antes de salir por tiempo
}


def indicators(df, n_atr, k_atr, lower_third, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    prev_close = close.shift(1)

    range_hl = (high - low)
    true_range = pd.concat(
        [
            range_hl,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    # ATR calculado con las n_atr barras PREVIAS (shift 1) para que la propia
    # barra de choque no infle su propio umbral de referencia.
    atr = true_range.rolling(n_atr, min_periods=n_atr).mean().shift(1)

    range_safe = range_hl.where(range_hl > 0)
    close_position = ((close - low) / range_safe).clip(lower=0.0, upper=1.0)

    bar_return = (close / open_) - 1.0

    range_atr_ratio = true_range / atr

    out = pd.DataFrame(
        {
            "true_range": true_range,
            "atr": atr,
            "range_atr_ratio": range_atr_ratio,
            "close_position": close_position,
            "bar_return": bar_return,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr, k_atr, lower_third, hold_bars):
    ind = indicators(df, n_atr, k_atr, lower_third, hold_bars)

    true_range = ind["true_range"]
    atr = ind["atr"]
    close_position = ind["close_position"]
    bar_return = ind["bar_return"]

    shock = (
        (true_range > (k_atr * atr))
        & (close_position <= lower_third)
        & (bar_return < 0.0)
    )
    shock = shock.fillna(False).astype(bool)

    n = len(df)
    shock_arr = shock.to_numpy()
    high_arr = df["high"].to_numpy()
    close_arr = df["close"].to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    shock_high = np.nan
    bars_in_pos = 0

    for t in range(1, n):
        # Gestión de una posición ya abierta: revisar salida en la barra actual.
        if in_position:
            bars_in_pos += 1
            if (close_arr[t] > shock_high) or (bars_in_pos >= hold_bars):
                exits[t] = True
                in_position = False

        # Entrada en la apertura de la barra siguiente al choque detectado
        # en la barra ya cerrada (t-1).
        if (not in_position) and shock_arr[t - 1]:
            entries[t] = True
            in_position = True
            shock_high = high_arr[t - 1]
            bars_in_pos = 0

    entries = pd.Series(entries, index=df.index, dtype=bool)
    exits = pd.Series(exits, index=df.index, dtype=bool)

    return entries, exits