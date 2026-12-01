import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_down": (2, 6, "int"),
    "regime_n": (30, 150, "int"),
    "atr_n": (10, 40, "int"),
    "atr_mult": (0.3, 2.5, "float"),
    "hold_bars": (2, 15, "int"),
}


def indicators(df, n_down, regime_n, atr_n, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Régimen de largo plazo: media móvil simple sobre cierres pasados
    regime_ma = close.rolling(regime_n, min_periods=regime_n).mean()

    # Secuencia de cierres bajistas consecutivos (contando barras ya cerradas)
    is_down = (close < prev_close).astype(int)
    # racha de bajadas consecutivas terminando en la barra actual
    down_streak = is_down.groupby((is_down != is_down.shift(1)).cumsum()).cumsum()
    down_streak = down_streak.where(is_down == 1, 0)

    # ATR de atr_n barras (True Range clásico, usando datos ya cerrados)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.rolling(atr_n, min_periods=atr_n).mean()

    # Retroceso acumulado de la secuencia bajista: close de hace n_down barras
    # menos el close actual (usa solo información ya disponible)
    close_n_ago = close.shift(n_down)
    drawdown = close_n_ago - close

    out = pd.DataFrame(index=df.index)
    out["regime_ma"] = regime_ma
    out["down_streak"] = down_streak
    out["atr"] = atr
    out["drawdown"] = drawdown
    out["drawdown_atr_ratio"] = drawdown / atr
    out["above_regime"] = (close > regime_ma).astype(int)
    return out


def generate_signals(df, n_down, regime_n, atr_n, atr_mult, hold_bars):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, n_down, regime_n, atr_n, atr_mult, hold_bars)

    valid = ind["regime_ma"].notna() & ind["atr"].notna() & ind["drawdown"].notna()

    seq_complete = ind["down_streak"] >= n_down
    regime_ok = close > ind["regime_ma"]
    magnitude_ok = ind["drawdown"] > (atr_mult * ind["atr"])

    entries = (seq_complete & regime_ok & magnitude_ok & valid).fillna(False)

    # Salida: cierre por encima del máximo de la barra de entrada,
    # o transcurridas hold_bars barras desde la entrada.
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_high = np.nan
    bars_since_entry = None
    in_position = False

    entries_arr = entries.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    exits_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            if close_arr[i] > entry_high or bars_since_entry >= hold_bars:
                exits_arr[i] = True
                in_position = False
                entry_high = np.nan
                bars_since_entry = None

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_high = high_arr[i]
            bars_since_entry = 0
            # si la propia barra de entrada ya cierra por encima de su máximo
            # (no puede pasar, close <= high siempre), se maneja igual en la
            # siguiente iteración de forma natural.

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits