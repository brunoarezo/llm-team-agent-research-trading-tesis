import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_down": (2, 8, "int"),
    "trend_n": (50, 300, "int"),
    "atr_n": (7, 30, "int"),
    "k": (0.3, 3.0, "float"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, n_down, trend_n, atr_n, k, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Media de largo plazo para el filtro de estructura alcista
    trend_ma = close.rolling(trend_n, min_periods=trend_n).mean()

    # ATR clásico (Wilder simplificado con media móvil simple)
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

    # Racha de cierres consecutivamente bajistas (close < close previo)
    down_bar = (close < prev_close).astype(int)
    # Reinicia el contador cada vez que down_bar es 0
    grp = (down_bar == 0).cumsum()
    down_streak = down_bar.groupby(grp).cumsum()

    # Retorno acumulado de los últimos n_down cierres (close actual vs close hace n_down barras)
    close_n_ago = close.shift(n_down)
    cum_return_n = (close - close_n_ago) / close_n_ago

    out = pd.DataFrame(index=df.index)
    out["trend_ma"] = trend_ma
    out["atr"] = atr
    out["down_streak"] = down_streak
    out["cum_return_n"] = cum_return_n
    out["threshold"] = -k * (atr / close)
    return out


def generate_signals(df, n_down, trend_n, atr_n, k, hold_max):
    close = df["close"]
    ind = indicators(df, n_down, trend_n, atr_n, k, hold_max)

    trend_ma = ind["trend_ma"]
    down_streak = ind["down_streak"]
    cum_return_n = ind["cum_return_n"]
    threshold = ind["threshold"]

    valid = trend_ma.notna() & cum_return_n.notna() & threshold.notna()

    # Condición de entrada: racha de al menos n_down cierres bajistas,
    # estructura alcista de largo plazo intacta, y amplitud real del movimiento
    raw_entry = (
        (down_streak >= n_down)
        & (close > trend_ma)
        & (cum_return_n < threshold)
        & valid
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_in_pos = 0
    up_streak_in_pos = 0
    entry_ref_close = np.nan  # close previo al inicio de la secuencia bajista
    prev_close_val = np.nan
    close_vals = close.values
    raw_entry_vals = raw_entry.values
    down_streak_vals = down_streak.values

    for i in range(n):
        c = close_vals[i]

        if in_position:
            bars_in_pos += 1
            if c > prev_close_val:
                up_streak_in_pos += 1
            else:
                up_streak_in_pos = 0

            exit_cond = (
                (up_streak_in_pos >= 2)
                or (not np.isnan(entry_ref_close) and c > entry_ref_close)
                or (bars_in_pos >= hold_max)
            )
            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                bars_in_pos = 0
                up_streak_in_pos = 0
                entry_ref_close = np.nan
        else:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_pos = 0
                up_streak_in_pos = 0
                # close previo al inicio de la racha bajista: retrocedemos
                # down_streak barras desde la actual para hallar el cierre
                # anterior al comienzo de la secuencia
                streak_len = int(down_streak_vals[i])
                start_idx = i - streak_len
                if start_idx >= 0:
                    entry_ref_close = close_vals[start_idx]
                else:
                    entry_ref_close = np.nan

        prev_close_val = c

    return entries, exits