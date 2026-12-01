import numpy as np
import pandas as pd

PARAM_SPACE = {
    "sma_largo": (20, 150, "int"),
    "atr_n": (8, 40, "int"),
    "trend_min": (0.1, 2.5, "float"),
    "pullback_atr": (0.4, 2.5, "float"),
    "trail_atr": (1.0, 4.5, "float"),
}

# Constantes internas (no son parámetros libres: no cambian la forma de la
# tesis, solo fijan ventanas auxiliares para que el espacio de búsqueda
# cumpla el máximo de 5 parámetros).
_LOOKBACK_MAX = 20
_HOLD_MAX = 45


def _atr(df, atr_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_n, min_periods=atr_n).mean()


def indicators(df, sma_largo, atr_n, trend_min, pullback_atr, trail_atr):
    close = df["close"]

    sma = close.rolling(sma_largo, min_periods=sma_largo).mean()
    atr = _atr(df, atr_n)

    # Pendiente/tendencia normalizada por volatilidad.
    trend_strength = (close - sma) / atr

    # Retroceso somero: distancia desde el máximo móvil de cierres (solo
    # información pasada, usando el propio close actual como último dato).
    roll_max_close = close.rolling(_LOOKBACK_MAX, min_periods=_LOOKBACK_MAX).max()
    pullback = roll_max_close - close
    pullback_in_atr = pullback / atr

    close_prev = close.shift(1)
    turned_up = close > close_prev

    out = pd.DataFrame(
        {
            "close": close,
            "sma": sma,
            "atr": atr,
            "trend_strength": trend_strength,
            "roll_max_close": roll_max_close,
            "pullback": pullback,
            "pullback_in_atr": pullback_in_atr,
            "turned_up": turned_up.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_largo, atr_n, trend_min, pullback_atr, trail_atr):
    ind = indicators(df, sma_largo, atr_n, trend_min, pullback_atr, trail_atr)
    close = df["close"]
    atr = ind["atr"]

    valid = ind["sma"].notna() & atr.notna() & ind["roll_max_close"].notna()

    cond_trend = ind["trend_strength"] > trend_min
    cond_pullback = ind["pullback_in_atr"] < pullback_atr
    cond_turn = ind["turned_up"] > 0.5

    entries = valid & cond_trend & cond_pullback & cond_turn
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    close_vals = close.to_numpy(dtype=float)
    atr_vals = atr.to_numpy(dtype=float)
    entries_vals = entries.to_numpy(dtype=bool)

    in_position = False
    entry_idx = -1
    running_max_close = -np.inf

    exits_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            # Actualiza el máximo de cierres desde la entrada (incluida la
            # barra de entrada), usando solo datos hasta la barra actual.
            if close_vals[i] > running_max_close:
                running_max_close = close_vals[i]

            cur_atr = atr_vals[i]
            trailing_stop_hit = (
                not np.isnan(cur_atr)
                and close_vals[i] < (running_max_close - trail_atr * cur_atr)
            )
            held_bars = i - entry_idx
            time_stop_hit = held_bars >= _HOLD_MAX

            if trailing_stop_hit or time_stop_hit:
                exits_vals[i] = True
                in_position = False
                entry_idx = -1
                running_max_close = -np.inf
                continue

        if not in_position and entries_vals[i]:
            in_position = True
            entry_idx = i
            running_max_close = close_vals[i]

    exits = pd.Series(exits_vals, index=df.index)

    return entries, exits