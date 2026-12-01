import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sma_n": (20, 100, "int"),
    "lookback_n": (5, 40, "int"),
    "pullback_atr": (0.5, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_bars": (1, 12, "int"),
}

# Hora UTC aproximada de la barra 4h que contiene el rollover diario de Nueva
# York (cierre de sesión NY ~17:00 hora local -> ventana ~20:00-24:00 UTC).
# Es una constante estructural del mercado, no un parámetro libre de la estrategia.
_ROLLOVER_HOUR_UTC = 20


def indicators(df, sma_n, lookback_n, pullback_atr, atr_n, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(window=sma_n, min_periods=sma_n).mean()

    rolling_max = close.rolling(window=lookback_n, min_periods=lookback_n).max()
    pullback = rolling_max - close

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    pullback_threshold = pullback_atr * atr
    is_rollover_bar = pd.Series(
        df.index.hour == _ROLLOVER_HOUR_UTC, index=df.index
    )

    out = pd.DataFrame(
        {
            "close": close,
            "sma": sma,
            "rolling_max": rolling_max,
            "pullback": pullback,
            "atr": atr,
            "pullback_threshold": pullback_threshold,
            "is_rollover_bar": is_rollover_bar,
        },
        index=df.index,
    )
    return out


def generate_signals(df, sma_n, lookback_n, pullback_atr, atr_n, hold_bars):
    ind = indicators(df, sma_n, lookback_n, pullback_atr, atr_n, hold_bars)

    structure_up = (ind["close"] > ind["sma"]).fillna(False)
    structure_broken = (ind["close"] < ind["sma"]).fillna(False)
    shallow_pullback = (ind["pullback"] < ind["pullback_threshold"]).fillna(False)
    is_rollover = ind["is_rollover_bar"].fillna(False)

    entries = is_rollover & structure_up & shallow_pullback

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    broken_arr = structure_broken.to_numpy()

    for i in entry_positions:
        time_exit = min(i + hold_bars, n - 1)
        exit_pos = time_exit
        # salida anticipada: primera barra tras la entrada donde se rompe la
        # estructura que sostiene el devengo, dentro de la ventana de hold_bars
        for j in range(i + 1, time_exit + 1):
            if broken_arr[j]:
                exit_pos = j
                break
        exits.iloc[exit_pos] = True

    entries = entries.fillna(False)
    exits = exits.fillna(False)
    return entries, exits