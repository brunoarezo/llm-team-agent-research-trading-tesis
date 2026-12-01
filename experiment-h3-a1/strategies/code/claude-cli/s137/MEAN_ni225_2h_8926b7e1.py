import pandas as pd
import numpy as np

PARAM_SPACE = {
    "gap_n": (2, 12, "int"),
    "atr_n": (7, 30, "int"),
    "exc_thr": (0.5, 3.0, "float"),
    "regime_n": (10, 100, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, gap_n, atr_n, exc_thr, regime_n, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    prev_close_1 = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close_1).abs(),
            (low - prev_close_1).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    prev_close_gap = close.shift(gap_n)
    exc = (close - prev_close_gap) / atr

    sma_regime = close.rolling(regime_n, min_periods=regime_n).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_close_gap": prev_close_gap,
            "exc": exc,
            "sma_regime": sma_regime,
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_n, atr_n, exc_thr, regime_n, stop_atr):
    ind = indicators(df, gap_n, atr_n, exc_thr, regime_n, stop_atr)

    close = df["close"].to_numpy()
    atr = ind["atr"].to_numpy()
    prev_close_gap = ind["prev_close_gap"].to_numpy()
    exc = ind["exc"].to_numpy()
    sma_regime = ind["sma_regime"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    # hold_max se deriva de gap_n (el tramo de exceso reciente) en lugar de
    # exponerse como un sexto parámetro libre: una reversión de fricción de
    # horario debe resolverse en un múltiplo corto de la ventana de exceso.
    hold_max = max(int(gap_n * 4), 8)

    in_position = False
    stop_level = np.nan
    target_level = np.nan
    bars_in_trade = 0

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            c = close[i]
            exit_now = False
            if not np.isnan(target_level) and c >= target_level:
                exit_now = True
            elif not np.isnan(stop_level) and c < stop_level:
                exit_now = True
            elif bars_in_trade >= hold_max:
                exit_now = True

            if exit_now:
                exits[i] = True
                in_position = False
                stop_level = np.nan
                target_level = np.nan
                bars_in_trade = 0
        else:
            valid = (
                not np.isnan(exc[i])
                and not np.isnan(atr[i])
                and not np.isnan(prev_close_gap[i])
                and not np.isnan(sma_regime[i])
            )
            if valid and exc[i] < -exc_thr and close[i] > sma_regime[i]:
                entries[i] = True
                in_position = True
                stop_level = close[i] - stop_atr * atr[i]
                target_level = prev_close_gap[i]
                bars_in_trade = 0

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s