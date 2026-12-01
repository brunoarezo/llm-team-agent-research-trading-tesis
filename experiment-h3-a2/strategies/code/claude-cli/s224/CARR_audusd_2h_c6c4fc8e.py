import pandas as pd
import numpy as np

PARAM_SPACE = {
    "slow_ma": (10, 50, "int"),
    "close_pos_max": (0.2, 0.8, "float"),
    "atr_mult": (1.0, 3.0, "float"),
    "session_hour": (0, 23, "int"),
    "hold_bars": (2, 12, "int"),
}


def indicators(df, slow_ma, close_pos_max, atr_mult, session_hour, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma_slow = close.rolling(slow_ma, min_periods=slow_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    atr20 = tr.rolling(20, min_periods=20).mean()

    rng = high - low
    safe_rng = rng.replace(0, np.nan)
    close_pos = (close - low) / safe_rng

    hour = df.index.hour.to_series(index=df.index)
    # distancia circular (en horas) desde el inicio de la barra hasta session_hour
    session_diff = (session_hour - hour) % 24

    out = pd.DataFrame(
        {
            "sma_slow": sma_slow,
            "atr20": atr20,
            "rng": rng,
            "close_pos": close_pos,
            "session_diff": session_diff.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, slow_ma, close_pos_max, atr_mult, session_hour, hold_bars):
    ind = indicators(df, slow_ma, close_pos_max, atr_mult, session_hour, hold_bars)
    close = df["close"]
    n = len(df)

    # la barra "pertenece" a la sesion americana si session_hour cae dentro
    # de su ventana de 2h [hour, hour+2)
    session_ok = ind["session_diff"] < 2
    structure_ok = close > ind["sma_slow"]
    pos_ok = ind["close_pos"] < close_pos_max
    range_ok = ind["rng"] < (atr_mult * ind["atr20"])

    entry_cond = (session_ok & structure_ok & pos_ok & range_ok).fillna(False).to_numpy()
    close_vals = close.to_numpy()
    sma_vals = ind["sma_slow"].to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_i = -1

    for i in range(n):
        exited_now = False
        if in_position:
            bars_held = i - entry_i
            below_ma = not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]
            if bars_held >= hold_bars or below_ma:
                exits_arr[i] = True
                in_position = False
                exited_now = True
        if not in_position and not exited_now:
            if entry_cond[i]:
                entries_arr[i] = True
                in_position = True
                entry_i = i

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits