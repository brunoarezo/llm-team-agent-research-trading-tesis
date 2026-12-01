import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_tendencia": (20, 120, "int"),
    "retroceso_max": (0.5, 3.0, "float"),
    "salida_atr": (1.0, 4.0, "float"),
    "hold_max": (20, 300, "int"),
}


def _atr(df, n=14):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def indicators(df, n_tendencia, retroceso_max, salida_atr, hold_max):
    close = df["close"]

    sma = close.rolling(n_tendencia, min_periods=n_tendencia).mean()
    atr14 = _atr(df, 14)

    rolling_max = close.rolling(n_tendencia, min_periods=n_tendencia).max()
    drawdown_from_max = rolling_max - close
    drawdown_atr = drawdown_from_max / atr14

    ret = close.pct_change()
    vol20 = ret.rolling(20, min_periods=20).std()
    vol20_median100 = vol20.rolling(100, min_periods=100).median()

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["atr14"] = atr14
    out["rolling_max"] = rolling_max
    out["drawdown_atr"] = drawdown_atr
    out["vol20"] = vol20
    out["vol20_median100"] = vol20_median100
    out["above_sma"] = (close > sma).astype(float)
    out["vol_contracted"] = (vol20 < vol20_median100).astype(float)
    return out


def generate_signals(df, n_tendencia, retroceso_max, salida_atr, hold_max):
    close = df["close"]
    ind = indicators(df, n_tendencia, retroceso_max, salida_atr, hold_max)

    sma = ind["sma"]
    atr14 = ind["atr14"]
    drawdown_atr = ind["drawdown_atr"]
    vol20 = ind["vol20"]
    vol20_median100 = ind["vol20_median100"]

    cond_tendencia = close > sma
    cond_retroceso = drawdown_atr < retroceso_max
    cond_vol = vol20 < vol20_median100

    valid = sma.notna() & atr14.notna() & drawdown_atr.notna() & vol20.notna() & vol20_median100.notna()

    raw_entry = cond_tendencia & cond_retroceso & cond_vol & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy()
    sma_vals = sma.to_numpy()
    atr_vals = atr14.to_numpy()
    raw_entry_vals = raw_entry.to_numpy()

    in_position = False
    bars_held = 0
    trade_max_close = -np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            if close_vals[i] > trade_max_close:
                trade_max_close = close_vals[i]

            exit_trend = (not np.isnan(sma_vals[i])) and close_vals[i] < sma_vals[i]
            exit_drawdown = False
            if not np.isnan(atr_vals[i]) and atr_vals[i] > 0:
                exit_drawdown = (trade_max_close - close_vals[i]) > salida_atr * atr_vals[i]
            exit_hold = bars_held >= hold_max

            if exit_trend or exit_drawdown or exit_hold:
                exits[i] = True
                in_position = False
                bars_held = 0
                trade_max_close = -np.inf
        else:
            if raw_entry_vals[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                trade_max_close = close_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits