import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_lookback": (10, 60, "int"),
    "rank_pct": (0.75, 0.97, "float"),
    "hold_bars": (3, 20, "int"),
    "stop_atr": (0.5, 3.0, "float"),
}


def indicators(df, vol_lookback, rank_pct, hold_bars, stop_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = (high - low) / close

    # rango percentil sobre las vol_lookback barras cerradas previas (excluye la actual)
    rng_prev = rng.shift(1)
    rank = rng_prev.rolling(vol_lookback, min_periods=vol_lookback).apply(
        lambda x: (x < x[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=True,
    )
    # queremos el rank de la barra actual respecto a las vol_lookback anteriores a ella
    rank_current = rng.rolling(vol_lookback + 1, min_periods=vol_lookback + 1).apply(
        lambda x: (x[:-1] < x[-1]).sum() / (len(x) - 1),
        raw=True,
    )

    close_pos = (close - low) / (high - low).replace(0, np.nan)

    vol_ma_prev = volume.shift(1).rolling(vol_lookback, min_periods=vol_lookback).mean()

    tr = pd.concat(
        [
            high - low,
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.shift(1).rolling(vol_lookback, min_periods=vol_lookback).mean()

    out = pd.DataFrame(
        {
            "rng": rng,
            "rank_current": rank_current,
            "close_pos": close_pos,
            "volume": volume,
            "vol_ma_prev": vol_ma_prev,
            "atr": atr,
            "high": high,
            "low": low,
        },
        index=df.index,
    )
    return out


def generate_signals(df, vol_lookback, rank_pct, hold_bars, stop_atr):
    ind = indicators(df, vol_lookback, rank_pct, hold_bars, stop_atr)

    high = df["high"]
    low = df["low"]
    close = df["close"]

    cond_range = ind["rank_current"] > rank_pct
    cond_close_low = ind["close_pos"] < 0.33
    cond_vol_decay = ind["volume"] < ind["vol_ma_prev"]

    entry_signal = (cond_range & cond_close_low & cond_vol_decay).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    signal_high = np.nan
    stop_level = np.nan

    idx = df.index

    for i in range(n):
        if not in_position:
            if entry_signal.iloc[i] and not np.isnan(ind["atr"].iloc[i]) and not np.isnan(ind["close_pos"].iloc[i]):
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                signal_high = high.iloc[i]
                stop_level = low.iloc[i] - stop_atr * ind["atr"].iloc[i]
        else:
            bars_held = i - entry_idx
            exit_now = False

            if bars_held >= hold_bars:
                exit_now = True
            elif close.iloc[i] > signal_high:
                exit_now = True
            elif close.iloc[i] < stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                signal_high = np.nan
                stop_level = np.nan

    return entries, exits