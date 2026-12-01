import pandas as pd
import numpy as np

PARAM_SPACE = {
    "squeeze_win": (8, 40, "int"),
    "squeeze_pct": (10, 50, "float"),
    "range_win": (8, 45, "int"),
    "trend_len": (80, 320, "int"),
    "trail_atr": (1.0, 3.5, "float"),
}

ATR_WIN = 14
MAX_HOLD = 20


def indicators(df, squeeze_win, squeeze_pct, range_win, trend_len, trail_atr):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # Amplitud de rango de las ultimas squeeze_win barras (incluye la actual)
    roll_high = high.rolling(squeeze_win).max()
    roll_low = low.rolling(squeeze_win).min()
    range_amp = (roll_high - roll_low) / close

    # Percentil historico de esa amplitud, usando solo datos pasados (incluida la actual)
    squeeze_rank = range_amp.rolling(500, min_periods=squeeze_win).apply(
        lambda x: (x <= x.iloc[-1]).mean() * 100.0, raw=False
    )

    # Nivel de ruptura: maximo de los highs de las range_win barras PREVIAS (excluye actual)
    breakout_level = high.shift(1).rolling(range_win).max()

    # Tendencia
    sma_trend = close.rolling(trend_len).mean()

    # ATR
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_WIN).mean()

    out = pd.DataFrame(index=df.index)
    out["range_amp"] = range_amp
    out["squeeze_rank"] = squeeze_rank
    out["breakout_level"] = breakout_level
    out["sma_trend"] = sma_trend
    out["atr"] = atr
    return out


def generate_signals(df, squeeze_win, squeeze_pct, range_win, trend_len, trail_atr):
    close = df["close"]
    ind = indicators(df, squeeze_win, squeeze_pct, range_win, trend_len, trail_atr)

    squeeze_rank = ind["squeeze_rank"]
    breakout_level = ind["breakout_level"]
    sma_trend = ind["sma_trend"]
    atr = ind["atr"]

    valid = squeeze_rank.notna() & breakout_level.notna() & sma_trend.notna() & atr.notna()

    was_compressed = squeeze_rank.shift(1) <= squeeze_pct
    broke_out = close > breakout_level
    above_trend = close > sma_trend

    entries_raw = valid & was_compressed & broke_out & above_trend
    entries_raw = entries_raw.fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_vals = close.to_numpy(dtype=float)
    atr_vals = atr.to_numpy(dtype=float)
    breakout_vals = breakout_level.to_numpy(dtype=float)
    entries_raw_vals = entries_raw.to_numpy()

    in_position = False
    entry_idx = -1
    entry_breakout_level = np.nan
    highest_close = -np.inf

    for i in range(n):
        if not in_position:
            if entries_raw_vals[i]:
                in_position = True
                entries[i] = True
                entry_idx = i
                entry_breakout_level = breakout_vals[i]
                highest_close = close_vals[i]
        else:
            highest_close = max(highest_close, close_vals[i])

            trail_stop_hit = False
            if not np.isnan(atr_vals[i]):
                trail_level = highest_close - trail_atr * atr_vals[i]
                trail_stop_hit = close_vals[i] < trail_level

            false_breakout = (
                not np.isnan(entry_breakout_level)
                and close_vals[i] < entry_breakout_level
            )

            held = i - entry_idx
            max_hold_hit = held >= MAX_HOLD

            if trail_stop_hit or false_breakout or max_hold_hit:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_breakout_level = np.nan
                highest_close = -np.inf

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits