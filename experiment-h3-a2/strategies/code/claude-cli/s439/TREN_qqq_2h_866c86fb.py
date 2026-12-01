import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 40, "int"),
    "trend_ma": (30, 120, "int"),
    "giveback_atr": (1.0, 3.0, "float"),
    "atr_n": (14, 30, "int"),
}


def indicators(df, donchian_n, trend_ma, giveback_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    donchian_high_close = close.rolling(donchian_n, min_periods=donchian_n).max()
    trend_sma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    new_close_high = close >= donchian_high_close
    above_trend = close > trend_sma

    out = pd.DataFrame(
        {
            "donchian_high_close": donchian_high_close,
            "trend_sma": trend_sma,
            "atr": atr,
            "new_close_high": new_close_high.astype(float),
            "above_trend": above_trend.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, trend_ma, giveback_atr, atr_n):
    close = df["close"]
    high = df["high"]

    ind = indicators(df, donchian_n, trend_ma, giveback_atr, atr_n)
    donchian_high_close = ind["donchian_high_close"]
    trend_sma = ind["trend_sma"]
    atr = ind["atr"]

    new_close_high = close >= donchian_high_close
    above_trend = close > trend_sma
    base_entry_ok = new_close_high & above_trend & donchian_high_close.notna() & trend_sma.notna() & atr.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    running_high_max = np.nan  # max of `high` since entry, for giveback exit
    prev_position_close_high_max = -np.inf  # max of close reached during the previous completed position, for re-entry gating

    close_vals = close.values
    high_vals = high.values
    trend_sma_vals = trend_sma.values
    atr_vals = atr.values
    base_entry_vals = base_entry_ok.values

    for i in range(n):
        if in_position:
            # update running high-water mark (close computed on bar i uses data up to and
            # including bar i, which is fine since this is the signal for bar i's close)
            if high_vals[i] > running_high_max:
                running_high_max = high_vals[i]

            giveback_level = running_high_max - giveback_atr * atr_vals[i] if not np.isnan(atr_vals[i]) else -np.inf
            safety_exit = (not np.isnan(trend_sma_vals[i])) and (close_vals[i] < trend_sma_vals[i])
            giveback_exit = (not np.isnan(giveback_level)) and (close_vals[i] < giveback_level)

            if giveback_exit or safety_exit:
                exits[i] = True
                in_position = False
                # record the max close achieved during this just-closed position for re-entry gating
                prev_position_close_high_max = max(prev_position_close_high_max, running_high_max_close_track)
                running_high_max = np.nan
        else:
            if base_entry_vals[i]:
                # if we were previously stopped out, require a new high above that position's max close
                if prev_position_close_high_max > -np.inf:
                    if close_vals[i] > prev_position_close_high_max:
                        entries[i] = True
                        in_position = True
                        running_high_max = high_vals[i]
                        running_high_max_close_track = close_vals[i]
                else:
                    entries[i] = True
                    in_position = True
                    running_high_max = high_vals[i]
                    running_high_max_close_track = close_vals[i]

        if in_position:
            if 'running_high_max_close_track' not in dir():
                running_high_max_close_track = close_vals[i]
            else:
                running_high_max_close_track = max(running_high_max_close_track, close_vals[i])

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits