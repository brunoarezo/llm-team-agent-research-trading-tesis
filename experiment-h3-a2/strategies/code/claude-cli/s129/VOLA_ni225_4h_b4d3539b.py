import pandas as pd
import numpy as np

PARAM_SPACE = {
    "vol_n": (5, 30, "int"),
    "compress_pct": (10.0, 40.0, "float"),
    "persist_bars": (2, 15, "int"),
    "stop_atr": (1.0, 4.0, "float"),
    "max_hold": (10, 60, "int"),
}


def _realized_vol(df, vol_n):
    log_ret = np.log(df["close"] / df["close"].shift(1))
    return log_ret.rolling(vol_n).std()


def indicators(df, vol_n, compress_pct, persist_bars, stop_atr, max_hold):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rvol = _realized_vol(df, vol_n)

    # percentil de la vol realizada actual dentro de las ultimas 250 barras
    # (usa solo datos ya conocidos hasta la barra actual)
    rvol_pct_rank = rvol.rolling(250).apply(
        lambda x: (x[-1] > x).sum() / (len(x) - 1) * 100.0 if len(x) > 1 else np.nan,
        raw=True,
    )

    rvol_median_250 = rvol.rolling(250).median()

    ma_vol_n = close.rolling(vol_n).mean()

    is_compressed = rvol_pct_rank <= compress_pct
    compress_streak = is_compressed.astype(int).groupby(
        (~is_compressed).cumsum()
    ).cumsum()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14).mean()

    out = pd.DataFrame(index=df.index)
    out["rvol"] = rvol
    out["rvol_pct_rank"] = rvol_pct_rank
    out["rvol_median_250"] = rvol_median_250
    out["ma_vol_n"] = ma_vol_n
    out["compress_streak"] = compress_streak
    out["atr14"] = atr14
    return out


def generate_signals(df, vol_n, compress_pct, persist_bars, stop_atr, max_hold):
    close = df["close"]
    ind = indicators(df, vol_n, compress_pct, persist_bars, stop_atr, max_hold)

    rvol = ind["rvol"]
    rvol_median_250 = ind["rvol_median_250"]
    ma_vol_n = ind["ma_vol_n"]
    compress_streak = ind["compress_streak"]
    atr14 = ind["atr14"]

    valid = rvol.notna() & rvol_median_250.notna() & ma_vol_n.notna() & atr14.notna()

    entry_condition = (
        (compress_streak >= persist_bars)
        & (close > ma_vol_n)
        & valid
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = np.nan
    stop_price = np.nan
    bars_in_trade = 0

    close_vals = close.values
    rvol_vals = rvol.values
    rvol_median_vals = rvol_median_250.values
    atr_vals = atr14.values
    entry_cond_vals = entry_condition.values

    for i in range(len(df)):
        if in_position:
            bars_in_trade += 1
            vol_expanded = (
                not np.isnan(rvol_vals[i])
                and not np.isnan(rvol_median_vals[i])
                and rvol_vals[i] >= rvol_median_vals[i]
            )
            hit_stop = close_vals[i] <= stop_price
            time_out = bars_in_trade >= max_hold

            if vol_expanded or hit_stop or time_out:
                exits.iloc[i] = True
                in_position = False
                entry_price = np.nan
                stop_price = np.nan
                bars_in_trade = 0
        else:
            if entry_cond_vals[i] and not np.isnan(atr_vals[i]):
                entries.iloc[i] = True
                in_position = True
                entry_price = close_vals[i]
                stop_price = entry_price - stop_atr * atr_vals[i]
                bars_in_trade = 0

    return entries, exits