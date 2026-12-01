import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "trend_ma": (20, 150, "int"),
    "mom_n": (8, 60, "int"),
    "vol_n": (10, 60, "int"),
    "vol_q": (0.2, 0.7, "float"),
    "cuarentena": (2, 24, "int"),
}


def indicators(df, trend_ma, mom_n, vol_n, vol_q, cuarentena):
    close = df["close"]

    sma_trend = close.rolling(trend_ma, min_periods=trend_ma).mean()

    mom_ret = close.pct_change(mom_n)

    ret = close.pct_change()
    realized_vol = ret.rolling(vol_n, min_periods=vol_n).std()

    vol_quantile = realized_vol.rolling(500, min_periods=vol_n).quantile(vol_q)

    out = pd.DataFrame(index=df.index)
    out["sma_trend"] = sma_trend
    out["mom_ret"] = mom_ret
    out["realized_vol"] = realized_vol
    out["vol_quantile"] = vol_quantile
    out["above_trend"] = close > sma_trend
    out["vol_low_regime"] = realized_vol < vol_quantile
    return out


def generate_signals(df, trend_ma, mom_n, vol_n, vol_q, cuarentena):
    close = df["close"]
    high = df["high"]
    n = len(df)

    ind = indicators(df, trend_ma, mom_n, vol_n, vol_q, cuarentena)
    sma_trend = ind["sma_trend"]
    mom_ret = ind["mom_ret"]
    realized_vol = ind["realized_vol"]
    vol_quantile = ind["vol_quantile"]

    close_vals = close.to_numpy()
    high_vals = high.to_numpy()
    sma_vals = sma_trend.to_numpy()
    mom_vals = mom_ret.to_numpy()
    vol_vals = realized_vol.to_numpy()
    volq_vals = vol_quantile.to_numpy()

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_quarantine_exit = None
    entry_high_watermark = np.nan

    for i in range(n):
        if np.isnan(sma_vals[i]) or np.isnan(mom_vals[i]) or np.isnan(vol_vals[i]) or np.isnan(volq_vals[i]):
            # cannot evaluate conditions; if in position, still track exits using available data
            if in_position:
                if np.isnan(high_vals[i]):
                    pass
                else:
                    if high_vals[i] > entry_high_watermark or np.isnan(entry_high_watermark):
                        entry_high_watermark = high_vals[i]
                exit_now = False
                if not np.isnan(sma_vals[i]) and close_vals[i] < sma_vals[i]:
                    exit_now = True
                if exit_now:
                    exits[i] = True
                    in_position = False
                    bars_since_quarantine_exit = 0
            else:
                if bars_since_quarantine_exit is not None:
                    bars_since_quarantine_exit += 1
            continue

        if in_position:
            if high_vals[i] > entry_high_watermark:
                entry_high_watermark = high_vals[i]

            drawback_price = realized_vol.iloc[i] * close_vals[i] * 1.5 if not math.isnan(vol_vals[i]) else np.nan
            retraced_exit = False
            if not np.isnan(drawback_price):
                if (entry_high_watermark - close_vals[i]) > drawback_price:
                    retraced_exit = True

            trend_exit = close_vals[i] < sma_vals[i]

            if retraced_exit or trend_exit:
                exits[i] = True
                in_position = False
                bars_since_quarantine_exit = 0
                entry_high_watermark = np.nan
                continue
        else:
            if bars_since_quarantine_exit is not None:
                bars_since_quarantine_exit += 1

            quarantine_ok = (bars_since_quarantine_exit is None) or (bars_since_quarantine_exit >= cuarentena)

            above_trend = close_vals[i] > sma_vals[i]
            positive_mom = mom_vals[i] > 0
            low_vol_regime = vol_vals[i] < volq_vals[i]

            if above_trend and positive_mom and low_vol_regime and quarantine_ok:
                entries[i] = True
                in_position = True
                entry_high_watermark = high_vals[i]

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s