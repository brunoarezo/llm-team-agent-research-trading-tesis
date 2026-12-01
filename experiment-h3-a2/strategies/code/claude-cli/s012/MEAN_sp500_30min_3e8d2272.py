import pandas as pd
import numpy as np

PARAM_SPACE = {
    "d": (0.5, 2.5, "float"),
    "atr_period": (10, 30, "int"),
    "regime_period": (200, 600, "int"),
    "vol_period": (50, 200, "int"),
    "stop_atr_mult": (1.0, 2.5, "float"),
}


def indicators(df, d, atr_period, regime_period, vol_period, stop_atr_mult):
    minute_of_day = df.index.hour * 60 + df.index.minute
    session_mask = pd.Series(
        (minute_of_day >= 13 * 60 + 30) & (minute_of_day < 20 * 60),
        index=df.index,
    )

    day_id = df.index.normalize()
    high_masked = df["high"].where(session_mask)
    session_high = high_masked.groupby(day_id).cummax()

    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()
    atr_pct = (atr / df["close"]) * 100.0

    drawdown_pct = (df["close"] - session_high) / session_high * 100.0
    d_norm = drawdown_pct / atr_pct.replace(0, np.nan)

    regime_ma = df["close"].rolling(regime_period, min_periods=regime_period).mean()
    vol_median = df["volume"].rolling(vol_period, min_periods=vol_period).median()

    out = pd.DataFrame(index=df.index)
    out["minute_of_day"] = minute_of_day
    out["session_mask"] = session_mask
    out["session_high"] = session_high
    out["atr"] = atr
    out["atr_pct"] = atr_pct
    out["drawdown_pct"] = drawdown_pct
    out["d_norm"] = d_norm
    out["regime_ma"] = regime_ma
    out["vol_median"] = vol_median
    return out


def generate_signals(df, d, atr_period, regime_period, vol_period, stop_atr_mult):
    ind = indicators(df, d, atr_period, regime_period, vol_period, stop_atr_mult)

    entries = (
        (ind["d_norm"] < -d)
        & ind["session_mask"]
        & (df["close"] > ind["regime_ma"])
        & (df["volume"] > ind["vol_median"])
        & ind["session_high"].notna()
        & ind["d_norm"].notna()
        & ind["regime_ma"].notna()
        & ind["vol_median"].notna()
    )
    entries = entries.fillna(False)

    entry_price = df["close"].where(entries).ffill()
    entry_session_high = ind["session_high"].where(entries).ffill()
    entry_atr = ind["atr"].where(entries).ffill()

    target_level = (entry_price + entry_session_high) / 2.0
    stop_level = entry_price - stop_atr_mult * entry_atr

    exit_target = df["close"] >= target_level
    exit_stop = df["close"] <= stop_level
    exit_time = ind["minute_of_day"] == (19 * 60 + 30)

    exits = (exit_target | exit_stop | exit_time) & entry_price.notna()
    exits = exits.fillna(False)

    return entries, exits