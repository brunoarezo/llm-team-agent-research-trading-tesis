import numpy as np
import pandas as pd

PARAM_SPACE = {
    "trend_len": (20, 150, "int"),
    "pullback_len": (2, 15, "int"),
    "dip_atr_max": (0.5, 3.5, "float"),
    "stop_atr": (1.0, 4.0, "float"),
    "time_stop": (5, 40, "int"),
}


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14).mean()


def indicators(df, trend_len, pullback_len, dip_atr_max, stop_atr, time_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    sma = close.rolling(trend_len).mean()
    slope_lag = max(trend_len // 4, 1)
    sma_ref = sma.shift(slope_lag)

    # Máximo de tendencia y mínimo de retroceso medidos SOLO con barras previas
    # (shift(1) antes del rolling evita cualquier fuga de información futura).
    recent_high = high.shift(1).rolling(trend_len).max()
    pullback_low = low.shift(1).rolling(pullback_len).min()

    atr = _atr14(df)
    dip_size = recent_high - pullback_low
    dip_atr_ratio = dip_size / atr

    prev_high = high.shift(1)
    midpoint = (high + low) / 2.0

    out = pd.DataFrame(
        {
            "sma": sma,
            "sma_ref": sma_ref,
            "recent_high": recent_high,
            "pullback_low": pullback_low,
            "atr": atr,
            "dip_size": dip_size,
            "dip_atr_ratio": dip_atr_ratio,
            "prev_high": prev_high,
            "midpoint": midpoint,
        },
        index=df.index,
    )
    return out


def generate_signals(df, trend_len, pullback_len, dip_atr_max, stop_atr, time_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, trend_len, pullback_len, dip_atr_max, stop_atr, time_stop)

    trend_up = close > ind["sma"]
    slope_up = ind["sma"] > ind["sma_ref"]
    uptrend = trend_up & slope_up

    pullback_happened = ind["pullback_low"] < ind["recent_high"]
    shallow = ind["dip_atr_ratio"] <= dip_atr_max

    trigger = (close > ind["prev_high"]) & (close > ind["midpoint"])

    entries = (uptrend & pullback_happened & shallow & trigger).fillna(False)

    n = len(df)
    pos_idx = np.arange(n)

    entry_marker = pd.Series(np.where(entries.values, pos_idx, np.nan), index=df.index)
    last_entry_pos = entry_marker.ffill()

    entry_low = low.where(entries).ffill()
    entry_atr = ind["atr"].where(entries).ffill()

    has_entry = last_entry_pos.notna()
    bars_since_entry = pd.Series(pos_idx, index=df.index) - last_entry_pos

    target_exit = (close > ind["recent_high"]) & has_entry
    stop_exit = (close < (entry_low - stop_atr * entry_atr)) & has_entry
    time_exit = (bars_since_entry >= time_stop) & has_entry

    exits = (target_exit | stop_exit | time_exit).fillna(False)

    return entries, exits