import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),
    "k_drop": (0.5, 3.0, "float"),
    "vol_mult": (1.2, 4.0, "float"),
    "n_tend": (10, 100, "int"),
    "stop_k": (0.5, 3.0, "float"),
}


def indicators(df, atr_n, k_drop, vol_mult, n_tend, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    bar_range = (high - low).replace(0, np.nan)
    ret = close.pct_change()

    close_pos_in_range = (close - low) / bar_range

    vol_median = volume.rolling(100, min_periods=20).median()

    trend_ma = close.rolling(n_tend, min_periods=n_tend).mean()

    is_downbar = (ret < -k_drop * (atr / close.shift(1))) & (close_pos_in_range <= 0.25)
    is_high_vol = volume > vol_mult * vol_median
    downbar_signal = (is_downbar & is_high_vol).astype(float)

    downbar_low = low.where(downbar_signal == 1)
    downbar_close = close.where(downbar_signal == 1)
    downbar_mid = ((high + low) / 2.0).where(downbar_signal == 1)

    out = pd.DataFrame(
        {
            "atr": atr,
            "ret": ret,
            "close_pos_in_range": close_pos_in_range,
            "vol_median": vol_median,
            "trend_ma": trend_ma,
            "downbar_signal": downbar_signal,
            "downbar_low": downbar_low.ffill(),
            "downbar_close": downbar_close.ffill(),
            "downbar_mid": downbar_mid.ffill(),
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_drop, vol_mult, n_tend, stop_k):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ind = indicators(df, atr_n, k_drop, vol_mult, n_tend, stop_k)

    downbar_signal = ind["downbar_signal"]
    downbar_low = ind["downbar_low"]
    downbar_close = ind["downbar_close"]
    downbar_mid = ind["downbar_mid"]
    atr = ind["atr"]
    trend_ma = ind["trend_ma"]

    # La barra de descarga es la anterior a la actual: confirmamos en la barra siguiente.
    prev_downbar_signal = downbar_signal.shift(1)
    prev_downbar_low = downbar_low.shift(1)
    prev_downbar_close = downbar_close.shift(1)
    prev_downbar_mid = downbar_mid.shift(1)

    no_new_low = low >= prev_downbar_low
    close_above = close > prev_downbar_close
    trend_ok = close > trend_ma

    entries = (
        (prev_downbar_signal == 1)
        & no_new_low
        & close_above
        & trend_ok
    ).fillna(False)

    # Referencias activas de la última barra de descarga confirmada (persisten mientras dura la posición)
    active_mid = downbar_mid.where(downbar_signal == 1).ffill()
    active_low = downbar_low.where(downbar_signal == 1).ffill()

    target_hit = close >= active_mid
    stop_hit = close < (active_low - stop_k * atr)

    exits = (target_hit | stop_hit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits