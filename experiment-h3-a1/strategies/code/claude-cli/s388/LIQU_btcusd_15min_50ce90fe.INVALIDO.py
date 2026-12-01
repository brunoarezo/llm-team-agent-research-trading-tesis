import pandas as pd
import numpy as np

PARAM_SPACE = {
    "mult_mecha": (1.0, 3.5, "float"),
    "pos_cierre": (0.5, 0.95, "float"),
    "mult_vol": (1.2, 4.0, "float"),
    "atr_period": (7, 28, "int"),
    "ma_period": (50, 150, "int"),
}


def indicators(df, mult_mecha, pos_cierre, mult_vol, atr_period, ma_period):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(atr_period, min_periods=atr_period).mean()

    lower_wick = np.minimum(open_, close) - low
    rango = (high - low).replace(0, np.nan)
    pos_en_rango = (close - low) / rango

    vol_ma = volume.rolling(96, min_periods=96).mean()
    close_ma = close.rolling(ma_period, min_periods=ma_period).mean()

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["lower_wick"] = lower_wick
    out["lower_wick_ratio"] = lower_wick / atr
    out["pos_en_rango"] = pos_en_rango
    out["vol_ma96"] = vol_ma
    out["vol_ratio"] = volume / vol_ma
    out["close_ma"] = close_ma
    out["bar_high"] = high

    return out


def generate_signals(df, mult_mecha, pos_cierre, mult_vol, atr_period, ma_period):
    ind = indicators(df, mult_mecha, pos_cierre, mult_vol, atr_period, ma_period)

    cond_mecha = ind["lower_wick"] >= (mult_mecha * ind["atr"])
    cond_cierre = ind["pos_en_rango"] >= pos_cierre
    cond_vol = ind["vol_ratio"] >= mult_vol
    cond_descuento = df["close"] < ind["close_ma"]

    valid = ind["atr"].notna() & ind["vol_ma96"].notna() & ind["close_ma"].notna() & df["high"].gt(df["low"])

    entries = cond_mecha & cond_cierre & cond_vol & cond_descuento & valid
    entries = entries.fillna(False)

    bar_high_at_entry = ind["bar_high"].where(entries).ffill()
    exits = (df["close"] > bar_high_at_entry) & bar_high_at_entry.notna()
    exits = exits.fillna(False)

    return entries, exits