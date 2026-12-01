import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_rapida": (10, 40, "int"),
    "ma_lenta": (60, 150, "int"),
    "rsi_n": (7, 21, "int"),
    "rsi_umbral": (35.0, 50.0, "float"),
    "hold_max": (10, 40, "int"),
}


def _rsi(close, n):
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / n, min_periods=n, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    rsi = rsi.where(avg_loss != 0.0, 100.0)
    return rsi


def indicators(df, ma_rapida, ma_lenta, rsi_n, rsi_umbral, hold_max):
    close = df["close"]
    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta).mean()
    rsi = _rsi(close, rsi_n)

    uptrend = (close > sma_lenta) & (sma_rapida > sma_lenta)
    rsi_below = rsi < rsi_umbral
    rsi_above_prev3 = (
        (rsi.shift(1) >= rsi_umbral)
        | (rsi.shift(2) >= rsi_umbral)
        | (rsi.shift(3) >= rsi_umbral)
    )
    pullback_trigger = rsi_below & rsi_above_prev3

    out = pd.DataFrame(index=df.index)
    out["sma_rapida"] = sma_rapida
    out["sma_lenta"] = sma_lenta
    out["rsi"] = rsi
    out["uptrend"] = uptrend.astype(float)
    out["pullback_trigger"] = pullback_trigger.astype(float)
    return out


def generate_signals(df, ma_rapida, ma_lenta, rsi_n, rsi_umbral, hold_max):
    close = df["close"]
    sma_rapida = close.rolling(ma_rapida).mean()
    sma_lenta = close.rolling(ma_lenta).mean()
    rsi = _rsi(close, rsi_n)

    uptrend = (close > sma_lenta) & (sma_rapida > sma_lenta)
    rsi_below = rsi < rsi_umbral
    rsi_above_prev3 = (
        (rsi.shift(1) >= rsi_umbral)
        | (rsi.shift(2) >= rsi_umbral)
        | (rsi.shift(3) >= rsi_umbral)
    )
    pullback_trigger = rsi_below & rsi_above_prev3

    entries = uptrend & pullback_trigger
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    close_vals = close.values
    sma_lenta_vals = sma_lenta.values
    rsi_vals = rsi.values
    entries_vals = entries.values

    for i in range(n):
        if in_position:
            bars_held += 1
            rsi_exit = (not np.isnan(rsi_vals[i])) and rsi_vals[i] > 55.0
            trend_exit = (not np.isnan(sma_lenta_vals[i])) and close_vals[i] < sma_lenta_vals[i]
            time_exit = bars_held >= hold_max
            if rsi_exit or trend_exit or time_exit:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            if entries_vals[i]:
                in_position = True
                bars_held = 0

    entries = entries & (~exits)

    return entries, exits