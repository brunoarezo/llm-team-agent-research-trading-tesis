import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (1, 5, "int"),            # barras de retorno / recuperacion (idea: k~2)
    "x": (1.0, 3.5, "float"),      # umbral de retorno normalizado por ATR (idea: x~2.0)
    "v": (1.0, 3.0, "float"),      # umbral de volumen relativo (idea: v~1.8)
    "max_bars": (5, 25, "int"),    # limite temporal de la operacion (idea: ~12)
    "atr_mult": (0.5, 2.5, "float"),  # stop en multiplos de ATR (idea: ~1.5)
}

_ATR_PERIOD = 20
_VOL_MA_PERIOD = 50
_TREND_MA_PERIOD = 200


def indicators(df, k, x, v, max_bars, atr_mult):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_PERIOD, min_periods=_ATR_PERIOD).mean()

    norm_ret = (close - close.shift(k)) / atr

    vol_ma = volume.rolling(_VOL_MA_PERIOD, min_periods=_VOL_MA_PERIOD).mean()
    vol_ratio = volume / vol_ma

    trend_ma = close.rolling(_TREND_MA_PERIOD, min_periods=_TREND_MA_PERIOD).mean()

    # media de las k barras previas a la barra actual (no incluye la barra actual)
    pre_signal_mean = close.shift(1).rolling(k, min_periods=k).mean()

    out = pd.DataFrame(
        {
            "atr": atr,
            "norm_ret": norm_ret,
            "vol_ma": vol_ma,
            "vol_ratio": vol_ratio,
            "trend_ma": trend_ma,
            "pre_signal_mean": pre_signal_mean,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k, x, v, max_bars, atr_mult):
    ind = indicators(df, k, x, v, max_bars, atr_mult)
    close = df["close"]

    raw_entry = (
        (ind["norm_ret"] < -x)
        & (ind["vol_ratio"] > v)
        & (close > ind["trend_ma"])
    ).fillna(False)

    n = len(df)
    idx_arr = np.arange(n)
    idx_series = pd.Series(idx_arr, index=df.index)

    # nivel objetivo de recuperacion: la media pre-senal vigente en la ultima entrada
    entry_level = ind["pre_signal_mean"].where(raw_entry).ffill()

    # precio y atr en la ultima entrada, para el stop
    entry_price = close.where(raw_entry).ffill()
    entry_atr = ind["atr"].where(raw_entry).ffill()
    stop_level = entry_price - atr_mult * entry_atr

    # barras transcurridas desde la ultima entrada
    entry_idx = idx_series.where(raw_entry).ffill()
    bars_since_entry = idx_series - entry_idx
    has_entry = entry_idx.notna()

    recovery_exit = close >= entry_level
    time_exit = bars_since_entry >= max_bars
    stop_exit = close <= stop_level

    raw_exit = ((recovery_exit | time_exit | stop_exit) & has_entry).fillna(False)

    entries = raw_entry.astype(bool)
    exits = raw_exit.astype(bool)

    return entries, exits