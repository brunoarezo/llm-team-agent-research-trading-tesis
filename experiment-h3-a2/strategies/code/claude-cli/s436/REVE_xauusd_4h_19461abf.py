import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "swing_bars": (20, 80, "int"),
    "close_loc_min": (0.5, 0.8, "float"),
    "trend_ma": (60, 300, "int"),
    "hold_bars": (10, 60, "int"),
    "tp_atr": (1.5, 6.0, "float"),
}

# Constantes fijas (no son parámetros libres: no se buscan ni se optimizan,
# solo acotan el stop de invalidación con un valor razonable y estable).
_ATR_LEN = 20
_STOP_BUFFER_ATR = 0.35


def _atr(df, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(atr_len, min_periods=atr_len).mean()


def indicators(df, swing_bars, close_loc_min, trend_ma, hold_bars, tp_atr):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    # Mínimo de las swing_bars barras ANTERIORES (excluye la barra actual).
    prior_low = low.shift(1).rolling(swing_bars, min_periods=swing_bars).min()

    # Media móvil de contexto (tendencia de medio plazo).
    trend_sma = close.rolling(trend_ma, min_periods=trend_ma).mean()

    atr = _atr(df, _ATR_LEN)

    rng = (high - low).replace(0.0, np.nan)
    close_loc = (close - low) / rng

    swept_and_recovered = (low < prior_low) & (close > prior_low)

    out = pd.DataFrame(
        {
            "prior_low": prior_low,
            "trend_sma": trend_sma,
            "atr": atr,
            "close_loc": close_loc,
            "swept_and_recovered": swept_and_recovered.astype(float),
            "above_trend": (close > trend_sma).astype(float),
            "close_loc_ok": (close_loc >= close_loc_min).astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, swing_bars, close_loc_min, trend_ma, hold_bars, tp_atr):
    close = df["close"]
    low = df["low"]
    high = df["high"]

    ind = indicators(df, swing_bars, close_loc_min, trend_ma, hold_bars, tp_atr)
    prior_low = ind["prior_low"]
    trend_sma = ind["trend_sma"]
    atr = ind["atr"]

    rng = (high - low).replace(0.0, np.nan)
    close_loc = (close - low) / rng

    valid = prior_low.notna() & trend_sma.notna() & atr.notna() & rng.notna()

    entry_signal = (
        valid
        & (low < prior_low)
        & (close > prior_low)
        & (close_loc >= close_loc_min)
        & (close > trend_sma)
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = -1
    entry_price = np.nan
    stop_level = np.nan
    tp_level = np.nan

    close_vals = close.values
    low_vals = low.values
    atr_vals = atr.values
    entry_signal_vals = entry_signal.values

    for i in range(n):
        if in_position:
            c = close_vals[i]
            bars_held = i - entry_idx

            hit_clock = bars_held >= hold_bars
            hit_stop = c < stop_level
            hit_tp = c >= tp_level

            if hit_clock or hit_stop or hit_tp:
                exits.iloc[i] = True
                in_position = False
                entry_idx = -1
                entry_price = np.nan
                stop_level = np.nan
                tp_level = np.nan
            continue

        if entry_signal_vals[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_price = close_vals[i]
            a = atr_vals[i]
            stop_level = low_vals[i] - _STOP_BUFFER_ATR * a
            tp_level = entry_price + tp_atr * a

    return entries, exits