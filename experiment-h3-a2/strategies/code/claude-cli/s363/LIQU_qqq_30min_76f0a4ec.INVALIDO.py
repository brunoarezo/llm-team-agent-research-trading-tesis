import pandas as pd
import numpy as np

PARAM_SPACE = {
    "pos_umbral": (0.05, 0.40, "float"),
    "rango_mult": (1.0, 3.0, "float"),
    "tick_mult": (1.0, 3.0, "float"),
    "hold_max": (2, 10, "int"),
    "stop_atr_mult": (0.5, 2.0, "float"),
}


def indicators(df, pos_umbral, rango_mult, tick_mult, hold_max, stop_atr_mult):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    rng = high - low
    # posición del cierre dentro del rango de la barra (0 = cierre en el low, 1 = cierre en el high)
    pos_in_range = (close - low) / rng.replace(0, np.nan)

    median_range_50 = rng.rolling(50, min_periods=20).median()
    median_vol_50 = volume.rolling(50, min_periods=20).median()

    sma10 = close.rolling(10, min_periods=5).mean()
    sma100 = close.rolling(100, min_periods=50).mean()

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=7).mean()

    # condición de régimen: cierre no muy por debajo de la media de 100 barras
    regime_ok = close > sma100 * (1 - 0.06)

    # señal cruda (sobre la barra ya cerrada), sin desplazar aún
    raw_signal = (
        (pos_in_range < pos_umbral)
        & (rng > rango_mult * median_range_50)
        & (volume > tick_mult * median_vol_50)
        & regime_ok
    ).fillna(False)

    out = pd.DataFrame(
        {
            "range": rng,
            "pos_in_range": pos_in_range,
            "median_range_50": median_range_50,
            "median_vol_50": median_vol_50,
            "sma10": sma10,
            "sma100": sma100,
            "atr14": atr14,
            "regime_ok": regime_ok.astype(float),
            "raw_signal": raw_signal.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, pos_umbral, rango_mult, tick_mult, hold_max, stop_atr_mult):
    ind = indicators(df, pos_umbral, rango_mult, tick_mult, hold_max, stop_atr_mult)

    close = df["close"]
    low = df["low"]
    sma10 = ind["sma10"]
    atr14 = ind["atr14"]
    raw_signal = ind["raw_signal"].astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_pos = False
    entry_i = None
    stop_level = None

    for i in range(n):
        if in_pos:
            bars_held = i - entry_i
            exit_now = False

            c = close.iloc[i]
            s10 = sma10.iloc[i]
            if not pd.isna(s10) and c > s10:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif stop_level is not None and not pd.isna(stop_level) and c < stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_pos = False
                entry_i = None
                stop_level = None
        else:
            if i > 0 and bool(raw_signal.iloc[i - 1]):
                prev_low = low.iloc[i - 1]
                prev_atr = atr14.iloc[i - 1]
                if not pd.isna(prev_low) and not pd.isna(prev_atr):
                    entries.iloc[i] = True
                    in_pos = True
                    entry_i = i
                    stop_level = prev_low - stop_atr_mult * prev_atr

    return entries, exits