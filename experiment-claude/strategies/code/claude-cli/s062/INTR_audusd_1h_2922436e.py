import pandas as pd
import numpy as np

PARAM_SPACE = {
    "open_hour": (0, 23, "int"),
    "atr_n": (5, 30, "int"),
    "k": (0.3, 2.5, "float"),
    "stop_atr": (0.5, 3.0, "float"),
    "hold_bars": (2, 24, "int"),
}


def _atr(df, atr_n):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()
    return atr


def indicators(df, open_hour, atr_n, k, stop_atr, hold_bars):
    atr = _atr(df, atr_n)
    bar_return = df["close"] - df["open"]
    is_open_hour = (df.index.hour == open_hour).astype(int)
    threshold = k * atr
    displacement = bar_return.abs()
    # magnitud de la señal: retorno negativo de la barra de apertura asiática
    # cuya magnitud supera k * ATR
    signal_strength = np.where(
        (is_open_hour == 1) & (bar_return < 0),
        (-bar_return) - threshold,
        np.nan,
    )

    out = pd.DataFrame(
        {
            "atr": atr,
            "bar_return": bar_return,
            "is_open_hour": is_open_hour,
            "threshold": threshold,
            "displacement": displacement,
            "signal_strength": signal_strength,
        },
        index=df.index,
    )
    return out


def generate_signals(df, open_hour, atr_n, k, stop_atr, hold_bars):
    ind = indicators(df, open_hour, atr_n, k, stop_atr, hold_bars)

    atr = ind["atr"]
    bar_return = ind["bar_return"]
    is_open_hour = ind["is_open_hour"]
    threshold = ind["threshold"]
    displacement = ind["displacement"]

    open_ = df["open"].values
    high_ = df["high"].values
    low_ = df["low"].values

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    signal_condition = (
        (is_open_hour == 1)
        & (bar_return < 0)
        & (displacement > threshold)
        & atr.notna()
    ).values

    i = 0
    while i < n:
        if signal_condition[i] and (i + 1) < n:
            entry_idx = i + 1
            entry_price = open_[entry_idx]
            atr_signal = atr.iloc[i]
            half_displacement = 0.5 * displacement.iloc[i]

            if np.isnan(atr_signal) or np.isnan(half_displacement):
                i += 1
                continue

            target_price = entry_price + half_displacement
            stop_price = entry_price - stop_atr * atr_signal

            max_hold_idx = min(entry_idx + hold_bars, n - 1)

            exit_idx = max_hold_idx
            j = entry_idx
            while j <= max_hold_idx:
                bar_high = high_[j]
                bar_low = low_[j]
                if bar_low <= stop_price:
                    exit_idx = j
                    break
                if bar_high >= target_price:
                    exit_idx = j
                    break
                j += 1

            entries.iloc[entry_idx] = True
            exits.iloc[exit_idx] = True

            i = exit_idx + 1
        else:
            i += 1

    return entries, exits