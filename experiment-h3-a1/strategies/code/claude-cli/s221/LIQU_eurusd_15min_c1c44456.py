import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k": (2, 8, "int"),
    "n": (10, 40, "int"),
    "mult": (1.0, 3.5, "float"),
    "hold_max": (3, 20, "int"),
}


def indicators(df, k, n, mult, hold_max):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(n, min_periods=n).mean()

    # retorno acumulado de las últimas k barras cerradas (excluyendo la barra en curso,
    # que en backtest de barras cerradas coincide con la barra actual ya cerrada)
    r = close / close.shift(k) - 1.0

    bearish_bar = (close < open_).astype(int)
    bearish_count = bearish_bar.rolling(k).sum()
    frac_bearish = bearish_count / k

    vol_median = volume.rolling(n, min_periods=n).median()
    vol_last = volume
    vol_exhaustion = vol_last < vol_median

    bar_range = (high - low).replace(0, np.nan)
    close_pos_in_range = (close - low) / bar_range

    impulse_low = low.rolling(k).min()
    impulse_open_first = open_.shift(k - 1)

    out = pd.DataFrame({
        "atr": atr,
        "r": r,
        "frac_bearish": frac_bearish,
        "vol_median": vol_median,
        "vol_last": vol_last,
        "vol_exhaustion": vol_exhaustion.astype(float),
        "close_pos_in_range": close_pos_in_range,
        "impulse_low": impulse_low,
        "impulse_open_first": impulse_open_first,
    }, index=df.index)

    return out


def generate_signals(df, k, n, mult, hold_max):
    ind = indicators(df, k, n, mult, hold_max)
    close = df["close"]

    r = ind["r"]
    atr = ind["atr"]
    frac_bearish = ind["frac_bearish"]
    vol_exhaustion = ind["vol_exhaustion"] > 0.5
    close_pos = ind["close_pos_in_range"]
    impulse_low = ind["impulse_low"]
    impulse_open_first = ind["impulse_open_first"]

    valid = atr.notna() & r.notna() & frac_bearish.notna() & close_pos.notna()

    cond_impulse = r < (-mult * atr)
    cond_vertical = frac_bearish >= 0.8
    cond_vol_exhaustion = vol_exhaustion
    cond_no_bounce = close_pos <= (1.0 / 3.0)

    entries = valid & cond_impulse & cond_vertical & cond_vol_exhaustion & cond_no_bounce
    entries = entries.fillna(False)

    n_bars = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    close_vals = close.values
    impulse_low_vals = impulse_low.values
    impulse_open_first_vals = impulse_open_first.values
    atr_vals = atr.values

    for i in entry_idx:
        target = impulse_open_first_vals[i]
        stop_level = impulse_low_vals[i] - 0.5 * atr_vals[i]
        if np.isnan(target) or np.isnan(stop_level):
            continue

        last_bar = min(i + hold_max, n_bars - 1)
        exit_pos = last_bar  # salida por tiempo si nada más ocurre antes

        for j in range(i + 1, last_bar + 1):
            c = close_vals[j]
            if c > target:
                exit_pos = j
                break
            if c < stop_level:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits