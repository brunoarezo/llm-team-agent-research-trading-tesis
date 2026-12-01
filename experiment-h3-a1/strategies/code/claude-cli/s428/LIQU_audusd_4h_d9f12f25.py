import numpy as np
import pandas as pd

PARAM_SPACE = {
    "sigma_lookback": (10, 150, "int"),
    "drop_sigma": (1.0, 4.0, "float"),
    "vol_pct": (0.5, 0.95, "float"),
    "hold_bars": (2, 20, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}


def indicators(df, sigma_lookback, drop_sigma, vol_pct, hold_bars, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    ret = close.pct_change()

    # Sigma: desviación típica de los retornos de las últimas sigma_lookback
    # barras CERRADAS (shift(1) excluye la barra actual del cálculo).
    sigma = ret.shift(1).rolling(sigma_lookback, min_periods=sigma_lookback).std()

    # Percentil del volumen de tics de la barra actual frente a su propia
    # historia reciente (incluye la barra actual, que ya está cerrada en el
    # momento de evaluar la señal de la propia barra).
    vol_rank = volume.rolling(100, min_periods=20).apply(
        lambda w: (w <= w.iloc[-1]).mean(), raw=False
    )

    # ATR(50) clásico, usando solo información hasta la barra actual.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr50 = tr.rolling(50, min_periods=50).mean()

    bar_return = ret

    out = pd.DataFrame(
        {
            "bar_return": bar_return,
            "sigma": sigma,
            "vol_rank": vol_rank,
            "atr50": atr50,
            "drop_magnitude": -bar_return / sigma.replace(0, np.nan),
        },
        index=df.index,
    )
    return out


def generate_signals(df, sigma_lookback, drop_sigma, vol_pct, hold_bars, stop_atr):
    ind = indicators(
        df,
        sigma_lookback=sigma_lookback,
        drop_sigma=drop_sigma,
        vol_pct=vol_pct,
        hold_bars=hold_bars,
        stop_atr=stop_atr,
    )

    close = df["close"]
    high = df["high"]
    low = df["low"]

    bar_return = ind["bar_return"]
    sigma = ind["sigma"]
    vol_rank = ind["vol_rank"]
    atr50 = ind["atr50"]

    panic_drop = (bar_return < 0) & (bar_return.abs() > drop_sigma * sigma)
    tick_burst = vol_rank > vol_pct

    raw_entry = panic_drop & tick_burst & sigma.notna() & vol_rank.notna() & atr50.notna()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    raw_entry_arr = raw_entry.to_numpy()
    atr_arr = atr50.to_numpy()

    in_position = False
    entry_idx = -1
    entry_high = np.nan
    stop_price = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            hit_target = high_arr[i] > entry_high
            hit_stop = low_arr[i] < stop_price
            hit_time = bars_held >= hold_bars

            if hit_target or hit_stop or hit_time:
                exits[i] = True
                in_position = False
                entry_idx = -1
                entry_high = np.nan
                stop_price = np.nan
            continue

        if raw_entry_arr[i]:
            entries[i] = True
            in_position = True
            entry_idx = i
            entry_high = high_arr[i]
            stop_price = close_arr[i] - stop_atr * atr_arr[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits