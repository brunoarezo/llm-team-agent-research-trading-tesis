import numpy as np
import pandas as pd

PARAM_SPACE = {
    "k": (1.5, 3.5, "float"),      # multiplo del ATR que define un rango de barra "extremo"
    "n": (20, 80, "int"),          # periodo del ATR
    "m": (5, 20, "int"),           # barras previas para confirmar el desplazamiento (minimo previo)
    "q": (0.10, 0.45, "float"),    # cuartil superior admitido de cierre dentro del rango de la barra
    "h": (4, 16, "int"),           # barras maximas de permanencia (salida por tiempo)
}


def indicators(df, k, n, m, q, h):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n, min_periods=n).mean()

    bar_range = high - low
    bar_return = close - open_
    safe_range = bar_range.replace(0, np.nan)
    close_pos = (close - low) / safe_range

    # minimo de las m barras previas, sin incluir la barra actual (evita look-ahead)
    prior_min = low.shift(1).rolling(window=m, min_periods=m).min()

    range_extreme = bar_range > (k * atr)
    bar_down = bar_return < 0
    close_low_quartile = close_pos < q
    close_break = close < prior_min

    signal_raw = (range_extreme & bar_down & close_low_quartile & close_break)

    out = pd.DataFrame(index=df.index)
    out["tr"] = tr
    out["atr"] = atr
    out["bar_range"] = bar_range
    out["bar_return"] = bar_return
    out["close_pos"] = close_pos
    out["prior_min"] = prior_min
    out["range_extreme"] = range_extreme.astype(int)
    out["bar_down"] = bar_down.astype(int)
    out["close_low_quartile"] = close_low_quartile.astype(int)
    out["close_break"] = close_break.astype(int)
    out["mid_level"] = (high + low) / 2.0
    out["stop_level"] = low - 0.5 * atr
    out["signal_raw"] = signal_raw.astype(int)

    return out


def generate_signals(df, k, n, m, q, h):
    ind = indicators(df, k, n, m, q, h)

    close = df["close"]
    signal = ind["signal_raw"].astype(bool)
    mid_level = ind["mid_level"]
    stop_level = ind["stop_level"]

    n_bars = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_bar = -1
    active_mid = np.nan
    active_stop = np.nan

    close_vals = close.values
    signal_vals = signal.values
    mid_vals = mid_level.values
    stop_vals = stop_level.values

    for i in range(n_bars):
        if not in_position:
            if signal_vals[i]:
                entries.iat[i] = True
                in_position = True
                entry_bar = i
                active_mid = mid_vals[i]
                active_stop = stop_vals[i]
        else:
            bars_held = i - entry_bar
            c = close_vals[i]
            exit_now = False
            if not np.isnan(active_mid) and c > active_mid:
                exit_now = True
            elif not np.isnan(active_stop) and c < active_stop:
                exit_now = True
            elif bars_held >= h:
                exit_now = True

            if exit_now:
                exits.iat[i] = True
                in_position = False
                active_mid = np.nan
                active_stop = np.nan

    return entries, exits