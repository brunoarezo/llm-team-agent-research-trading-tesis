import pandas as pd
import numpy as np

PARAM_SPACE = {
    "w": (5, 30, "int"),
    "k_obv": (0.2, 2.0, "float"),
    "tp_mult": (0.5, 3.0, "float"),
    "hold_max": (3, 15, "int"),
}


def indicators(df, w, k_obv, tp_mult, hold_max):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # Volumen firmado (On Balance Volume)
    delta = close.diff()
    sign = np.sign(delta).fillna(0.0)
    obv = (sign * volume).cumsum()
    obv.iloc[0] = 0.0
    dobv = obv.diff()

    # Estadisticos sobre las w barras ANTERIORES a la actual (sin mirar la barra actual)
    obv_max_prev = obv.shift(1).rolling(window=w, min_periods=w).max()
    sd_w = dobv.shift(1).rolling(window=w, min_periods=w).std()
    hi_prev = high.shift(1).rolling(window=w, min_periods=w).max()

    # ATR14 causal (true range estandar, ventana fija de 14)
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(window=14, min_periods=14).mean()

    out = pd.DataFrame(
        {
            "obv": obv,
            "dobv": dobv,
            "obv_max_prev": obv_max_prev,
            "sd_w": sd_w,
            "hi_prev": hi_prev,
            "atr14": atr14,
        },
        index=df.index,
    )
    return out


def generate_signals(df, w, k_obv, tp_mult, hold_max):
    ind = indicators(df, w, k_obv, tp_mult, hold_max)

    close = df["close"].values
    open_ = df["open"].values
    obv = ind["obv"].values
    obv_max_prev = ind["obv_max_prev"].values
    sd_w = ind["sd_w"].values
    hi_prev = ind["hi_prev"].values
    atr14 = ind["atr14"].values

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan
    entry_bar = -1
    target = np.nan
    stop = np.nan

    for i in range(1, n):
        if not in_position:
            if (
                not np.isnan(sd_w[i])
                and sd_w[i] > 0
                and not np.isnan(obv_max_prev[i])
                and not np.isnan(hi_prev[i])
                and not np.isnan(atr14[i])
                and obv[i] >= obv_max_prev[i] + k_obv * sd_w[i]
                and close[i] < hi_prev[i]
                and close[i] > close[i - 1]
            ):
                entries[i] = True
                in_position = True
                entry_price = close[i]
                entry_atr = atr14[i]
                entry_bar = i
                target = entry_price + tp_mult * entry_atr
                stop = entry_price - 0.5 * tp_mult * entry_atr
        else:
            bars_held = i - entry_bar
            # Hueco de sesion: si el open ya quedo por debajo del stop, se sale ahi.
            gap_exit = open_[i] <= stop
            hit_target = close[i] >= target
            hit_stop = close[i] <= stop
            time_exit = bars_held >= hold_max

            if gap_exit or hit_target or hit_stop or time_exit:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
                entry_bar = -1
                target = np.nan
                stop = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits