import pandas as pd
import numpy as np

PARAM_SPACE = {
    "donchian_n": (10, 60, "int"),
    "break_k": (0.1, 2.0, "float"),
    "atr_n": (5, 30, "int"),
    "trail_k": (1.0, 5.0, "float"),
    "med_n": (20, 100, "int"),
}


def indicators(df, donchian_n, break_k, atr_n, trail_k, med_n):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    # Máximo de high en las donchian_n barras CERRADAS anteriores (excluye la barra actual).
    donchian_high = high.shift(1).rolling(donchian_n, min_periods=donchian_n).max()

    breakout_level = donchian_high + break_k * atr

    log_ret = np.log(close / close.shift(1))
    realized_vol = log_ret.rolling(atr_n, min_periods=atr_n).std()

    vol_median = realized_vol.rolling(med_n, min_periods=med_n).median()
    vol_std = realized_vol.rolling(med_n, min_periods=med_n).std()

    out = pd.DataFrame(
        {
            "atr": atr,
            "donchian_high": donchian_high,
            "breakout_level": breakout_level,
            "realized_vol": realized_vol,
            "vol_median": vol_median,
            "vol_std": vol_std,
        },
        index=df.index,
    )
    return out


def generate_signals(df, donchian_n, break_k, atr_n, trail_k, med_n):
    ind = indicators(df, donchian_n, break_k, atr_n, trail_k, med_n)
    close = df["close"]

    # Condición (a): ruptura normalizada por volatilidad.
    entry_breakout = (close > ind["breakout_level"]).fillna(False)
    # Condición (b): régimen de carry vivo (vol realizada por debajo de su mediana reciente).
    regime_ok = (ind["realized_vol"] < ind["vol_median"]).fillna(False)

    raw_entries = (entry_breakout & regime_ok).to_numpy(copy=True)

    # Parada de emergencia si la vol realizada se dispara por encima de su mediana + vol_stop*std.
    vol_stop = 1.0
    vol_spike_thresh = ind["vol_median"] + vol_stop * ind["vol_std"]
    vol_spike = (ind["realized_vol"] > vol_spike_thresh).fillna(False).to_numpy(copy=True)

    close_vals = close.to_numpy(copy=True)
    atr_vals = ind["atr"].to_numpy(copy=True)

    n = len(df)
    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    running_max = np.nan

    for i in range(n):
        if in_position:
            if close_vals[i] > running_max:
                running_max = close_vals[i]

            atr_i = atr_vals[i]
            trail_hit = False
            if not np.isnan(atr_i) and not np.isnan(running_max):
                trail_stop = running_max - trail_k * atr_i
                trail_hit = close_vals[i] < trail_stop

            if trail_hit or vol_spike[i]:
                exits_arr[i] = True
                in_position = False
                running_max = np.nan
                continue

        if (not in_position) and raw_entries[i]:
            entries_arr[i] = True
            in_position = True
            running_max = close_vals[i]

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits