import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback_breakout": (10, 60, "int"),
    "activity_window": (20, 200, "int"),
    "activity_mult": (1.0, 3.0, "float"),
    "exit_activity_frac": (0.5, 1.2, "float"),
}


def indicators(df, lookback_breakout, activity_window, activity_mult, exit_activity_frac):
    high = df["high"]
    low = df["low"]
    close = df["close"]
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

    # Rango verdadero reciente vs su referencia previa a la barra de quiebre
    atr_recent = tr.shift(1).rolling(10).mean()
    atr_baseline = tr.shift(1).rolling(lookback_breakout).median()

    # Máximo previo (excluye la barra actual) que define el nivel de quiebre
    prior_max = high.shift(1).rolling(lookback_breakout).max()

    # Actividad de tics (volumen reportado por el bróker) y su referencia previa
    vol_baseline = volume.shift(1).rolling(activity_window).mean()
    vol_ratio = volume / vol_baseline

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr_recent": atr_recent,
            "atr_baseline": atr_baseline,
            "prior_max": prior_max,
            "vol_baseline": vol_baseline,
            "vol_ratio": vol_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, lookback_breakout, activity_window, activity_mult, exit_activity_frac):
    ind = indicators(df, lookback_breakout, activity_window, activity_mult, exit_activity_frac)
    close = df["close"]
    volume = df["volume"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condición de entrada: ruptura + compresión previa + explosión de actividad de tics
    breakout_signal = (
        (close > ind["prior_max"])
        & (ind["atr_recent"] < ind["atr_baseline"])
        & (volume > activity_mult * ind["vol_baseline"])
    )

    breakout_vals = breakout_signal.to_numpy()
    prior_max_vals = ind["prior_max"].to_numpy()
    vol_ratio_vals = ind["vol_ratio"].to_numpy()
    close_vals = close.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_level = np.nan

    for i in range(n):
        if not in_position:
            if breakout_vals[i]:
                entries_arr[i] = True
                in_position = True
                entry_level = prior_max_vals[i]
        else:
            vr = vol_ratio_vals[i]
            decay_exit = (not np.isnan(vr)) and (vr < exit_activity_frac)
            level_exit = (not np.isnan(entry_level)) and (close_vals[i] < entry_level)
            if decay_exit or level_exit:
                exits_arr[i] = True
                in_position = False
                entry_level = np.nan

    entries[:] = entries_arr
    exits[:] = exits_arr
    return entries, exits