import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (0, 20, "int"),
    "ventana_tics": (10, 100, "int"),
    "umbral_act": (0.3, 1.0, "float"),
    "n_ret": (3, 25, "int"),
    "hold_bars": (2, 30, "int"),
}


def indicators(df, hora_inicio, ventana_tics, umbral_act, n_ret, hold_bars):
    close = df["close"]
    volume = df["volume"]

    vol_ma = volume.rolling(window=ventana_tics, min_periods=ventana_tics).mean()
    act = volume / vol_ma

    roll_min_close = close.rolling(window=n_ret, min_periods=n_ret).min()
    roll_mean_close = close.rolling(window=n_ret, min_periods=n_ret).mean()

    sma200 = close.rolling(window=200, min_periods=200).mean()

    hour = pd.Series(df.index.hour, index=df.index)

    out = pd.DataFrame(
        {
            "act": act,
            "roll_min_close": roll_min_close,
            "roll_mean_close": roll_mean_close,
            "sma200": sma200,
            "hour": hour,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_inicio, ventana_tics, umbral_act, n_ret, hold_bars):
    ind = indicators(df, hora_inicio, ventana_tics, umbral_act, n_ret, hold_bars)

    hour = ind["hour"]
    hora_fin = hora_inicio + 3
    if hora_fin <= 24:
        in_window = (hour >= hora_inicio) & (hour < hora_fin)
    else:
        # ventana que cruza la medianoche
        in_window = (hour >= hora_inicio) | (hour < (hora_fin - 24))

    cond_act = ind["act"] < umbral_act
    cond_retr = df["close"] == ind["roll_min_close"]
    cond_trend = df["close"] > ind["sma200"]

    entry_raw = (in_window & cond_act & cond_retr & cond_trend).fillna(False)

    n = len(df)
    close_vals = df["close"].values
    roll_mean_vals = ind["roll_mean_close"].values
    entry_vals = entry_raw.values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    position = False
    bars_held = 0

    for i in range(n):
        if not position:
            if entry_vals[i]:
                entries[i] = True
                position = True
                bars_held = 0
        else:
            bars_held += 1
            exit_by_time = bars_held >= hold_bars
            rm = roll_mean_vals[i]
            exit_by_profit = (not np.isnan(rm)) and (close_vals[i] > rm)
            if exit_by_time or exit_by_profit:
                exits[i] = True
                position = False

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s