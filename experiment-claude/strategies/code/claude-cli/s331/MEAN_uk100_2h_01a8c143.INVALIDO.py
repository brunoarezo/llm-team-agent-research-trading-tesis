import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_len": (10, 60, "int"),
    "k_band": (1.5, 3.5, "float"),
    "hold_max": (3, 20, "int"),
    "stop_k": (2.0, 5.0, "float"),
}


def indicators(df, ma_len, k_band, hold_max, stop_k):
    close = df["close"]
    low = df["low"]

    sma = close.rolling(ma_len, min_periods=ma_len).mean()
    std = close.rolling(ma_len, min_periods=ma_len).std(ddof=0)

    lower_band = sma - k_band * std
    stop_band = lower_band - stop_k * std

    pierce = low < lower_band
    reclaim = close > lower_band
    below_sma = close < sma

    trigger = pierce & reclaim & below_sma

    out = pd.DataFrame(index=df.index)
    out["sma"] = sma
    out["std"] = std
    out["lower_band"] = lower_band
    out["stop_band"] = stop_band
    out["pierce"] = pierce
    out["reclaim"] = reclaim
    out["below_sma"] = below_sma
    out["trigger"] = trigger

    return out


def generate_signals(df, ma_len, k_band, hold_max, stop_k):
    close = df["close"]
    ind = indicators(df, ma_len, k_band, hold_max, stop_k)

    trigger = ind["trigger"].fillna(False)
    sma = ind["sma"]
    stop_band = ind["stop_band"]

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    trigger_arr = trigger.to_numpy()
    close_arr = close.to_numpy()
    sma_arr = sma.to_numpy()
    stop_arr = stop_band.to_numpy()

    in_position = False
    bars_in_trade = 0
    entry_pending = False

    for i in range(n):
        # Manejar entrada pendiente de la barra anterior (apertura de esta barra)
        if entry_pending:
            entries[i] = True
            in_position = True
            bars_in_trade = 0
            entry_pending = False
            # continúa evaluando salida en la misma barra usando el cierre de esta barra
        if in_position:
            bars_in_trade += 1
            c = close_arr[i]
            s = sma_arr[i]
            sb = stop_arr[i]

            exit_ma = (not np.isnan(s)) and (c >= s)
            exit_time = bars_in_trade >= hold_max
            exit_stop = (not np.isnan(sb)) and (c < sb)

            if exit_ma or exit_time or exit_stop:
                exits[i] = True
                in_position = False
                bars_in_trade = 0

        # Señal de disparo en la barra cerrada actual -> entrada en la apertura de la siguiente
        if (not in_position) and (not entry_pending) and trigger_arr[i]:
            entry_pending = True

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits