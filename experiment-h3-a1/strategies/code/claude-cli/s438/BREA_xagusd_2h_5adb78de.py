import pandas as pd
import numpy as np

PARAM_SPACE = {
    "chan_len": (10, 60, "int"),
    "act_mult": (1.0, 2.5, "float"),
    "trail_len": (5, 25, "int"),
    "stop_atr": (1.0, 3.5, "float"),
    "atr_len": (10, 30, "int"),
}


def indicators(df, chan_len, act_mult, trail_len, stop_atr, atr_len):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]

    # Canal de entrada: máximo de las chan_len barras anteriores (sin incluir la actual)
    upper_channel = high.shift(1).rolling(window=chan_len, min_periods=chan_len).max()

    # Media de volumen de las últimas chan_len barras (sin incluir la actual)
    avg_volume = volume.shift(1).rolling(window=chan_len, min_periods=chan_len).mean()
    activity_threshold = avg_volume * act_mult

    # Canal de salida: mínimo de las últimas trail_len barras (sin incluir la actual)
    lower_channel = low.shift(1).rolling(window=trail_len, min_periods=trail_len).min()

    # ATR clásico (Wilder) sobre atr_len barras
    prev_close = close.shift(1)
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    true_range = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = true_range.ewm(alpha=1.0 / atr_len, adjust=False, min_periods=atr_len).mean()

    out = pd.DataFrame(index=df.index)
    out["upper_channel"] = upper_channel
    out["avg_volume"] = avg_volume
    out["activity_threshold"] = activity_threshold
    out["lower_channel"] = lower_channel
    out["atr"] = atr
    out["volume"] = volume
    out["close"] = close
    return out


def generate_signals(df, chan_len, act_mult, trail_len, stop_atr, atr_len):
    ind = indicators(df, chan_len, act_mult, trail_len, stop_atr, atr_len)

    close = df["close"]
    volume = df["volume"]

    breakout = close > ind["upper_channel"]
    activity_ok = volume > ind["activity_threshold"]

    entries = (breakout & activity_ok).fillna(False)

    # Salida por ruptura del canal inferior de salida
    channel_exit = (close < ind["lower_channel"]).fillna(False)

    # Salida por stop inicial basado en ATR, calculado respecto al precio de
    # entrada de la operación abierta más reciente (sin mirar al futuro:
    # usamos el ATR y el precio de cierre de entrada tal como estaban
    # disponibles en el momento de entrar).
    entry_price = pd.Series(np.nan, index=df.index)
    entry_atr = pd.Series(np.nan, index=df.index)

    in_position = False
    cur_entry_price = np.nan
    cur_entry_atr = np.nan
    exits_list = np.zeros(len(df), dtype=bool)

    close_vals = close.values
    entries_vals = entries.values
    channel_exit_vals = channel_exit.values
    atr_vals = ind["atr"].values

    for i in range(len(df)):
        if in_position:
            stop_level = cur_entry_price - stop_atr * cur_entry_atr
            stop_hit = (not np.isnan(stop_level)) and (close_vals[i] < stop_level)
            if channel_exit_vals[i] or stop_hit:
                exits_list[i] = True
                in_position = False
                cur_entry_price = np.nan
                cur_entry_atr = np.nan
                continue

        if (not in_position) and entries_vals[i]:
            in_position = True
            cur_entry_price = close_vals[i]
            cur_entry_atr = atr_vals[i]

    exits = pd.Series(exits_list, index=df.index)

    return entries, exits