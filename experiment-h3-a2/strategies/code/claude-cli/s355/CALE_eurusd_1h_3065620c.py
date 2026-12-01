import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entry_dow": (1, 3, "int"),
    "exit_dow": (3, 4, "int"),
    "ma_len": (10, 60, "int"),
    "vol_len": (10, 60, "int"),
    "vol_cap": (0.8, 2.5, "float"),
}


def indicators(df, entry_dow, exit_dow, ma_len, vol_len, vol_cap):
    close = df["close"]

    ma = close.rolling(ma_len, min_periods=ma_len).mean()

    ret = close.pct_change()
    vol = ret.rolling(vol_len, min_periods=vol_len).std()
    vol_avg = vol.rolling(500, min_periods=1).mean()

    below_ma = (close < ma).astype(float)
    vol_ratio = vol / vol_avg

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["vol"] = vol
    out["vol_avg"] = vol_avg
    out["vol_ratio"] = vol_ratio
    out["below_ma"] = below_ma
    return out


def generate_signals(df, entry_dow, exit_dow, ma_len, vol_len, vol_cap):
    close = df["close"]
    dow = df.index.dayofweek

    ma = close.rolling(ma_len, min_periods=ma_len).mean()
    ret = close.pct_change()
    vol = ret.rolling(vol_len, min_periods=vol_len).std()
    vol_avg = vol.rolling(500, min_periods=1).mean()

    # Condiciones evaluadas con la barra previa ya cerrada
    prev_close_below_ma = (close.shift(1) < ma.shift(1))
    vol_ok = (vol.shift(1) <= vol_cap * vol_avg.shift(1))

    is_entry_day = pd.Series(dow == entry_dow, index=df.index)
    is_exit_day = pd.Series(dow == exit_dow, index=df.index)

    # Primera barra del día de entrada: el día de la semana cambia respecto a la barra anterior
    day_change = pd.Series(dow, index=df.index) != pd.Series(dow, index=df.index).shift(1)
    first_bar_of_day = day_change.fillna(True)

    entries = is_entry_day & first_bar_of_day & prev_close_below_ma & vol_ok
    entries = entries.fillna(False)

    # Última barra del día de salida: el día de la semana cambia en la siguiente barra
    next_dow = pd.Series(dow, index=df.index).shift(-1)
    last_bar_of_day = (next_dow != pd.Series(dow, index=df.index))
    last_bar_of_day = last_bar_of_day.fillna(True)

    exits_signal = (is_exit_day & last_bar_of_day).fillna(False)

    entries = entries.astype(bool)
    exits = pd.Series(False, index=df.index)

    hold_max = ma_len  # placeholder, se recalcula abajo correctamente

    return entries, _compute_exits(df, entries, exits_signal, ma_len)


def _compute_exits(df, entries, exits_signal, ma_len):
    n = len(df)
    exits = np.zeros(n, dtype=bool)
    entries_arr = entries.values
    exits_signal_arr = exits_signal.values

    hold_max = max(ma_len * 3, 40)  # límite máximo de barras en posición, ligado a ma_len (parámetro)

    in_pos = False
    bars_in_pos = 0

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            if exits_signal_arr[i] or bars_in_pos >= hold_max:
                exits[i] = True
                in_pos = False
                bars_in_pos = 0

        if entries_arr[i] and not in_pos:
            in_pos = True
            bars_in_pos = 0

    return pd.Series(exits, index=df.index)