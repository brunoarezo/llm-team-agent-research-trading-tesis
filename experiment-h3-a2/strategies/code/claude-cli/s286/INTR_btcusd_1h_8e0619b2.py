import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_bars": (2, 12, "int"),
    "ma_n": (10, 60, "int"),
    "hora_salida": (6, 14, "int"),
    "tp_pct": (0.5, 6.0, "float"),
}


def indicators(df, n_bars, ma_n, hora_salida, tp_pct):
    close = df["close"]

    ma = close.rolling(ma_n, min_periods=ma_n).mean()
    ret_n = close.pct_change(n_bars)

    dow = df.index.dayofweek
    hour = df.index.hour

    is_weekend = pd.Series(np.isin(dow, [5, 6]), index=df.index)
    is_monday = pd.Series(dow == 0, index=df.index)

    # Precio de referencia: último cierre antes de que comience el fin de semana
    # (cierre del viernes), propagado hacia adelante sin usar datos futuros.
    friday_close = close.where((dow == 4)).ffill()

    out = pd.DataFrame(index=df.index)
    out["ma"] = ma
    out["ret_n"] = ret_n
    out["is_weekend"] = is_weekend
    out["is_monday"] = is_monday
    out["hour"] = hour
    out["friday_close"] = friday_close
    out["below_ma"] = close < ma
    out["tp_level"] = friday_close * (1.0 + tp_pct / 100.0)

    return out


def generate_signals(df, n_bars, ma_n, hora_salida, tp_pct):
    ind = indicators(df, n_bars, ma_n, hora_salida, tp_pct)
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entered_this_weekend = False
    prev_is_weekend = False

    ret_n = ind["ret_n"].to_numpy()
    below_ma = ind["below_ma"].to_numpy()
    is_weekend = ind["is_weekend"].to_numpy()
    is_monday = ind["is_monday"].to_numpy()
    hour = ind["hour"].to_numpy()
    tp_level = ind["tp_level"].to_numpy()
    close_vals = close.to_numpy()

    for i in range(n):
        weekend_now = bool(is_weekend[i])

        # Reset del flag de "ya entré este fin de semana" cuando empieza uno nuevo
        if weekend_now and not prev_is_weekend:
            entered_this_weekend = False

        if not in_position:
            if (
                weekend_now
                and not entered_this_weekend
                and not np.isnan(ret_n[i])
                and ret_n[i] < 0
                and bool(below_ma[i])
            ):
                entries.iloc[i] = True
                in_position = True
                entered_this_weekend = True
        else:
            tp_hit = (not np.isnan(tp_level[i])) and (close_vals[i] > tp_level[i])
            monday_exit = bool(is_monday[i]) and (hour[i] >= hora_salida)

            if tp_hit or monday_exit:
                exits.iloc[i] = True
                in_position = False

        prev_is_weekend = weekend_now

    return entries, exits