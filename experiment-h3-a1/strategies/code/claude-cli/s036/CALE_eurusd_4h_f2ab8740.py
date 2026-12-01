import pandas as pd
import numpy as np

PARAM_SPACE = {
    "entrada_hora": (0, 5, "int"),      # n-esima barra de 4h dentro del dia (0=primera barra del dia)
    "dia_entrada": (0, 4, "int"),       # dia de la semana de entrada (0=lunes ... 4=viernes)
    "dia_salida": (0, 4, "int"),        # dia de la semana de salida (0=lunes ... 4=viernes)
    "ret_n": (2, 15, "int"),            # barras usadas para el retorno acumulado previo
    "stop_atr": (0.5, 5.0, "float"),    # multiplo de ATR(20) para el stop
}


def _slot_of_day(df):
    date_key = df.index.normalize()
    slot = df.groupby(date_key).cumcount()
    return pd.Series(slot.values, index=df.index)


def indicators(df, entrada_hora, dia_entrada, dia_salida, ret_n, stop_atr):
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
    atr20 = tr.rolling(20, min_periods=20).mean()

    ret_cum = close.pct_change(ret_n)

    dow = pd.Series(df.index.dayofweek, index=df.index)
    slot = _slot_of_day(df)

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["ret_cum"] = ret_cum
    out["dow"] = dow
    out["slot_of_day"] = slot
    return out


def generate_signals(df, entrada_hora, dia_entrada, dia_salida, ret_n, stop_atr):
    ind = indicators(df, entrada_hora, dia_entrada, dia_salida, ret_n, stop_atr)

    dow = ind["dow"]
    slot = ind["slot_of_day"]
    ret_cum = ind["ret_cum"]
    atr20 = ind["atr20"]
    close = df["close"]

    entry_time = (dow == dia_entrada) & (slot == entrada_hora)
    ret_negative = ret_cum < 0
    exit_time = (dow == dia_salida) & (slot == entrada_hora)

    entries_bool = (entry_time & ret_negative).fillna(False)
    exit_time_bool = exit_time.fillna(False)

    close_arr = close.to_numpy()
    atr_arr = atr20.to_numpy()
    entries_in = entries_bool.to_numpy()
    exit_time_arr = exit_time_bool.to_numpy()

    n = len(df)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if in_position:
            stop_hit = False
            if not np.isnan(entry_atr) and entry_atr > 0:
                adverse_move = entry_price - close_arr[i]
                if adverse_move > stop_atr * entry_atr:
                    stop_hit = True

            if exit_time_arr[i] or stop_hit:
                exits_arr[i] = True
                in_position = False
                entry_price = np.nan
                entry_atr = np.nan
        else:
            if entries_in[i]:
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i] if not np.isnan(atr_arr[i]) else np.nan

    entries = pd.Series(entries_in, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits