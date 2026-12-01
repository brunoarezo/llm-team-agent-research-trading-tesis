import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_ini": (4, 11, "int"),      # hora UTC del arranque de Londres
    "ret_thr": (-0.006, 0.006, "float"),  # umbral de retorno asiático (close/close_apertura_dia - 1)
    "hold_bars": (2, 16, "int"),     # barras máximas en posición
    "tp_atr": (0.5, 3.5, "float"),   # múltiplo de ATR(20) para salida anticipada
}


def indicators(df, hora_ini, ret_thr, hold_bars, tp_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_20 = tr.rolling(window=20, min_periods=20).mean()

    # Retorno acumulado de la sesión asiática: desde la primera barra del
    # día calendario (00:00 UTC) hasta la barra actual. groupby+transform
    # usa solo el primer valor del propio día, que siempre es anterior o
    # igual en el tiempo a la barra evaluada -> no hay fuga de futuro.
    day = df.index.normalize()
    first_close_of_day = close.groupby(day).transform("first")
    asian_ret = close / first_close_of_day - 1.0

    hour = pd.Series(df.index.hour, index=df.index, dtype=float)
    dow = pd.Series(df.index.dayofweek, index=df.index, dtype=float)

    out = pd.DataFrame(
        {
            "atr_20": atr_20,
            "asian_ret": asian_ret,
            "hour": hour,
            "dow": dow,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_ini, ret_thr, hold_bars, tp_atr):
    ind = indicators(df, hora_ini, ret_thr, hold_bars, tp_atr)

    dow_ok = ind["dow"].isin([1, 2, 3])          # martes, miercoles, jueves
    hour_ok = ind["hour"] == float(hora_ini)      # arranque de Londres
    ret_ok = ind["asian_ret"] <= ret_thr          # sesión asiática floja/negativa

    raw_entries = (dow_ok & hour_ok & ret_ok).fillna(False).to_numpy()

    close = df["close"].to_numpy()
    atr_arr = ind["atr_20"].to_numpy()
    n = len(df)

    entries_out = np.zeros(n, dtype=bool)
    exits_out = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    bars_in_pos = 0

    for i in range(n):
        if in_pos:
            bars_in_pos += 1
            gain = close[i] - entry_price
            atr_i = atr_arr[i]
            tp_level = tp_atr * atr_i if not np.isnan(atr_i) else np.inf
            if gain >= tp_level or bars_in_pos >= hold_bars:
                exits_out[i] = True
                in_pos = False
        else:
            if raw_entries[i]:
                entries_out[i] = True
                in_pos = True
                entry_price = close[i]
                bars_in_pos = 0

    entries = pd.Series(entries_out, index=df.index)
    exits = pd.Series(exits_out, index=df.index)
    return entries, exits