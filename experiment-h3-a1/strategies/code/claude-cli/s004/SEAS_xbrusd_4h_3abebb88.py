import pandas as pd
import numpy as np

PARAM_SPACE = {
    "atr_len": (5, 30, "int"),
    "vol_cap": (1.0, 3.0, "float"),
    "stop_atr": (1.0, 5.0, "float"),
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)  # información pasada, permitida
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_len, vol_cap, stop_atr):
    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_median100 = atr.rolling(100, min_periods=20).median()
    vol_ratio = atr / atr_median100
    vol_cap_threshold = vol_cap * atr_median100
    stop_distance = stop_atr * atr  # distancia de stop en unidades de precio

    out = pd.DataFrame(
        {
            "true_range": tr,
            "atr": atr,
            "atr_median100": atr_median100,
            "vol_ratio": vol_ratio,
            "vol_cap_threshold": vol_cap_threshold,
            "stop_distance": stop_distance,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_len, vol_cap, stop_atr):
    close = df["close"]

    tr = _true_range(df)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    atr_median100 = atr.rolling(100, min_periods=20).median()

    dow = pd.Series(df.index.dayofweek, index=df.index)   # lunes=0 ... domingo=6
    hour = pd.Series(df.index.hour, index=df.index)

    # Última barra completa del jueves: día==jueves y hora dentro del tramo
    # final de la rejilla horaria del día (robusto a distintos offsets de
    # inicio de sesión en el proveedor de datos de 4h).
    is_last_thursday_bar = (dow == 3) & (hour >= 20)

    # Filtro de volatilidad: ATR medio reciente no debe superar vol_cap veces
    # su mediana de las últimas 100 barras.
    vol_ok = atr <= (vol_cap * atr_median100)

    entry_candidate = is_last_thursday_bar & vol_ok & atr.notna() & atr_median100.notna()

    # Primera barra tras el hueco de fin de semana: la barra anterior fue
    # viernes y la actual ya no lo es (cubre el caso de festivo el lunes,
    # ya que entonces la siguiente barra disponible tras el viernes cae
    # directamente en martes o el día que corresponda).
    prev_dow = dow.shift(1)
    weekend_gap_exit = (prev_dow == 4) & (dow != 4)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    entry_candidate_arr = entry_candidate.to_numpy()
    weekend_gap_exit_arr = weekend_gap_exit.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    in_position = False
    entry_price = np.nan
    entry_atr = np.nan

    for i in range(n):
        if not in_position:
            if entry_candidate_arr[i]:
                entries[i] = True
                in_position = True
                entry_price = close_arr[i]
                entry_atr = atr_arr[i]
        else:
            cum_ret = (close_arr[i] - entry_price) / entry_price
            stop_level = -stop_atr * (entry_atr / entry_price) if entry_price else -np.inf
            hit_stop = cum_ret < stop_level
            if weekend_gap_exit_arr[i] or hit_stop:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits