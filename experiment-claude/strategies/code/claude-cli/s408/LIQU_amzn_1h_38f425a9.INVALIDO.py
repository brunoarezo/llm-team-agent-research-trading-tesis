import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_debilidad": (0.001, 0.012, "float"),
    "umbral_pos": (0.1, 0.5, "float"),
    "hold_bars": (1, 4, "int"),
    "take_atr": (0.5, 3.0, "float"),
}


def _day_key(df):
    # Clave de día (fecha calendario) para agrupar las barras de 1h de cada sesión.
    idx = df.index
    if hasattr(idx, "date"):
        return pd.Series(idx.date, index=idx)
    return pd.Series(pd.to_datetime(idx).date, index=idx)


def indicators(df, umbral_debilidad, umbral_pos, hold_bars, take_atr):
    day = _day_key(df)

    day_open = df.groupby(day)["open"].transform("first")

    # Valores de la barra anterior DENTRO del mismo día (NaN en la primera barra del día).
    prev_close_in_day = df.groupby(day)["close"].shift(1)
    low_shift = df.groupby(day)["low"].shift(1)
    high_shift = df.groupby(day)["high"].shift(1)

    # Min/max acumulados usando solo barras ya cerradas (shift(1) + cummin/cummax dentro del día).
    cummin_low = low_shift.groupby(day).cummin()
    cummax_high = high_shift.groupby(day).cummax()

    ret_dia = prev_close_in_day / day_open - 1.0

    rango = cummax_high - cummin_low
    pos_rango = (prev_close_in_day - cummin_low) / rango
    pos_rango = pos_rango.where(rango > 0)

    # Cuenta de barras ya transcurridas dentro del día (0 en la primera barra).
    cumcount = df.groupby(day).cumcount()
    # Distancia hasta el final del día: 0 en la última barra de la sesión.
    cumcount_desc = df.groupby(day).cumcount(ascending=False)
    is_last_bar = (cumcount_desc == 0).astype(float)
    has_prev_bar = (cumcount >= 1).astype(float)

    # ATR(14) causal: solo usa el cierre previo y rango de las barras ya cerradas.
    prev_close_all = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close_all).abs(),
            (df["low"] - prev_close_all).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr14 = tr.rolling(14, min_periods=14).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_dia"] = ret_dia
    out["pos_rango"] = pos_rango
    out["is_last_bar"] = is_last_bar
    out["has_prev_bar"] = has_prev_bar
    out["atr14"] = atr14
    return out


def generate_signals(df, umbral_debilidad, umbral_pos, hold_bars, take_atr):
    ind = indicators(df, umbral_debilidad, umbral_pos, hold_bars, take_atr)

    ret_dia = ind["ret_dia"]
    pos_rango = ind["pos_rango"]
    is_last_bar = ind["is_last_bar"] > 0.5
    has_prev_bar = ind["has_prev_bar"] > 0.5
    atr14 = ind["atr14"]

    cond_debilidad = ret_dia < -umbral_debilidad
    cond_pos = pos_rango < umbral_pos

    entries = (
        is_last_bar
        & has_prev_bar
        & cond_debilidad.fillna(False)
        & cond_pos.fillna(False)
    )
    entries = entries.fillna(False)

    n = len(df)
    open_ = df["open"].to_numpy(dtype=float)
    high = df["high"].to_numpy(dtype=float)
    atr_arr = atr14.to_numpy(dtype=float)
    entries_arr = entries.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_pos = False
    entry_price = 0.0
    entry_atr = np.nan
    bars_since_entry = 0

    hold_bars_i = int(round(hold_bars))

    for i in range(n):
        if in_pos:
            bars_since_entry += 1
            hit_tp = (not np.isnan(entry_atr)) and (
                (high[i] - entry_price) > take_atr * entry_atr
            )
            hit_hold = bars_since_entry >= hold_bars_i
            if hit_tp or hit_hold:
                exits_arr[i] = True
                in_pos = False

        if (not in_pos) and entries_arr[i]:
            in_pos = True
            entry_price = open_[i]
            entry_atr = atr_arr[i]
            bars_since_entry = 0

    # Si queda una posición abierta al final de la serie, se cierra en la última barra.
    if in_pos:
        exits_arr[n - 1] = True

    exits = pd.Series(exits_arr, index=df.index)

    return entries, exits