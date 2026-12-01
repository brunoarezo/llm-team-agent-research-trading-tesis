import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_inicio": (10, 15, "int"),
    "ventana_horas": (1, 5, "int"),
    "num_dias": (1, 3, "int"),
    "hold_bars": (1, 8, "int"),
    "stop_atr": (0.5, 4.0, "float"),
}


def _atr14(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(14).mean()


def _ret_sesion_previa(df):
    # Cierre de cada sesion (dia) completa.
    date = df.index.normalize()
    daily_close = df["close"].groupby(date).last()
    # Retorno de la sesion t respecto a la sesion t-1: solo se conoce
    # AL CIERRE de la sesion t (no dentro de ella).
    daily_ret = daily_close.pct_change()
    # Para cualquier barra de la sesion t, lo unico ya cerrado y disponible
    # es el retorno de la sesion t-1 (que cerro por completo antes de que
    # empezara t). Desplazamos un dia entero a nivel de sesion, no de barra.
    prev_session_ret = daily_ret.shift(1)
    return pd.Series(date, index=df.index).map(prev_session_ret)


def indicators(df, hora_inicio, ventana_horas, num_dias, hold_bars, stop_atr):
    atr = _atr14(df)
    ret_sesion_previa = _ret_sesion_previa(df)
    hour = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)  # lunes=0 ... viernes=4

    in_window = ((hour >= hora_inicio) & (hour < hora_inicio + ventana_horas)).astype(float)
    in_days = (dow < num_dias).astype(float)

    out = pd.DataFrame(index=df.index)
    out["atr14"] = atr
    out["ret_sesion_previa"] = ret_sesion_previa
    out["hour"] = hour.astype(float)
    out["dow"] = dow.astype(float)
    out["in_window"] = in_window
    out["in_days"] = in_days
    return out


def generate_signals(df, hora_inicio, ventana_horas, num_dias, hold_bars, stop_atr):
    ind = indicators(df, hora_inicio, ventana_horas, num_dias, hold_bars, stop_atr)
    atr = ind["atr14"]
    ret_sesion_previa = ind["ret_sesion_previa"]
    in_window = ind["in_window"] > 0.5
    in_days = ind["in_days"] > 0.5

    # NaN en ret_sesion_previa (primeras sesiones del historico) se
    # descartan automaticamente por la comparacion (NaN <= 0 -> False).
    raw_entry = (in_window & in_days & (ret_sesion_previa <= 0.0)).fillna(False)

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    low = df["low"].values
    close = df["close"].values
    atr_vals = atr.values
    raw_entry_vals = raw_entry.values

    in_position = False
    bars_held = 0
    stop_level = -np.inf

    for i in range(n):
        if in_position:
            bars_held += 1
            hit_stop = low[i] < stop_level
            hit_time = bars_held >= hold_bars
            if hit_stop or hit_time:
                exits[i] = True
                in_position = False
                bars_held = 0
                stop_level = -np.inf
            continue

        if raw_entry_vals[i] and not np.isnan(atr_vals[i]):
            entries[i] = True
            in_position = True
            bars_held = 0
            stop_level = low[i] - stop_atr * atr_vals[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits