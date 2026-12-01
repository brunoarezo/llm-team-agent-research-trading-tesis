import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (15, 23, "int"),
    "n_barras": (2, 6, "int"),
    "umbral_sigma": (0.3, 2.5, "float"),
    "ventana_vol": (30, 300, "int"),
    "hold_bars": (1, 5, "int"),
}


def _prev_day_return(df):
    # Retorno del día hábil anterior, ya cerrado, usando close diario a cierre
    # de sesión (último valor de cada fecha calendario).
    dates = df.index.normalize()
    daily_close = df["close"].groupby(dates).last()
    daily_ret = daily_close.pct_change()
    # Mapear ese retorno diario (ya conocido al inicio del día) a cada barra
    # del día siguiente mediante shift(1): el retorno asignado al día d es el
    # del día d-1, totalmente materializado antes de que empiece el día d.
    daily_ret_shifted = daily_ret.shift(1)
    mapped = dates.map(daily_ret_shifted)
    return pd.Series(mapped, index=df.index)


def indicators(df, hora_entrada, n_barras, umbral_sigma, ventana_vol, hold_bars):
    close = df["close"]
    ret_1b = close.pct_change()

    # Retorno acumulado de las ultimas n_barras barras cerradas (sin incluir
    # información futura: usa solo valores hasta la barra actual).
    cum_ret_n = close.pct_change(n_barras)

    # Desviación típica de retornos de 1 barra sobre ventana_vol barras,
    # calculada con datos pasados únicamente (rolling estándar, no centrado).
    vol = ret_1b.rolling(ventana_vol, min_periods=ventana_vol).std()

    # Retorno del día previo, ya cerrado y materializado.
    prev_day_ret = _prev_day_return(df)

    z_score = cum_ret_n / vol.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["ret_1b"] = ret_1b
    out["cum_ret_n"] = cum_ret_n
    out["vol"] = vol
    out["prev_day_ret"] = prev_day_ret
    out["z_score"] = z_score
    out["hour"] = df.index.hour
    return out


def generate_signals(df, hora_entrada, n_barras, umbral_sigma, ventana_vol, hold_bars):
    ind = indicators(df, hora_entrada, n_barras, umbral_sigma, ventana_vol, hold_bars)

    cond_prev_day = ind["prev_day_ret"] < 0
    cond_tramo_final = ind["hour"] == hora_entrada
    cond_debilidad = ind["z_score"] < -umbral_sigma

    valid = ind["vol"].notna() & ind["cum_ret_n"].notna() & ind["prev_day_ret"].notna()

    entries = cond_prev_day & cond_tramo_final & cond_debilidad & valid
    entries = entries.fillna(False)

    # Salida: hold_bars barras después de cada entrada.
    n = len(df)
    entry_idx = np.flatnonzero(entries.to_numpy())
    exit_arr = np.zeros(n, dtype=bool)
    for i in entry_idx:
        j = i + hold_bars
        if j < n:
            exit_arr[j] = True
    exits = pd.Series(exit_arr, index=df.index)

    return entries, exits