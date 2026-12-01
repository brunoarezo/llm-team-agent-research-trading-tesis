import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_inicio": (0, 23, "int"),      # hora UTC de inicio de la ventana asiática
    "ventana_horas": (2, 10, "int"),    # duración de la ventana asiática, en horas
    "pctl_vol": (0.05, 0.5, "float"),   # percentil de volumen de tics considerado "bajo"
    "k_sigma": (0.3, 2.5, "float"),     # nº de sigmas mínimo del retorno negativo
    "hold_bars": (1, 16, "int"),        # barras hasta la salida por tiempo fijo
}


def _in_asian_window(hour, hora_inicio, ventana_horas):
    hora_inicio = int(hora_inicio) % 24
    ventana_horas = int(ventana_horas) % 24
    if ventana_horas == 0:
        ventana_horas = 24
    fin = (hora_inicio + ventana_horas) % 24
    if hora_inicio < fin:
        return (hour >= hora_inicio) & (hour < fin)
    else:
        return (hour >= hora_inicio) | (hour < fin)


def indicators(df, hora_inicio, ventana_horas, pctl_vol, k_sigma, hold_bars):
    close = df["close"]
    volume = df["volume"]
    hour = pd.Series(df.index.hour, index=df.index)

    # (1) ventana horaria de sesión asiática
    in_window = _in_asian_window(hour, hora_inicio, ventana_horas).astype(int)

    # (2) volumen de tics de la barra vs. percentil de las últimas 100 barras
    #     DE LA MISMA HORA DEL DÍA (excluyendo la propia barra: shift(1) antes de rolling)
    vol_thresh = volume.groupby(hour).transform(
        lambda s: s.shift(1).rolling(100, min_periods=20).quantile(pctl_vol)
    )
    vol_ratio = volume / vol_thresh  # <1 => volumen anormalmente bajo

    # (3) retorno de la barra y su magnitud en desviaciones típicas,
    #     usando solo información de las 100 barras previas (shift(1) tras rolling)
    ret = close.pct_change()
    roll_std_prev = ret.rolling(100, min_periods=20).std().shift(1)
    ret_z = ret / roll_std_prev.replace(0.0, np.nan)  # negativo y grande en magnitud => dip de liquidez

    out = pd.DataFrame(index=df.index)
    out["hour"] = hour
    out["in_window"] = in_window
    out["volume"] = volume
    out["vol_thresh"] = vol_thresh
    out["vol_ratio"] = vol_ratio
    out["ret"] = ret
    out["roll_std_prev"] = roll_std_prev
    out["ret_z"] = ret_z
    return out


def generate_signals(df, hora_inicio, ventana_horas, pctl_vol, k_sigma, hold_bars):
    ind = indicators(df, hora_inicio, ventana_horas, pctl_vol, k_sigma, hold_bars)

    ventana_ok = ind["in_window"] == 1
    vol_bajo = ind["vol_ratio"] < 1.0
    caida_extrema = ind["ret_z"] < -float(k_sigma)  # implica ret<0 y |ret|>k_sigma*std

    raw_signal = (ventana_ok & vol_bajo & caida_extrema).fillna(False)

    # Todas las condiciones se calculan sobre la barra ya cerrada; se desplazan
    # una barra antes de combinarse en la entrada para no usar información futura.
    entries = raw_signal.shift(1).fillna(False).astype(bool)

    hold_bars = int(hold_bars)
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits