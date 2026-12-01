import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "umbral_caida": (0.5, 2.5, "float"),
    "mult_tics": (1.1, 3.0, "float"),
    "vent_atr": (10, 60, "int"),
    "hold_bars": (2, 8, "int"),
}


def indicators(df, umbral_caida, mult_tics, vent_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)

    atr = tr.rolling(vent_atr, min_periods=vent_atr).mean()

    ret_bar = (close - open_) / atr.replace(0, np.nan)

    vol_mediana = volume.rolling(vent_atr, min_periods=vent_atr).median()
    vol_ratio = volume / vol_mediana.replace(0, np.nan)

    rango_barra = high - low

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_bar_atr"] = ret_bar
    out["vol_ratio"] = vol_ratio
    out["rango_barra"] = rango_barra
    return out


def generate_signals(df, umbral_caida, mult_tics, vent_atr, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    ind = indicators(df, umbral_caida, mult_tics, vent_atr, hold_bars)
    ret_bar_atr = ind["ret_bar_atr"]
    vol_ratio = ind["vol_ratio"]
    rango_barra = ind["rango_barra"]

    idx = df.index
    n = len(idx)

    dias = pd.Series(idx.date, index=idx)
    es_ultima_del_dia = dias != dias.shift(-1)
    # la ultima barra del dia no se conoce hacia adelante sin usar futuro del propio dia marcador,
    # pero esto es un criterio de calendario (sesion), no de valor de precio futuro: es seguro,
    # ya que depende solo de la marca temporal de la barra siguiente, conocida de antemano (horario fijo de sesion).

    # Condicion de barra A: caida fuerte + expansion de tics
    cond_A = (ret_bar_atr < -umbral_caida) & (vol_ratio > mult_tics)

    # Barra B es la siguiente a A: cierre_B >= low_A y rango_B < rango_A
    low_A = low.shift(1)
    high_A = high.shift(1)
    rango_A = rango_barra.shift(1)
    cond_A_prev = cond_A.shift(1).fillna(False)

    cond_B = cond_A_prev & (close >= low_A) & (rango_barra < rango_A)

    # Entrada en apertura de la barra posterior a B -> señal se marca en la barra B
    # para que la ejecucion ocurra en la apertura de la barra siguiente (t+1 open),
    # consistente con backtest estandar de entries en open de la proxima barra.
    entradas = cond_B.fillna(False)

    # No entrar si B es la ultima barra de la sesion (no habria barra siguiente dentro de sesion)
    entradas = entradas & (~es_ultima_del_dia)

    entradas = entradas.astype(bool)

    # Niveles de referencia de A para la salida (A es la barra B.shift(1)... en realidad A = B-1)
    max_A_para_salida = high_A
    min_A_para_salida = low_A

    salidas = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entradas.values)
    dias_arr = dias.values

    for pos_B in entry_positions:
        pos_entry = pos_B + 1  # barra donde se entra (apertura)
        if pos_entry >= n:
            continue
        max_A = max_A_para_salida.iloc[pos_B]
        min_A = min_A_para_salida.iloc[pos_B]
        dia_entry = dias_arr[pos_entry]

        exit_pos = None
        for h in range(1, hold_bars + 1):
            pos_i = pos_entry + h - 1
            if pos_i >= n:
                exit_pos = min(pos_i, n - 1)
                break
            c_i = close.iloc[pos_i]
            l_i = low.iloc[pos_i]

            if c_i > max_A:
                exit_pos = pos_i
                break
            if l_i < min_A:
                exit_pos = pos_i
                break
            if dias_arr[pos_i] != dia_entry:
                exit_pos = pos_i
                break
            if h == hold_bars:
                exit_pos = pos_i
                break

        if exit_pos is not None:
            salidas.iloc[exit_pos] = True

    return entradas, salidas