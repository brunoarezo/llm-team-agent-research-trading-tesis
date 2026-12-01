import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_std": (10, 60, "int"),
    "k": (1.0, 4.0, "float"),
    "n_dia": (2, 10, "int"),
    "k_dia": (1.0, 4.0, "float"),
    "hold_bars": (2, 12, "int"),
}

# Constantes fijas (no libres): hora de Londres en la que arranca la barra
# horaria que contiene el fixing de la tarde (15:00 Londres) y parametros
# del stop en ATR. No forman parte del contrato porque no son variables
# de optimizacion, solo convenciones de la estrategia.
FIX_HOUR = 15
N_ATR = 14
STOP_ATR_MULT = 1.5


def indicators(df, n_std, k, n_dia, k_dia, hold_bars):
    idx = df.index
    mask_fix = pd.Series(idx.hour == FIX_HOUR, index=idx)

    ret_barra = (df["close"] - df["open"]) / df["open"]
    # retorno de la barra de fixing B (NaN fuera de esa barra)
    r_fix = ret_barra.where(mask_fix)

    # desviacion tipica de r_fix sobre las n_std observaciones diarias
    # PREVIAS de esa MISMA barra horaria (shift(1) excluye el dia actual,
    # sin fuga de informacion futura)
    r_fix_dias = r_fix.dropna()
    s_dias = r_fix_dias.rolling(n_std, min_periods=n_std).std().shift(1)
    s = pd.Series(np.nan, index=idx)
    s.loc[r_fix_dias.index] = s_dias
    s = s.ffill()

    # retorno acumulado de las n_dia barras PREVIAS a la barra de fixing,
    # dentro del mismo dia, sin incluir la propia barra B (shift(1))
    dia = pd.Series(idx.normalize(), index=idx)
    log_ret = np.log(df["close"]).diff()
    cumret_nd = log_ret.groupby(dia).transform(
        lambda s_: s_.rolling(n_dia, min_periods=n_dia).sum()
    )
    cumret_prev = cumret_nd.shift(1)
    # invalidar si la barra anterior pertenece a otro dia (cruce de sesion)
    dia_prev = dia.shift(1)
    cumret_prev = cumret_prev.where(dia_prev == dia)

    # nivel de la barra B (maximo/minimo) propagado hacia adelante hasta
    # la siguiente barra de fixing
    b_high = df["high"].where(mask_fix).ffill()
    b_low = df["low"].where(mask_fix).ffill()

    # ATR causal de N_ATR barras, valor vigente en la barra B propagado
    # hacia adelante
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift(1)).abs(),
            (df["low"] - df["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(N_ATR, min_periods=N_ATR).mean()
    atr_en_fix = atr.where(mask_fix).ffill()

    out = pd.DataFrame(index=idx)
    out["mask_fix"] = mask_fix
    out["r_fix"] = r_fix
    out["s"] = s
    out["cumret_prev_ndia"] = cumret_prev
    out["b_high"] = b_high
    out["b_low"] = b_low
    out["atr_en_fix"] = atr_en_fix
    return out


def generate_signals(df, n_std, k, n_dia, k_dia, hold_bars):
    ind = indicators(df, n_std, k, n_dia, k_dia, hold_bars)
    idx = df.index
    n = len(idx)

    concesion_venta_anormal = ind["r_fix"] < (-k * ind["s"])
    dia_ya_bajista = ind["cumret_prev_ndia"] < (-k_dia * ind["s"])

    senal_en_fix = (
        ind["mask_fix"]
        & concesion_venta_anormal.fillna(False)
        & ~dia_ya_bajista.fillna(False)
    )

    # la entrada se ejecuta en la apertura de la barra SIGUIENTE a B
    entries = senal_en_fix.shift(1).fillna(False)

    close = df["close"].to_numpy()
    entries_arr = entries.to_numpy()
    b_high_arr = ind["b_high"].to_numpy()
    b_low_arr = ind["b_low"].to_numpy()
    atr_arr = ind["atr_en_fix"].to_numpy()

    exits_arr = np.zeros(n, dtype=bool)
    en_posicion = False
    barras_en_pos = 0
    entrada_b_high = np.nan
    entrada_b_low = np.nan
    entrada_atr = np.nan

    for i in range(n):
        if en_posicion:
            barras_en_pos += 1
            objetivo_alcanzado = close[i] > entrada_b_high
            stop_nivel = entrada_b_low - STOP_ATR_MULT * entrada_atr
            stop_alcanzado = close[i] < stop_nivel
            tiempo_agotado = barras_en_pos >= hold_bars
            if objetivo_alcanzado or stop_alcanzado or tiempo_agotado:
                exits_arr[i] = True
                en_posicion = False
                barras_en_pos = 0
        else:
            if entries_arr[i]:
                en_posicion = True
                barras_en_pos = 0
                entrada_b_high = b_high_arr[i]
                entrada_b_low = b_low_arr[i]
                entrada_atr = atr_arr[i]

    exits = pd.Series(exits_arr, index=idx)

    return entries, exits