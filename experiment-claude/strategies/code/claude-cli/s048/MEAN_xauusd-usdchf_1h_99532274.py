import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_bars": (2, 12, "int"),
    "chf_umbral": (1.0, 3.5, "float"),
    "vol_win": (20, 200, "int"),
    "hold_bars": (2, 24, "int"),
    "tp": (0.002, 0.02, "float"),
}


def indicators(df_a, df_b, n_bars, chf_umbral, vol_win, hold_bars, tp):
    # df_a = xauusd, df_b = usdchf
    ret_chf = df_b["close"].pct_change(n_bars)
    ret_gold = df_a["close"].pct_change(n_bars)

    # Distribución de retornos de n_bars barras de usdchf, medida con
    # retornos de 1 barra para no solapar en exceso la ventana de vol.
    ret_chf_1 = df_b["close"].pct_change(1)
    vol_chf = ret_chf_1.rolling(vol_win, min_periods=vol_win).std()
    vol_chf_nbars = vol_chf * math.sqrt(n_bars)

    z_chf = ret_chf / vol_chf_nbars.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["ret_chf_nbars"] = ret_chf
    out["ret_gold_nbars"] = ret_gold
    out["vol_chf_nbars"] = vol_chf_nbars
    out["z_chf"] = z_chf
    out["chf_umbral"] = chf_umbral
    return out


def generate_signals(df_a, df_b, n_bars, chf_umbral, vol_win, hold_bars, tp):
    ind = indicators(df_a, df_b, n_bars, chf_umbral, vol_win, hold_bars, tp)

    z_chf = ind["z_chf"]
    ret_gold = ind["ret_gold_nbars"]

    condicion_franco_fuerte = z_chf < -chf_umbral
    condicion_oro_rezagado = ret_gold <= 0.0

    entradas_largo = (condicion_franco_fuerte & condicion_oro_rezagado).fillna(False)

    n = len(df_a)
    salidas_largo = pd.Series(False, index=df_a.index)

    entry_price = None
    bars_in_trade = 0
    in_position = False
    close_a = df_a["close"].values
    entradas_largo_vals = entradas_largo.values
    salidas_largo_vals = np.zeros(n, dtype=bool)

    for i in range(n):
        if in_position:
            bars_in_trade += 1
            trade_ret = (close_a[i] / entry_price) - 1.0
            if bars_in_trade >= hold_bars or trade_ret >= tp:
                salidas_largo_vals[i] = True
                in_position = False
                entry_price = None
                bars_in_trade = 0
        else:
            if entradas_largo_vals[i]:
                in_position = True
                entry_price = close_a[i]
                bars_in_trade = 0

    salidas_largo = pd.Series(salidas_largo_vals, index=df_a.index)

    # Estrategia solo-largo: nunca hay corto.
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    # Garantizar exclusividad: una entrada largo no puede coincidir con
    # una salida largo generada por una posición previa en la misma barra
    # (si ambas se dieran, se prioriza la salida y se descarta la entrada
    # simultánea para evitar solapamientos ambiguos).
    solapadas = entradas_largo & salidas_largo
    if solapadas.any():
        entradas_largo = entradas_largo & ~solapadas

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto