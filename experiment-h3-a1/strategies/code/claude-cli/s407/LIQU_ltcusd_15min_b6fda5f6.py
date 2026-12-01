import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_actividad": (24, 240, "int"),
    "umbral_tics": (0.3, 0.9, "float"),
    "barras_caida": (2, 12, "int"),
    "mult_sigma": (1.0, 3.5, "float"),
    "hold_bars": (2, 24, "int"),
}


def indicators(df, ventana_actividad, umbral_tics, barras_caida, mult_sigma, hold_bars):
    close = df["close"]
    low = df["low"]
    volume = df["volume"]

    # Normalizacion de actividad: volumen actual sobre su mediana rolling,
    # desplazada una barra para no usar la propia barra en su norma.
    vol_median = volume.rolling(ventana_actividad, min_periods=ventana_actividad).median()
    vol_norm = (volume / vol_median).shift(1)

    # Volatilidad propia del activo (retornos log), rolling y desplazada una barra.
    log_ret = np.log(close / close.shift(1))
    sigma = log_ret.rolling(ventana_actividad, min_periods=ventana_actividad).std().shift(1)

    # Retorno acumulado de las ultimas barras_caida barras ya cerradas
    # (incluye la barra actual, que ya esta cerrada en el momento de decidir).
    ret_tramo = close / close.shift(barras_caida) - 1.0

    umbral_caida = -mult_sigma * sigma * math.sqrt(barras_caida)

    out = pd.DataFrame(index=df.index)
    out["vol_norm"] = vol_norm
    out["sigma"] = sigma
    out["ret_tramo"] = ret_tramo
    out["umbral_caida"] = umbral_caida
    out["close_over_low"] = close - low
    return out


def generate_signals(df, ventana_actividad, umbral_tics, barras_caida, mult_sigma, hold_bars):
    ind = indicators(df, ventana_actividad, umbral_tics, barras_caida, mult_sigma, hold_bars)

    vol_norm = ind["vol_norm"]
    sigma = ind["sigma"]
    ret_tramo = ind["ret_tramo"]
    close = df["close"]
    low = df["low"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_price = None
    entry_sigma = None
    bars_since_entry = 0

    for i in range(n):
        vn = vol_norm.iloc[i]
        sg = sigma.iloc[i]
        rt = ret_tramo.iloc[i]
        c = close.iloc[i]
        l = low.iloc[i]

        if not in_position:
            if pd.notna(vn) and pd.notna(sg) and pd.notna(rt) and sg > 0.0:
                cond_a = vn < umbral_tics
                cond_b = rt < (-mult_sigma * sg * math.sqrt(barras_caida))
                cond_c = c > l
                if cond_a and cond_b and cond_c:
                    entries.iloc[i] = True
                    in_position = True
                    entry_price = c
                    entry_sigma = sg
                    bars_since_entry = 0
        else:
            bars_since_entry += 1
            ret_since_entry = c / entry_price - 1.0

            cond_exit_time = bars_since_entry >= hold_bars
            cond_exit_profit = (entry_sigma is not None) and (ret_since_entry > mult_sigma * entry_sigma)
            cond_exit_liquidity = pd.notna(vn) and (vn > 1.0)

            if cond_exit_time or cond_exit_profit or cond_exit_liquidity:
                exits.iloc[i] = True
                in_position = False
                entry_price = None
                entry_sigma = None
                bars_since_entry = 0

    return entries, exits