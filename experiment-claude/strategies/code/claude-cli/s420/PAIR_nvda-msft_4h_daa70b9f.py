import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "z_window": (20, 150, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.0, 1.0, "float"),
    "hold_max": (4, 30, "int"),
    "vol_floor_pct": (0.0, 0.5, "float"),
}


def indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max, vol_floor_pct):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(window=z_window, min_periods=z_window).mean()
    desvio = log_spread.rolling(window=z_window, min_periods=z_window).std()

    z = (log_spread - media) / desvio

    vol_rank = desvio.rolling(window=z_window, min_periods=z_window).apply(
        lambda x: pd.Series(x).rank(pct=True).iloc[-1], raw=False
    )

    out = pd.DataFrame(index=idx)
    out["log_spread"] = log_spread
    out["media"] = media
    out["desvio"] = desvio
    out["z"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, z_window, z_entrada, z_salida, hold_max, vol_floor_pct):
    ind = indicators(df_a, df_b, z_window, z_entrada, z_salida, hold_max, vol_floor_pct)
    z = ind["z"]
    vol_rank = ind["vol_rank"]

    valido = z.notna() & vol_rank.notna() & (vol_rank >= vol_floor_pct)

    entradas_largo = valido & (z < -z_entrada)
    entradas_corto = valido & (z > z_entrada)

    salida_reversion_largo = z.notna() & (z.abs() < z_salida)
    salida_reversion_corto = salida_reversion_largo.copy()

    n = len(z)
    idx = z.index
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ent_l = entradas_largo.values
    ent_c = entradas_corto.values
    sal_rev = salida_reversion_largo.values
    out_l = salidas_largo.values
    out_c = salidas_corto.values
    in_l = entradas_largo.copy().values
    in_c = entradas_corto.copy().values

    for i in range(n):
        if en_largo:
            barras_en_pos += 1
            if sal_rev[i] or barras_en_pos >= hold_max:
                out_l[i] = True
                en_largo = False
                barras_en_pos = 0
                in_l[i] = False
            else:
                in_l[i] = False
        if en_corto:
            barras_en_pos_c = barras_en_pos
        if en_corto:
            pass

    # Reinicio: manejar largo y corto por separado con sus propios contadores
    en_largo = False
    en_corto = False
    hold_l = 0
    hold_c = 0
    out_l = np.zeros(n, dtype=bool)
    out_c = np.zeros(n, dtype=bool)
    fin_l = np.zeros(n, dtype=bool)
    fin_c = np.zeros(n, dtype=bool)

    for i in range(n):
        entra_l = bool(ent_l[i])
        entra_c = bool(ent_c[i])
        rev = bool(sal_rev[i])

        if en_largo:
            hold_l += 1
            if rev or hold_l >= hold_max:
                out_l[i] = True
                en_largo = False
                hold_l = 0
                entra_l = False
        if en_corto:
            hold_c += 1
            if rev or hold_c >= hold_max:
                out_c[i] = True
                en_corto = False
                hold_c = 0
                entra_c = False

        # No abrir nueva posición en la misma barra si ya hay una abierta
        if not en_largo and not en_corto:
            if entra_l and not entra_c:
                en_largo = True
                hold_l = 0
                fin_l[i] = True
            elif entra_c and not entra_l:
                en_corto = True
                hold_c = 0
                fin_c[i] = True

    entradas_largo_final = pd.Series(fin_l, index=idx)
    salidas_largo_final = pd.Series(out_l, index=idx)
    entradas_corto_final = pd.Series(fin_c, index=idx)
    salidas_corto_final = pd.Series(out_c, index=idx)

    return (
        entradas_largo_final,
        salidas_largo_final,
        entradas_corto_final,
        salidas_corto_final,
    )