import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "act_mult": (1.2, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df_a, df_b, ventana, umbral_z, z_exit, act_mult, hold_max):
    """
    df_a = nzdusd, df_b = audusd (barras 4h cerradas).
    Devuelve el spread log-ratio, su z-score y la actividad relativa
    (volumen de tics respecto a su mediana móvil) de cada pata.
    """
    idx = df_a.index.intersection(df_b.index)
    a = df_a.loc[idx]
    b = df_b.loc[idx]

    log_ratio = np.log(a["close"]) - np.log(b["close"])
    media = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desvio = log_ratio.rolling(ventana, min_periods=ventana).std()
    zscore = (log_ratio - media) / desvio

    vol_med_a = a["volume"].rolling(ventana, min_periods=ventana).median()
    vol_med_b = b["volume"].rolling(ventana, min_periods=ventana).median()
    actividad_nzdusd = a["volume"] / vol_med_a
    actividad_audusd = b["volume"] / vol_med_b

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = log_ratio
    out["media"] = media
    out["desvio"] = desvio
    out["zscore"] = zscore
    out["actividad_nzdusd"] = actividad_nzdusd
    out["actividad_audusd"] = actividad_audusd
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, z_exit, act_mult, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_z, z_exit, act_mult, hold_max)
    idx = ind.index

    z = ind["zscore"]
    act_a = ind["actividad_nzdusd"]
    act_b = ind["actividad_audusd"]

    # Spread barato: nzdusd sobreactivo, audusd no -> flujo idiosincrático en el kiwi.
    cond_long_entry = (z < -umbral_z) & (act_a > act_mult) & (act_b <= act_mult)
    # Spread caro: divergencia simétrica -> ahora audusd es la pata sobreactiva.
    cond_short_entry = (z > umbral_z) & (act_b > act_mult) & (act_a <= act_mult)
    cond_exit_z = z.abs() < z_exit

    cl = cond_long_entry.to_numpy()
    cs = cond_short_entry.to_numpy()
    cex = cond_exit_z.to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    position = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    bars_in_trade = 0

    for i in range(n):
        if position == 0:
            if bool(cl[i]):
                entradas_largo[i] = True
                position = 1
                bars_in_trade = 0
            elif bool(cs[i]):
                entradas_corto[i] = True
                position = -1
                bars_in_trade = 0
        else:
            bars_in_trade += 1
            salir = bool(cex[i]) or bars_in_trade >= hold_max
            if salir:
                if position == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                position = 0
                bars_in_trade = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto