import numpy as np
import pandas as pd

PARAM_SPACE = {
    "lookback": (60, 240, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_stats(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    r = log_a - log_b
    media = r.rolling(lookback, min_periods=lookback).mean()
    desv = r.rolling(lookback, min_periods=lookback).std()
    z = (r - media) / desv.replace(0.0, np.nan)
    return r, media, desv, z


def indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max):
    r, media, desv, z = _spread_stats(df_a, df_b, lookback)

    idx = df_a.index.intersection(df_b.index)
    r = r.reindex(idx)
    media = media.reindex(idx)
    desv = desv.reindex(idx)
    z = z.reindex(idx)

    hora = pd.Series(idx.hour, index=idx)

    out = pd.DataFrame(index=idx)
    out["spread"] = r
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["hora_cierre"] = hora
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, stop_z, hold_max)
    idx = ind.index

    z = ind["z"]
    desv = ind["desv"]

    # Ventana de Londres fija: horas de cierre [7, 11) UTC, donde ambas
    # patas (AUD y JPY) tienen liquidez simultánea.
    h_ini = 7
    ventana = 4
    hora = ind["hora_cierre"]
    en_ventana = (hora >= h_ini) & (hora < h_ini + ventana)

    # Filtro de régimen: la volatilidad del spread en la ventana debe
    # estar entre las más altas de las últimas 500 barras (percentil 70),
    # para que el residuo cubra el doble spread de bróker.
    pct_vol = 0.70
    desv_rank = desv.rolling(500, min_periods=lookback).apply(
        lambda x: (x < x[-1]).mean() if not np.isnan(x[-1]) else np.nan,
        raw=True,
    )
    regimen_ok = desv_rank >= pct_vol

    valido = en_ventana & regimen_ok & z.notna()

    entradas_largo = valido & (z < -entry_z)
    entradas_corto = valido & (z > entry_z)

    n = len(idx)
    salidas_largo = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    entradas_largo_arr = entradas_largo.to_numpy().copy()
    entradas_corto_arr = entradas_corto.to_numpy().copy()
    salidas_largo_arr = np.zeros(n, dtype=bool)
    salidas_corto_arr = np.zeros(n, dtype=bool)

    posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]

        if posicion != 0:
            barras_en_pos += 1
            salir = False
            if np.isnan(zi):
                salir = True
            else:
                if posicion == 1:
                    if zi > -exit_z or zi < -stop_z:
                        salir = True
                elif posicion == -1:
                    if zi < exit_z or zi > stop_z:
                        salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo_arr[i] = True
                else:
                    salidas_corto_arr[i] = True
                posicion = 0
                barras_en_pos = 0
                # tras cerrar, no se abre nueva posicion en la misma barra
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
                continue
            else:
                # con posicion abierta no se generan nuevas entradas
                entradas_largo_arr[i] = False
                entradas_corto_arr[i] = False
                continue

        # sin posicion: evaluar entrada
        if entradas_largo_arr[i] and entradas_corto_arr[i]:
            entradas_largo_arr[i] = False
            entradas_corto_arr[i] = False
        elif entradas_largo_arr[i]:
            posicion = 1
            barras_en_pos = 0
        elif entradas_corto_arr[i]:
            posicion = -1
            barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo_arr, index=idx)
    entradas_corto = pd.Series(entradas_corto_arr, index=idx)
    salidas_largo = pd.Series(salidas_largo_arr, index=idx)
    salidas_corto = pd.Series(salidas_corto_arr, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto