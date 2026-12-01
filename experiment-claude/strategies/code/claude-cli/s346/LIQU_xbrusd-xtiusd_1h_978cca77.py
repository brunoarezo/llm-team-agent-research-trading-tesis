import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k_barras": (3, 12, "int"),
    "umbral_z": (0.8, 3.0, "float"),
    "ventana_vol": (20, 100, "int"),
    "n_barras_viernes": (4, 16, "int"),
    "hold_max": (4, 24, "int"),
}


def _hora_y_dow(idx):
    dow = idx.dayofweek
    hora = idx.hour
    return dow, hora


def indicators(df_a, df_b, k_barras, umbral_z, ventana_vol, n_barras_viernes, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    ret_a = close_a.pct_change()
    ret_b = close_b.pct_change()

    # retorno acumulado de las ultimas k barras (spread = promedio de ambas patas,
    # dado que el nocional es igual en cada pata, el "spread" direccional lo
    # medimos como el promedio de los retornos acumulados de A y B)
    cumret_a = close_a.pct_change(k_barras)
    cumret_b = close_b.pct_change(k_barras)
    cumret_spread = (cumret_a + cumret_b) / 2.0

    # desviacion tipica de retornos k-barras de los ultimos 60 dias habiles (~60*24 horas en 1h,
    # pero usamos ventana_vol como parametro libre en barras diarias equivalentes * 24 para 1h)
    ventana_horas = ventana_vol * 24
    kret_a = close_a.pct_change(k_barras)
    kret_b = close_b.pct_change(k_barras)
    kret_spread = (kret_a + kret_b) / 2.0

    std_kret = kret_spread.shift(1).rolling(ventana_horas, min_periods=max(10, k_barras * 3)).std()

    z_score = cumret_spread / std_kret.replace(0, np.nan)

    # posicion del cierre dentro del rango high-low de las ultimas k barras (para cada pata)
    roll_high_a = df_a["high"].rolling(k_barras).max()
    roll_low_a = df_a["low"].rolling(k_barras).min()
    rango_a = (roll_high_a - roll_low_a).replace(0, np.nan)
    pos_rango_a = (close_a - roll_low_a) / rango_a

    roll_high_b = df_b["high"].rolling(k_barras).max()
    roll_low_b = df_b["low"].rolling(k_barras).min()
    rango_b = (roll_high_b - roll_low_b).replace(0, np.nan)
    pos_rango_b = (close_b - roll_low_b) / rango_b

    pos_rango_spread = (pos_rango_a + pos_rango_b) / 2.0

    # punto medio del rango de las k barras del desplome, promedio de ambas patas
    midpoint_a = (roll_high_a + roll_low_a) / 2.0
    midpoint_b = (roll_high_b + roll_low_b) / 2.0

    idx = df_a.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hora = pd.Series(idx.hour, index=idx)

    # marca si la barra esta dentro de la ventana de viernes: viernes (dow==4)
    # y dentro de las ultimas n_barras_viernes horas de la jornada de viernes
    # (asumiendo jornada de 24 barras diarias en 1h, tomamos las ultimas n_barras_viernes
    # horas del dia, es decir hora >= 24 - n_barras_viernes)
    hora_inicio_ventana = 24 - n_barras_viernes
    es_viernes_tarde = (dow == 4) & (hora >= hora_inicio_ventana)

    out = pd.DataFrame(index=idx)
    out["close_a"] = close_a
    out["close_b"] = close_b
    out["cumret_spread"] = cumret_spread
    out["std_kret_spread"] = std_kret
    out["z_score"] = z_score
    out["pos_rango_spread"] = pos_rango_spread
    out["pos_rango_a"] = pos_rango_a
    out["pos_rango_b"] = pos_rango_b
    out["midpoint_a"] = midpoint_a
    out["midpoint_b"] = midpoint_b
    out["es_viernes_tarde"] = es_viernes_tarde
    out["hora"] = hora
    out["dow"] = dow

    return out


def generate_signals(df_a, df_b, k_barras, umbral_z, ventana_vol, n_barras_viernes, hold_max):
    ind = indicators(df_a, df_b, k_barras, umbral_z, ventana_vol, n_barras_viernes, hold_max)

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    desplome_fuerte = (ind["cumret_spread"] < -umbral_z * ind["std_kret_spread"]) & ind["std_kret_spread"].notna()
    cierre_bajo_rango = ind["pos_rango_spread"] < (1.0 / 3.0)

    condicion_entrada = (
        ind["es_viernes_tarde"]
        & desplome_fuerte
        & cierre_bajo_rango
        & ind["pos_rango_spread"].notna()
    )

    midpoint_spread = (ind["midpoint_a"] + ind["midpoint_b"]) / 2.0
    close_spread = (ind["close_a"] + ind["close_b"]) / 2.0

    en_posicion = False
    barra_entrada = -1
    midpoint_objetivo = np.nan

    cond_arr = condicion_entrada.values
    close_arr = close_spread.values
    mid_arr = midpoint_spread.values

    entradas_arr = np.zeros(n, dtype=bool)
    salidas_arr = np.zeros(n, dtype=bool)

    for i in range(n):
        if not en_posicion:
            if cond_arr[i]:
                entradas_arr[i] = True
                en_posicion = True
                barra_entrada = i
                midpoint_objetivo = mid_arr[i]
        else:
            barras_transcurridas = i - barra_entrada
            recupero = (not math.isnan(midpoint_objetivo)) and (close_arr[i] >= midpoint_objetivo)
            tope_barras = barras_transcurridas >= hold_max
            if recupero or tope_barras:
                salidas_arr[i] = True
                en_posicion = False
                barra_entrada = -1
                midpoint_objetivo = np.nan

    entradas_largo = pd.Series(entradas_arr, index=idx)
    salidas_largo = pd.Series(salidas_arr, index=idx)
    # Estrategia direccional unicamente en largo del spread (provision de liquidez
    # al desplome del vendedor forzado): no se opera el lado corto.
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto