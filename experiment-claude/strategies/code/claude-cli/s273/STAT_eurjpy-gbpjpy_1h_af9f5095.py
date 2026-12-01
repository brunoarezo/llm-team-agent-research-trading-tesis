import numpy as np
import pandas as pd

# Estrategia de arbitraje estadístico sobre el residuo eurjpy - gbpjpy
# (equivalente, en logaritmos, al cruce eurgbp implícito). Ambos cruces
# comparten financiador (yen), así que el residuo aisla el componente
# euro-libra. La dislocación que se explota ocurre en el relevo de sesión
# Tokio -> Londres, cuando el residuo se despega de su media reciente por
# fricción de cotización y luego revierte.

PARAM_SPACE = {
    "n_z": (20, 200, "int"),        # ventana de media/desviación del residuo y de su filtro de volatilidad
    "z_in": (1.0, 3.5, "float"),    # umbral de entrada en desviaciones estándar
    "z_out": (0.1, 1.5, "float"),   # umbral de salida por reversión a la media
    "z_stop": (3.0, 6.0, "float"),  # umbral de salida por repreciación (stop)
    "hold_max": (10, 200, "int"),   # barras máximas en posición
}


def indicators(df_a, df_b, n_z, z_in, z_out, z_stop, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"].reindex(df_a.index)

    # Residuo: log(eurjpy) - log(gbpjpy) == log(eurgbp implícito)
    residual = np.log(close_a) - np.log(close_b)

    media_residual = residual.rolling(n_z).mean()
    desv_residual = residual.rolling(n_z).std()
    z = (residual - media_residual) / desv_residual

    # Filtro: la volatilidad de los retornos del residuo no debe estar en el
    # decil superior de su propia historia reciente (n_z * 5 observaciones).
    # Si lo está, la dislocación probablemente es repreciación estructural
    # del eurgbp (evento macro), no fricción de cotización -> no se opera.
    retorno_residual = residual.diff()
    vol_residual = retorno_residual.rolling(n_z).std()
    vol_lookback = n_z * 5
    vol_umbral_decil = vol_residual.rolling(vol_lookback).quantile(0.9)
    filtro_ok = vol_residual < vol_umbral_decil

    return pd.DataFrame(
        {
            "residual": residual,
            "media_residual": media_residual,
            "desv_residual": desv_residual,
            "z": z,
            "retorno_residual": retorno_residual,
            "vol_residual": vol_residual,
            "vol_umbral_decil": vol_umbral_decil,
            "filtro_ok": filtro_ok,
        },
        index=df_a.index,
    )


def generate_signals(df_a, df_b, n_z, z_in, z_out, z_stop, hold_max):
    ind = indicators(df_a, df_b, n_z, z_in, z_out, z_stop, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["z"].to_numpy()
    filtro_ok = ind["filtro_ok"].to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    # Estado propio (0 = plano, 1 = largo spread, -1 = corto spread) porque
    # la salida por hold_max depende de cuántas barras lleva abierta la
    # posición: es información path-dependent que no puede derivarse de un
    # z-score puntual, así que se recorre la serie una sola vez hacia
    # adelante, sin usar nunca valores futuros.
    state = 0
    entry_bar = -1

    for t in range(n):
        zt = z[t]
        ok = filtro_ok[t]

        if np.isnan(zt) or not ok:
            # sin señal válida en esta barra: si ya hay posición, se sigue
            # gestionando con el último z válido (zt es NaN => no se puede
            # evaluar salida por z, pero sí por hold_max)
            if state == 1:
                bars_held = t - entry_bar
                if bars_held >= hold_max:
                    salidas_largo[t] = True
                    state = 0
                    entry_bar = -1
            elif state == -1:
                bars_held = t - entry_bar
                if bars_held >= hold_max:
                    salidas_corto[t] = True
                    state = 0
                    entry_bar = -1
            continue

        if state == 0:
            if zt < -z_in:
                entradas_largo[t] = True
                state = 1
                entry_bar = t
            elif zt > z_in:
                entradas_corto[t] = True
                state = -1
                entry_bar = t

        elif state == 1:
            bars_held = t - entry_bar
            if abs(zt) < z_out or abs(zt) > z_stop or bars_held >= hold_max:
                salidas_largo[t] = True
                state = 0
                entry_bar = -1

        elif state == -1:
            bars_held = t - entry_bar
            if abs(zt) < z_out or abs(zt) > z_stop or bars_held >= hold_max:
                salidas_corto[t] = True
                state = 0
                entry_bar = -1

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto