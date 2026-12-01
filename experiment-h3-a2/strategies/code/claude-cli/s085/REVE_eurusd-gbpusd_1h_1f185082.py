import numpy as np
import pandas as pd

# --- Ventana de solapamiento de sesiones (Londres / Nueva York, hora UTC) ---
# Es donde los tesoreros corporativos y gestores ejecutan las coberturas de
# gran tamaño que dislocan temporalmente el spread eurusd - gbpusd.
SESION_INICIO_UTC = 12
SESION_FIN_UTC = 17  # exclusivo

PARAM_SPACE = {
    "n_media": (50, 400, "int"),    # ventana larga: media de régimen del spread
    "n_vol": (10, 60, "int"),       # ventana corta: desviación para normalizar
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (5, 150, "int"),    # barras (horas) máximas en posición
}


def indicators(df_a, df_b, n_media, n_vol, z_entrada, z_salida, hold_max):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b

    media = spread.rolling(window=n_media, min_periods=n_media).mean()
    vol = spread.rolling(window=n_vol, min_periods=n_vol).std()
    z = (spread - media) / vol

    hora = pd.Series(df_a.index.hour, index=df_a.index)
    sesion = (hora >= SESION_INICIO_UTC) & (hora < SESION_FIN_UTC)

    out = pd.DataFrame(index=df_a.index)
    out["log_eurusd"] = log_a
    out["log_gbpusd"] = log_b
    out["spread"] = spread
    out["media_spread"] = media
    out["vol_spread"] = vol
    out["z"] = z
    out["banda_entrada_sup"] = z_entrada
    out["banda_entrada_inf"] = -z_entrada
    out["banda_salida_sup"] = z_salida
    out["banda_salida_inf"] = -z_salida
    out["en_sesion"] = sesion
    return out


def generate_signals(df_a, df_b, n_media, n_vol, z_entrada, z_salida, hold_max):
    ind = indicators(df_a, df_b, n_media, n_vol, z_entrada, z_salida, hold_max)
    z = ind["z"]
    sesion = ind["en_sesion"]
    valido = z.notna()

    # Condiciones "crudas" del spread (sin filtro de sesión): se usan tanto
    # para entrar (solo dentro de sesión) como para forzar el cierre de la
    # dirección contraria en cuanto aparecen (en cualquier bar), de modo que
    # un giro directo de z de un extremo al otro nunca se quede sin salida.
    spread_barato = (z < -z_entrada) & valido   # largo eurusd / corto gbpusd
    spread_caro = (z > z_entrada) & valido      # corto eurusd / largo gbpusd
    revertido = (z.abs() < z_salida) & valido

    entradas_largo = spread_barato & sesion
    entradas_corto = spread_caro & sesion

    # --- Barras desde la última entrada, calculado solo con información pasada ---
    n = len(z)
    posiciones = pd.Series(np.arange(n), index=z.index)

    idx_largo = pd.Series(np.where(entradas_largo, posiciones, np.nan), index=z.index)
    idx_largo = idx_largo.ffill()
    barras_desde_largo = posiciones - idx_largo

    idx_corto = pd.Series(np.where(entradas_corto, posiciones, np.nan), index=z.index)
    idx_corto = idx_corto.ffill()
    barras_desde_corto = posiciones - idx_corto

    hold_exit_largo = (barras_desde_largo >= hold_max).fillna(False)
    hold_exit_corto = (barras_desde_corto >= hold_max).fillna(False)

    # La salida de una dirección se dispara por reversión a la media, por
    # cumplirse el hold_max, o -clave para el giro directo- en cuanto aparece
    # la condición cruda de la dirección contraria, en la MISMA barra en que
    # esa dirección contraria podría entrar. Así nunca queda una posición
    # abierta sin una señal de cierre disponible antes o junto con la entrada
    # inversa.
    salidas_largo = (revertido | spread_caro | hold_exit_largo) & valido
    salidas_corto = (revertido | spread_barato | hold_exit_corto) & valido

    # Exclusión estricta: no se puede entrar y salir de la MISMA dirección
    # en la misma barra (evita ambigüedad entrada/salida en la misma pata).
    salidas_largo = salidas_largo & ~entradas_largo
    salidas_corto = salidas_corto & ~entradas_corto

    entradas_largo = entradas_largo.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto