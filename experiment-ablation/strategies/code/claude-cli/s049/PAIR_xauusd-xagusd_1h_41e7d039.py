import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),            # barras para media/desvio del spread (z-score)
    "umbral_z": (1.0, 3.0, "float"),        # |z| minimo para considerar el spread estirado
    "umbral_velocidad": (0.3, 2.0, "float"),# variacion minima de z en la ventana de velocidad
    "velocidad_barras": (3, 10, "int"),     # barras hacia atras para medir la velocidad del z-score
    "n_barras_salida": (10, 80, "int"),     # salida por tiempo, en barras, tras la entrada
}

# Constantes fijas del diseno (no son "tamaño de posicion", son niveles de la propia tesis)
_BANDA_SALIDA = 0.25   # banda alrededor de 0 que cierra la posicion por reversion
_STOP_Z = 3.5           # |z| en contra que dispara stop (repricing del ratio)
_HORA_INICIO_SOLAPE = 12  # inicio solape Londres-NY (hora, referencia UTC)
_HORA_FIN_SOLAPE = 16     # fin solape Londres-NY (hora, referencia UTC), exclusivo


def _spread_index(df_a, df_b):
    """Indice comun a ambos marcos, ordenado."""
    return df_a.index.intersection(df_b.index).sort_values()


def indicators(df_a, df_b, ventana, umbral_z, umbral_velocidad, velocidad_barras, n_barras_salida):
    idx = _spread_index(df_a, df_b)
    a = df_a.loc[idx, "close"].astype(float)
    b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(a)
    log_b = np.log(b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desvio = spread.rolling(window=ventana, min_periods=ventana).std()
    desvio_seguro = desvio.replace(0.0, np.nan)

    z = (spread - media) / desvio_seguro

    # Velocidad: cuanto se ha movido el z-score en las ultimas `velocidad_barras` barras.
    # Solo usa datos pasados (shift positivo), nada de shift negativo.
    velocidad_z = z - z.shift(velocidad_barras)

    horas = pd.Index(idx).hour
    en_horario = pd.Series(
        (horas >= _HORA_INICIO_SOLAPE) & (horas < _HORA_FIN_SOLAPE),
        index=idx,
    )

    out = pd.DataFrame(
        {
            "log_xauusd": log_a,
            "log_xagusd": log_b,
            "spread": spread,
            "media_spread": media,
            "desvio_spread": desvio,
            "z": z,
            "velocidad_z": velocidad_z,
            "en_horario": en_horario,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_velocidad, velocidad_barras, n_barras_salida):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_velocidad, velocidad_barras, n_barras_salida)
    idx = ind.index

    z = ind["z"].to_numpy()
    vel = ind["velocidad_z"].to_numpy()
    horario = ind["en_horario"].to_numpy()

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = flat, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z[i]
        vi = vel[i]
        hi = horario[i]

        if np.isnan(zi) or np.isnan(vi):
            continue

        if posicion == 0:
            # Spread barato: largo xauusd / corto xagusd.
            cond_largo = (
                (zi < -umbral_z)
                and (vi <= -umbral_velocidad)
                and hi
            )
            # Spread caro: corto xauusd / largo xagusd.
            cond_corto = (
                (zi > umbral_z)
                and (vi >= umbral_velocidad)
                and hi
            )
            if cond_largo and not cond_corto:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif cond_corto and not cond_largo:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0

        elif posicion == 1:
            barras_en_pos += 1
            salir = (
                (zi >= -_BANDA_SALIDA)
                or (zi <= -_STOP_Z)
                or (barras_en_pos >= n_barras_salida)
            )
            if salir:
                salidas_largo[i] = True
                posicion = 0
                barras_en_pos = 0

        elif posicion == -1:
            barras_en_pos += 1
            salir = (
                (zi <= _BANDA_SALIDA)
                or (zi >= _STOP_Z)
                or (barras_en_pos >= n_barras_salida)
            )
            if salir:
                salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto