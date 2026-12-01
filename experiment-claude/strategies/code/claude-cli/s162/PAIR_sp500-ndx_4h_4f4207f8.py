import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (10, 100, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "ratio_asim": (1.0, 4.0, "float"),
    "hold_max": (10, 150, "int"),
}

# Barras por dia aproximadas en timeframe 4h (24h / 4h = 6 barras/dia).
# No es parametro libre: fija la ventana de retorno usada solo para el
# filtro de asimetria (que pata provoco el movimiento reciente).
_K_RET = 6


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ratio_asim, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)

    spread = log_a - log_b
    media = spread.rolling(ventana).mean()
    desviacion = spread.rolling(ventana).std()
    zscore = (spread - media) / desviacion

    ret_a = log_a - log_a.shift(_K_RET)
    ret_b = log_b - log_b.shift(_K_RET)

    # Positivo cuando el movimiento reciente del ndx domina de forma
    # desproporcionada al del sp500 (dislocacion originada en la pata
    # tecnologica, no en un cambio de valor del mercado amplio).
    asimetria = ret_b.abs() - ratio_asim * ret_a.abs()

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "zscore": zscore,
            "ret_sp500": ret_a,
            "ret_ndx": ret_b,
            "asimetria": asimetria,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, ratio_asim, hold_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, ratio_asim, hold_max)
    idx = ind.index
    n = len(idx)

    z = ind["zscore"].to_numpy()
    asim = ind["asimetria"].to_numpy()
    valid = ~np.isnan(z) & ~np.isnan(asim)
    asim_ok = asim > 0.0

    # Construccion secuencial con listas nativas de Python: la salida
    # depende del estado de la posicion (cuantas barras lleva abierta),
    # por lo que se recorre barra a barra en vez de vectorizar. Se
    # evita cualquier mutacion in-place sobre arrays/Series de pandas
    # (fuente del error "assignment destination is read-only"): cada
    # lista se llena con append/indexado normal sobre objetos Python
    # puros y solo al final se envuelve en un pd.Series nuevo.
    entradas_largo = [False] * n
    salidas_largo = [False] * n
    entradas_corto = [False] * n
    salidas_corto = [False] * n

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    for i in range(n):
        if not valid[i]:
            continue

        zi = z[i]

        if en_largo:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_largo[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            if abs(zi) < umbral_salida or barras_en_pos >= hold_max:
                salidas_corto[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if zi < -umbral_entrada and asim_ok[i]:
                entradas_largo[i] = True
                en_largo = True
                barras_en_pos = 0
            elif zi > umbral_entrada and asim_ok[i]:
                entradas_corto[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, dtype=bool)
    salidas_largo = pd.Series(salidas_largo, index=idx, dtype=bool)
    entradas_corto = pd.Series(entradas_corto, index=idx, dtype=bool)
    salidas_corto = pd.Series(salidas_corto, index=idx, dtype=bool)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto