import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana_h": (2, 8, "int"),
    "n_vol": (10, 60, "int"),
    "k_umbral": (0.5, 3.0, "float"),
    "j_barras": (2, 10, "int"),
    "tp_mult": (0.5, 3.0, "float"),
}


def indicators(df, ventana_h, n_vol, k_umbral, j_barras, tp_mult):
    close = df["close"]

    # Retorno horario (barra a barra), sin usar futuro
    ret_1h = close.pct_change()

    # Volatilidad horaria histórica (desviación típica de retornos pasados)
    vol_horaria = ret_1h.rolling(window=n_vol, min_periods=n_vol).std()

    # Retorno acumulado en la ventana de las últimas H horas (hasta la barra actual, incluida)
    ret_ventana = close.pct_change(periods=ventana_h)

    # Magnitud del retorno de la ventana relativa a la volatilidad horaria esperada en esa ventana
    vol_ventana_esperada = vol_horaria * math.sqrt(1.0)  # placeholder base horaria
    vol_ventana_esperada = vol_horaria * np.sqrt(ventana_h)

    z_score_ventana = ret_ventana / vol_ventana_esperada.replace(0, np.nan)

    dow = df.index.dayofweek  # 0=lunes ... 4=viernes
    hour = df.index.hour

    es_viernes = pd.Series(dow == 4, index=df.index)
    es_lunes = pd.Series(dow == 0, index=df.index)

    out = pd.DataFrame(index=df.index)
    out["ret_1h"] = ret_1h
    out["vol_horaria"] = vol_horaria
    out["ret_ventana"] = ret_ventana
    out["z_score_ventana"] = z_score_ventana
    out["es_viernes"] = es_viernes
    out["es_lunes"] = es_lunes
    out["dow"] = dow
    out["hour"] = hour
    return out


def generate_signals(df, ventana_h, n_vol, k_umbral, j_barras, tp_mult):
    ind = indicators(df, ventana_h, n_vol, k_umbral, j_barras, tp_mult)
    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    dow = ind["dow"].values
    z = ind["z_score_ventana"].values
    vol_h = ind["vol_horaria"].values
    idx = df.index

    # --- ENTRADAS ---
    # Última barra horaria de cada viernes: la barra es viernes y la siguiente barra
    # (si existe) ya no es viernes, o es la última fila del dataframe.
    es_viernes = dow == 4
    es_ultima_barra_viernes = np.zeros(n, dtype=bool)
    for i in range(n):
        if not es_viernes[i]:
            continue
        if i == n - 1:
            es_ultima_barra_viernes[i] = True
        else:
            if dow[i + 1] != 4:
                es_ultima_barra_viernes[i] = True

    for i in range(n):
        if not es_ultima_barra_viernes[i]:
            continue
        zi = z[i]
        if np.isnan(zi):
            continue
        # Retorno negativo y magnitud > k desviaciones típicas -> venta forzada -> reversión: entrar largo
        if zi < 0 and abs(zi) > k_umbral:
            entries.iloc[i] = True

    # --- SALIDAS ---
    # Para cada entrada, buscar la barra J-ésima de la sesión del lunes siguiente,
    # o salir antes si el retorno desde la entrada supera tp * vol horaria de esa barra.
    entry_positions = np.where(entries.values)[0]

    for pos in entry_positions:
        precio_entrada = close.iloc[pos]

        # localizar el inicio del siguiente lunes (primera barra con dow==0 tras pos)
        j = pos + 1
        inicio_lunes = None
        while j < n:
            if dow[j] == 0:
                inicio_lunes = j
                break
            j += 1

        if inicio_lunes is None:
            # no hay lunes posterior en los datos: no se puede definir salida temporal,
            # se deja sin marcar (evita mirar al futuro fuera de rango)
            continue

        # barra objetivo: J-ésima barra de la sesión del lunes (1-indexada -> offset j_barras-1)
        barra_objetivo = inicio_lunes + (j_barras - 1)
        if barra_objetivo >= n:
            barra_objetivo = n - 1

        salida_marcada = False
        # recorrer desde la barra siguiente a la entrada hasta la barra objetivo,
        # comprobando si el take-profit se alcanza antes
        limite = min(barra_objetivo, n - 1)
        for k in range(pos + 1, limite + 1):
            precio_k = close.iloc[k]
            retorno_desde_entrada = (precio_k - precio_entrada) / precio_entrada
            vol_ref = vol_h[k]
            if not np.isnan(vol_ref) and vol_ref > 0:
                if retorno_desde_entrada > tp_mult * vol_ref:
                    exits.iloc[k] = True
                    salida_marcada = True
                    break

        if not salida_marcada:
            exits.iloc[limite] = True

    return entries, exits