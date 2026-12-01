import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dosis": (0.4, 3.0, "float"),
    "ventana_sigma": (40, 250, "int"),
    "objetivo": (0.5, 3.0, "float"),
    "tenencia": (1, 5, "int"),
}


def _hora_de_barra(df):
    return df.index.hour


def _serie_concesion(df):
    # C_t = close_t / close_(t-2) - 1 evaluado solo en barras de hora 16,
    # usando desfase fijo en barras (2 barras = hora 8 -> hora 16, con 6 barras/dia).
    close = df["close"]
    ret2 = close / close.shift(2) - 1.0
    horas = _hora_de_barra(df)
    es_hora_16 = pd.Series(horas == 16, index=df.index)
    C = ret2.where(es_hora_16)
    return C


def indicators(df, dosis, ventana_sigma, objetivo, tenencia):
    close = df["close"]
    C = _serie_concesion(df)

    # sigma rodante de la MISMA serie C, solo usando sus valores ya cerrados
    # (ffill para propagar el ultimo valor conocido de C a las barras intermedias,
    # pero el rolling+shift se calcula sobre la serie de hora 16 unicamente).
    C_hora16 = C.dropna()
    sigma_hora16 = C_hora16.rolling(ventana_sigma, min_periods=ventana_sigma).std()
    sigma_hora16 = sigma_hora16.shift(1)  # nunca incluye la observacion actual

    # Reindexar a la rejilla completa sin mirar al futuro: cada barra de hora 16
    # usa su propio valor (ya calculado solo con datos pasados); las demas barras
    # no necesitan el indicador para la señal, pero se exponen via ffill causal.
    sigma_C = sigma_hora16.reindex(df.index).ffill()
    C_full = C.ffill()

    umbral_entrada = -dosis * sigma_C

    out = pd.DataFrame(index=df.index)
    out["C"] = C_full
    out["sigma_C"] = sigma_C
    out["umbral_entrada"] = umbral_entrada
    out["hora"] = _hora_de_barra(df)
    return out


def generate_signals(df, dosis, ventana_sigma, objetivo, tenencia):
    ind = indicators(df, dosis, ventana_sigma, objetivo, tenencia)
    close = df["close"]
    horas = ind["hora"].values
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    es_hora_16 = (horas == 16)

    # Condicion de entrada evaluada SOLO en barras de hora 16, con C_t y sigma_C
    # ya conocidos al cierre de esa misma barra (sigma esta desplazada 1 obs,
    # C_t usa close_t que es el propio cierre de la barra de decision).
    C_hora16_vals = _serie_concesion(df).values
    sigma_vals = ind["sigma_C"].values
    umbral_vals = ind["umbral_entrada"].values

    in_position = False
    entry_price = np.nan
    entry_idx = -1
    entry_C_abs = np.nan
    bloques_contados = 0

    # Horas que cuentan como "bloques" de tenencia tras la entrada (hora 16):
    # 1=hora4(sig dia),2=hora8,3=hora12,4=hora16,5=hora4(dia posterior)
    # es decir, cualquier barra de hora 4,8,12,16 (excluyendo hora20 y hora0,
    # que no se usan para contar ni ejecutar).
    horas_contables = {4, 8, 12, 16}

    for i in range(n):
        h = horas[i]

        if in_position:
            # evaluar salida por objetivo
            precio_actual = close.iloc[i]
            ganancia = (precio_actual / entry_price) - 1.0
            take_profit = ganancia >= (objetivo * entry_C_abs)

            if h in horas_contables:
                bloques_contados += 1

            tope_tenencia = bloques_contados >= tenencia

            if take_profit or tope_tenencia:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                entry_idx = -1
                entry_C_abs = np.nan
                bloques_contados = 0
            # no se evalua entrada en la misma barra en que seguimos en posicion
            continue

        # solo se puede entrar en barras de hora 16, sin posicion viva
        if es_hora_16[i] and not np.isnan(C_hora16_vals[i]) and not np.isnan(umbral_vals[i]):
            if C_hora16_vals[i] <= umbral_vals[i]:
                entries[i] = True
                in_position = True
                entry_price = close.iloc[i]
                entry_idx = i
                entry_C_abs = abs(C_hora16_vals[i])
                bloques_contados = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits