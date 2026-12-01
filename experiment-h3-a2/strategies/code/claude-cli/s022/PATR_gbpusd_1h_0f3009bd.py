import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_barras": (3, 24, "int"),
    "cuartil_umbral": (0.10, 0.45, "float"),
    "hora_cierre": (14, 23, "int"),
    "hold_bars": (2, 48, "int"),
}


def indicators(df, n_barras, cuartil_umbral, hora_cierre, hold_bars):
    weekday = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    ret_n = df["close"].pct_change(n_barras)
    low_min_n = df["low"].rolling(n_barras).min()
    high_max_n = df["high"].rolling(n_barras).max()
    rango_n = (high_max_n - low_min_n).replace(0, np.nan)
    pos_en_rango = (df["close"] - low_min_n) / rango_n

    es_viernes = (weekday == 4).astype(float)
    es_lunes = (weekday == 0).astype(float)
    es_hora_cierre = (hour == hora_cierre).astype(float)

    out = pd.DataFrame(index=df.index)
    out["ret_n"] = ret_n
    out["pos_en_rango"] = pos_en_rango
    out["high_max_n"] = high_max_n
    out["low_min_n"] = low_min_n
    out["es_viernes"] = es_viernes
    out["es_lunes"] = es_lunes
    out["es_hora_cierre"] = es_hora_cierre
    return out


def generate_signals(df, n_barras, cuartil_umbral, hora_cierre, hold_bars):
    ind = indicators(df, n_barras, cuartil_umbral, hora_cierre, hold_bars)

    weekday = df.index.dayofweek
    hour = df.index.hour

    candidato = (weekday == 4) & (hour == hora_cierre)
    cond_ret = (ind["ret_n"] < 0).to_numpy()
    cond_rango = (ind["pos_en_rango"] <= cuartil_umbral).to_numpy()
    valido = ind["ret_n"].notna().to_numpy() & ind["pos_en_rango"].notna().to_numpy()

    entradas_arr = candidato & cond_ret & cond_rango & valido
    entradas = pd.Series(entradas_arr, index=df.index)

    n = len(df)
    salidas = pd.Series(False, index=df.index)

    high_vals = df["high"].to_numpy()
    umbral_vals = ind["high_max_n"].to_numpy()
    idx_entradas = np.where(entradas_arr)[0]

    for i in idx_entradas:
        umbral = umbral_vals[i]

        # buscar la apertura del lunes siguiente (primera barra con weekday == 0)
        j = i + 1
        while j < n and weekday[j] != 0:
            j += 1
        if j >= n:
            continue

        limite = min(j + hold_bars, n - 1)
        salida_idx = limite
        for k in range(j, limite + 1):
            if not np.isnan(umbral) and high_vals[k] >= umbral:
                salida_idx = k
                break

        salidas.iloc[salida_idx] = True

    return entradas, salidas