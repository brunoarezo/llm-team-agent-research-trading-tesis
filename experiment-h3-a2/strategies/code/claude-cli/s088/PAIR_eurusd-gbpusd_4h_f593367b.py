import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_med": (30, 150, "int"),
    "n_vol": (10, 60, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "vol_pct_max": (50.0, 90.0, "float"),
    "hold_max": (10, 80, "int"),
}


def _residual(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, n_med, n_vol, z_entry, vol_pct_max, hold_max):
    residual = _residual(df_a, df_b)

    mediana = residual.rolling(n_med, min_periods=n_med).median()
    vol = residual.rolling(n_vol, min_periods=n_vol).std()

    z = (residual - mediana) / vol.replace(0, np.nan)

    # Percentil 70 (o vol_pct_max-avo) de la volatilidad de las ultimas 400 barras,
    # calculado de forma expansiva/rolling sin usar informacion futura.
    vol_pct_rank = vol.rolling(400, min_periods=n_vol).apply(
        lambda x: (x <= x[-1]).mean(), raw=True
    )
    vol_umbral = vol.rolling(400, min_periods=n_vol).quantile(vol_pct_max / 100.0)

    comprimido = vol <= vol_umbral

    df = pd.DataFrame(
        {
            "residual": residual,
            "mediana": mediana,
            "vol": vol,
            "z": z,
            "vol_pct_rank": vol_pct_rank,
            "vol_umbral": vol_umbral,
            "comprimido": comprimido,
        },
        index=df_a.index,
    )
    return df


def generate_signals(df_a, df_b, n_med, n_vol, z_entry, vol_pct_max, hold_max):
    ind = indicators(df_a, df_b, n_med, n_vol, z_entry, vol_pct_max, hold_max)

    residual = ind["residual"]
    mediana = ind["mediana"]
    z = ind["z"]
    comprimido = ind["comprimido"]

    valido = residual.notna() & mediana.notna() & z.notna() & comprimido.notna()

    barato = valido & comprimido & (z <= -z_entry)
    caro = valido & comprimido & (z >= z_entry)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    residual_vals = residual.values
    mediana_vals = mediana.values
    barato_vals = barato.values
    caro_vals = caro.values
    valido_vals = valido.values

    posicion = 0  # 0 flat, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_pos += 1
            continue

        if posicion == 0:
            if barato_vals[i]:
                posicion = 1
                barras_en_pos = 0
                el[i] = True
            elif caro_vals[i]:
                posicion = -1
                barras_en_pos = 0
                ec[i] = True
        elif posicion == 1:
            barras_en_pos += 1
            cruce_vuelta = residual_vals[i] >= mediana_vals[i]
            tiempo_agotado = barras_en_pos >= hold_max
            if cruce_vuelta or tiempo_agotado:
                sl[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            cruce_vuelta = residual_vals[i] <= mediana_vals[i]
            tiempo_agotado = barras_en_pos >= hold_max
            if cruce_vuelta or tiempo_agotado:
                sc[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=df_a.index)
    salidas_largo = pd.Series(sl, index=df_a.index)
    entradas_corto = pd.Series(ec, index=df_a.index)
    salidas_corto = pd.Series(sc, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto