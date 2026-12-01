import numpy as np
import pandas as pd

# df_a = eurgbp, df_b = gbpusd
# El "spread" se define largo EURGBP / corto GBPUSD.
# Largo del spread = comprar A (eurgbp) y vender B (gbpusd).
# Corto del spread = vender A (eurgbp) y comprar B (gbpusd).

PARAM_SPACE = {
    "ventana": (20, 200, "int"),      # barras de 2h para normalizar y estandarizar (≈96 por defecto)
    "z_in": (1.0, 3.0, "float"),      # umbral de entrada del z del spread (≈2.0 por defecto)
    "z_out": (0.05, 1.0, "float"),    # umbral de convergencia para salir (≈0.25 por defecto)
    "m_barras": (10, 100, "int"),     # barras máximas en posición (≈40 por defecto)
    "corr_min": (0.0, 0.5, "float"),  # correlación móvil mínima en valor absoluto (≈0.15 por defecto)
}

_Z_STOP = 3.5  # corte fijo por divergencia extrema, según la idea original


def _alinear(df_a, df_b):
    idx = df_a.index.intersection(df_b.index).sort_values()
    return df_a.loc[idx], df_b.loc[idx], idx


def indicators(df_a, df_b, ventana, z_in, z_out, m_barras, corr_min):
    a, b, idx = _alinear(df_a, df_b)

    log_a = np.log(a["close"])
    log_b = np.log(b["close"])

    # Log-retornos acumulados sobre una ventana móvil de n barras
    cumret_a = log_a - log_a.shift(ventana)
    cumret_b = log_b - log_b.shift(ventana)

    # Z-score de esos retornos acumulados ("precio normalizado") sobre la misma ventana
    media_a = cumret_a.rolling(ventana).mean()
    desv_a = cumret_a.rolling(ventana).std()
    z_a = (cumret_a - media_a) / desv_a

    media_b = cumret_b.rolling(ventana).mean()
    desv_b = cumret_b.rolling(ventana).std()
    z_b = (cumret_b - media_b) / desv_b

    # Spread = diferencia de z-scores de precio normalizado
    spread = z_a - z_b

    # Z-score del propio spread, para comparar contra z_in / z_out / z_stop
    spread_media = spread.rolling(ventana).mean()
    spread_desv = spread.rolling(ventana).std()
    z_spread = (spread - spread_media) / spread_desv

    # Correlación móvil de retornos simples, para el filtro de acoplamiento
    ret_a = log_a.diff()
    ret_b = log_b.diff()
    corr = ret_a.rolling(ventana).corr(ret_b)

    out = pd.DataFrame(index=idx)
    out["cumret_a"] = cumret_a
    out["cumret_b"] = cumret_b
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread"] = spread
    out["spread_media"] = spread_media
    out["spread_desv"] = spread_desv
    out["z_spread"] = z_spread
    out["corr"] = corr
    return out


def generate_signals(df_a, df_b, ventana, z_in, z_out, m_barras, corr_min):
    ind = indicators(df_a, df_b, ventana, z_in, z_out, m_barras, corr_min)
    idx = ind.index

    z_spread = ind["z_spread"]
    corr = ind["corr"]

    n = len(idx)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 plano, 1 largo del spread, -1 corto del spread
    barras_en_posicion = 0

    z_vals = z_spread.to_numpy()
    c_vals = corr.to_numpy()

    for i in range(n):
        z = z_vals[i]
        c = c_vals[i]
        valido = not (np.isnan(z) or np.isnan(c))

        if posicion == 0:
            if valido and abs(c) > corr_min:
                if z < -z_in:
                    entradas_largo[i] = True
                    posicion = 1
                    barras_en_posicion = 0
                elif z > z_in:
                    entradas_corto[i] = True
                    posicion = -1
                    barras_en_posicion = 0

        elif posicion == 1:
            barras_en_posicion += 1
            if valido and (z >= -z_out or abs(z) > _Z_STOP or barras_en_posicion >= m_barras):
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0

        elif posicion == -1:
            barras_en_posicion += 1
            if valido and (z <= z_out or abs(z) > _Z_STOP or barras_en_posicion >= m_barras):
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto