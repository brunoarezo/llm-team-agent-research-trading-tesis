import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.1, 1.0, "float"),
    "z_stop": (2.5, 6.0, "float"),
    "vol_min": (0.5, 1.5, "float"),
}


def _compute(df_a, df_b, z_n, z_in, z_out, z_stop, vol_min):
    close_a = df_a["close"]
    close_b = df_b["close"]

    # Diferencial Brent-WTI en términos relativos (log-spread)
    spread = np.log(close_a) - np.log(close_b)

    mean = spread.rolling(window=z_n, min_periods=z_n).mean()
    std = spread.rolling(window=z_n, min_periods=z_n).std()
    std_safe = std.replace(0.0, np.nan)

    zscore = (spread - mean) / std_safe

    # Ancla de régimen: la volatilidad reciente del spread frente a su
    # mediana histórica de largo plazo (causal: solo usa el pasado y la
    # barra actual, nunca información futura)
    vol_ref = std.expanding(min_periods=z_n).median()
    vol_ratio = std / vol_ref.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["spread_mean"] = mean
    out["spread_std"] = std
    out["zscore"] = zscore
    out["vol_ratio"] = vol_ratio
    return out


def indicators(df_a, df_b, z_n, z_in, z_out, z_stop, vol_min):
    return _compute(df_a, df_b, z_n, z_in, z_out, z_stop, vol_min)


def generate_signals(df_a, df_b, z_n, z_in, z_out, z_stop, vol_min):
    ind = _compute(df_a, df_b, z_n, z_in, z_out, z_stop, vol_min)
    z = ind["zscore"]
    prev_z = z.shift(1)
    regime_ok = ind["vol_ratio"] > vol_min

    # Entradas: el spread cruza hacia fuera de la banda de entrada,
    # y solo si el diferencial no está comprimido dentro del coste de flete
    entradas_largo_raw = (z < -z_in) & (prev_z >= -z_in) & regime_ok
    entradas_corto_raw = (z > z_in) & (prev_z <= z_in) & regime_ok

    # Salidas: reversión a la banda interior en torno a cero, o ruptura
    # de la relación física (stop) más allá de la banda extrema
    salidas_largo_raw = ((z > -z_out) & (prev_z <= -z_out)) | (
        (z < -z_stop) & (prev_z >= -z_stop)
    )
    salidas_corto_raw = ((z < z_out) & (prev_z >= z_out)) | (
        (z > z_stop) & (prev_z <= z_stop)
    )

    entradas_largo_raw = entradas_largo_raw.fillna(False)
    entradas_corto_raw = entradas_corto_raw.fillna(False)
    salidas_largo_raw = salidas_largo_raw.fillna(False)
    salidas_corto_raw = salidas_corto_raw.fillna(False)

    # Exclusividad estricta entre las cuatro series mediante prioridad fija
    entradas_largo = entradas_largo_raw
    entradas_corto = entradas_corto_raw & ~entradas_largo
    salidas_largo = salidas_largo_raw & ~(entradas_largo | entradas_corto)
    salidas_corto = salidas_corto_raw & ~(entradas_largo | entradas_corto | salidas_largo)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto