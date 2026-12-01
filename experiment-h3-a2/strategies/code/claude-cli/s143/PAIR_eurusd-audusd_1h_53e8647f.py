import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "amplitud_min_pct": (0.05, 0.6, "float"),
}


def _spread_stats(df_a, df_b, lookback):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(lookback, min_periods=lookback).mean()
    desv = spread.rolling(lookback, min_periods=lookback).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, amplitud_min_pct):
    spread, media, desv, z = _spread_stats(df_a, df_b, lookback)

    # Percentil móvil de la propia desviación, calculado solo con datos pasados
    # (rango de la ventana móvil de 'lookback' barras cerradas).
    desv_min = desv.rolling(lookback, min_periods=lookback).min()
    desv_max = desv.rolling(lookback, min_periods=lookback).max()
    rango = desv_max - desv_min
    amplitud_rel = (desv - desv_min) / rango.replace(0.0, np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["desv_min"] = desv_min
    out["desv_max"] = desv_max
    out["amplitud_rel"] = amplitud_rel
    out["amplitud_min_pct"] = amplitud_min_pct
    return out


def generate_signals(df_a, df_b, lookback, z_entrada, z_salida, hold_max, amplitud_min_pct):
    ind = indicators(df_a, df_b, lookback, z_entrada, z_salida, hold_max, amplitud_min_pct)
    z = ind["z"]
    amplitud_rel = ind["amplitud_rel"]

    n = len(df_a)
    idx = df_a.index

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & amplitud_rel.notna()
    filtro_amplitud = valido & (amplitud_rel >= amplitud_min_pct)

    cond_largo_raw = filtro_amplitud & (z < -z_entrada)
    cond_corto_raw = filtro_amplitud & (z > z_entrada)
    cond_cierre_z = valido & (z.abs() < z_salida)

    # Máquina de estados secuencial: sin posición / largo spread / corto spread.
    # Se recorre barra a barra para poder aplicar el límite de barras en posición
    # (hold_max) usando solo información ya conocida hasta la barra actual.
    estado = 0  # 0 = flat, 1 = largo, -1 = corto
    barras_en_pos = 0

    z_vals = z.to_numpy()
    cond_largo_vals = cond_largo_raw.to_numpy()
    cond_corto_vals = cond_corto_raw.to_numpy()
    cierre_vals = cond_cierre_z.to_numpy()

    el = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        if estado == 0:
            if cond_largo_vals[i]:
                el[i] = True
                estado = 1
                barras_en_pos = 1
            elif cond_corto_vals[i]:
                ec[i] = True
                estado = -1
                barras_en_pos = 1
        elif estado == 1:
            barras_en_pos += 1
            if cierre_vals[i] or barras_en_pos > hold_max:
                sl[i] = True
                estado = 0
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if cierre_vals[i] or barras_en_pos > hold_max:
                sc[i] = True
                estado = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(el, index=idx)
    salidas_largo = pd.Series(sl, index=idx)
    entradas_corto = pd.Series(ec, index=idx)
    salidas_corto = pd.Series(sc, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto