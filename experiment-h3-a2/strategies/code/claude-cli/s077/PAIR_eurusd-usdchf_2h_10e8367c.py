import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (100, 400, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "z_ruptura": (3.0, 6.0, "float"),
}


def _residuo(df_a, df_b, ventana):
    """Serie sintética log(eurusd) + log(usdchf) == log(EURCHF) y su z-score."""
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"].astype(float)
    close_b = df_b.loc[idx, "close"].astype(float)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    s = log_a + log_b

    media_s = s.rolling(window=ventana, min_periods=ventana).mean()
    sd_s = s.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (s - media_s) / sd_s
    z_prev = z.shift(1)

    return idx, log_a, log_b, s, media_s, sd_s, z, z_prev


def indicators(df_a, df_b, ventana, z_entrada, z_salida, z_ruptura):
    idx, log_a, log_b, s, media_s, sd_s, z, z_prev = _residuo(df_a, df_b, ventana)

    # Se garantiza el orden z_salida_eff < z_entrada < z_ruptura_eff para que
    # entrada, salida-por-reversion y salida-por-ruptura nunca se solapen,
    # cualquiera sea la combinacion de parametros muestreada.
    eps = 0.05
    z_salida_eff = float(np.minimum(z_salida, z_entrada - eps))
    z_ruptura_eff = float(np.maximum(z_ruptura, z_entrada + eps))

    out = pd.DataFrame(index=idx)
    out["log_eurusd"] = log_a
    out["log_usdchf"] = log_b
    out["spread_sintetico"] = s
    out["media_spread"] = media_s
    out["sd_spread"] = sd_s
    out["z"] = z
    out["z_prev"] = z_prev
    out["z_salida_eff"] = z_salida_eff
    out["z_ruptura_eff"] = z_ruptura_eff
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, z_ruptura):
    ind = indicators(df_a, df_b, ventana, z_entrada, z_salida, z_ruptura)

    z = ind["z"]
    z_prev = ind["z_prev"]
    z_salida_eff = ind["z_salida_eff"]
    z_ruptura_eff = ind["z_ruptura_eff"]

    valid = z.notna() & z_prev.notna()
    lado_negativo = z <= 0  # a que lado del ancla pertenece la barra actual

    # Largo el spread (comprar eurusd, vender usdchf): residuo muy barato y
    # ya girando hacia arriba (z_prev mas negativo que z), sin estar ya en
    # zona de ruptura del ancla.
    entradas_largo = valid & (z < -z_entrada) & (z > z_prev) & (z > -z_ruptura_eff)

    # Corto el spread (vender eurusd, comprar usdchf): residuo muy caro y ya
    # girando hacia abajo (z_prev mas alto que z).
    entradas_corto = valid & (z > z_entrada) & (z < z_prev) & (z < z_ruptura_eff)

    # Salidas: reversion hacia el ancla (|z| <= z_salida) o ruptura del ancla
    # (|z| >= z_ruptura). Particionadas por el signo de z para que salidas
    # largo/corto sean mutuamente excluyentes entre si y con las entradas.
    salidas_largo = valid & lado_negativo & ((z >= -z_salida_eff) | (z <= -z_ruptura_eff))
    salidas_corto = valid & (~lado_negativo) & ((z <= z_salida_eff) | (z >= z_ruptura_eff))

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto