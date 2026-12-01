import numpy as np
import pandas as pd

# ltcusd = df_a (instrumento A), ethusd = df_b (instrumento B)
PARAM_SPACE = {
    "ventana": (100, 500, "int"),          # media/desv de anclaje larga del log-ratio
    "umbral_z": (1.0, 3.0, "float"),       # z-score mínimo para considerar dislocación
    "umbral_salida_z": (0.1, 1.5, "float"),# z-score por debajo del cual se cierra
    "min_dislocacion": (0.01, 0.15, "float"), # magnitud mínima absoluta del log-ratio vs su media
    "hold_max": (24, 500, "int"),          # barras máximas en posición
}


def _calc_core(df_a, df_b, ventana):
    log_ratio = np.log(df_a["close"]) - np.log(df_b["close"])
    media = log_ratio.rolling(window=ventana, min_periods=ventana).mean()
    desv = log_ratio.rolling(window=ventana, min_periods=ventana).std()
    z = (log_ratio - media) / desv.replace(0.0, np.nan)
    dislocacion = (log_ratio - media).abs()
    return log_ratio, media, desv, z, dislocacion


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida_z, min_dislocacion, hold_max):
    log_ratio, media, desv, z, dislocacion = _calc_core(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = log_ratio
    out["media_log_ratio"] = media
    out["desv_log_ratio"] = desv
    out["z"] = z
    out["dislocacion_abs"] = dislocacion
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida_z, min_dislocacion, hold_max):
    log_ratio, media, desv, z, dislocacion = _calc_core(df_a, df_b, ventana)

    valido = z.notna() & dislocacion.notna()

    cond_barato = valido & (z < -umbral_z) & (dislocacion > min_dislocacion)
    cond_caro = valido & (z > umbral_z) & (dislocacion > min_dislocacion)
    cond_salida_z = valido & (z.abs() < umbral_salida_z)

    n = len(df_a.index)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    cond_barato_vals = cond_barato.to_numpy()
    cond_caro_vals = cond_caro.to_numpy()
    cond_salida_vals = cond_salida_z.to_numpy()
    valido_vals = valido.to_numpy()

    position = 0  # 0 = flat, 1 = largo el spread (compra A / vende B), -1 = corto el spread
    bars_held = 0

    for i in range(n):
        if not valido_vals[i]:
            continue

        if position == 0:
            if cond_barato_vals[i]:
                position = 1
                bars_held = 0
                entradas_largo[i] = True
            elif cond_caro_vals[i]:
                position = -1
                bars_held = 0
                entradas_corto[i] = True
        elif position == 1:
            bars_held += 1
            if cond_salida_vals[i] or bars_held >= hold_max:
                salidas_largo[i] = True
                position = 0
                bars_held = 0
        elif position == -1:
            bars_held += 1
            if cond_salida_vals[i] or bars_held >= hold_max:
                salidas_corto[i] = True
                position = 0
                bars_held = 0

    idx = df_a.index
    return (
        pd.Series(entradas_largo, index=idx),
        pd.Series(salidas_largo, index=idx),
        pd.Series(entradas_corto, index=idx),
        pd.Series(salidas_corto, index=idx),
    )