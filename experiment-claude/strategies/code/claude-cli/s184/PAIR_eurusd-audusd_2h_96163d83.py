import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (30, 150, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 120, "int"),
    "percentil_std_min": (0.0, 0.4, "float"),
}


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_std_min):
    combined = pd.DataFrame({"a": df_a["close"], "b": df_b["close"]}).dropna()

    log_ratio = np.log(combined["a"] / combined["b"])
    media_movil = log_ratio.rolling(ventana, min_periods=ventana).mean()
    desviacion = log_ratio.rolling(ventana, min_periods=ventana).std(ddof=0)
    desviacion_segura = desviacion.replace(0.0, np.nan)
    z_score = (log_ratio - media_movil) / desviacion_segura

    def _percentil_ultimo(x):
        return (x <= x[-1]).mean()

    std_percentil = desviacion.rolling(ventana, min_periods=ventana).apply(_percentil_ultimo, raw=True)

    out = pd.DataFrame(
        {
            "log_ratio": log_ratio,
            "media_movil": media_movil,
            "desviacion": desviacion,
            "z_score": z_score,
            "std_percentil": std_percentil,
        },
        index=combined.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_std_min):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_max, percentil_std_min)
    z = ind["z_score"]
    std_pct = ind["std_percentil"]
    idx = z.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0
    bars_in_position = 0

    z_vals = z.to_numpy()
    p_vals = std_pct.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        pi = p_vals[i]
        if np.isnan(zi) or np.isnan(pi):
            continue

        filtro_ok = pi >= percentil_std_min

        if position == 0:
            if zi < -umbral_entrada and filtro_ok:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_position = 0
            elif zi > umbral_entrada and filtro_ok:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_position = 0
        elif position == 1:
            bars_in_position += 1
            if abs(zi) < umbral_salida or bars_in_position >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_position = 0
        elif position == -1:
            bars_in_position += 1
            if abs(zi) < umbral_salida or bars_in_position >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_position = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto