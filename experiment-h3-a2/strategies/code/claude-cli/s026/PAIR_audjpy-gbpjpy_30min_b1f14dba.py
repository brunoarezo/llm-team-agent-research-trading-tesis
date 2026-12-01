import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ventana": (20, 150, "int"),
    "umbral_entrada": (1.0, 3.0, "float"),
    "umbral_salida": (0.0, 1.0, "float"),
    "hold_bars": (10, 100, "int"),
    "vol_percentil_max": (0.70, 0.98, "float"),
}


def _log_spread(df_a, df_b):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    idx = log_a.index.intersection(log_b.index)
    return log_a.reindex(idx), log_b.reindex(idx), idx


def indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_bars, vol_percentil_max):
    log_a, log_b, idx = _log_spread(df_a, df_b)

    spread = log_a - log_b
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)

    z_score = (spread - media) / desviacion.replace(0.0, np.nan)

    # percentil móvil de la desviación típica sobre sus últimas 200 observaciones
    # (rank causal: solo mira hacia atrás, sin usar información futura)
    vol_rank = desviacion.rolling(window=200, min_periods=ventana).apply(
        lambda x: (x <= x[-1]).sum() / len(x), raw=True
    )

    out = pd.DataFrame(index=idx)
    out["log_a"] = log_a
    out["log_b"] = log_b
    out["spread"] = spread
    out["media"] = media
    out["desviacion"] = desviacion
    out["z_score"] = z_score
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_bars, vol_percentil_max):
    ind = indicators(df_a, df_b, ventana, umbral_entrada, umbral_salida, hold_bars, vol_percentil_max)
    idx = ind.index

    z = ind["z_score"]
    vol_rank = ind["vol_rank"]

    valido = z.notna() & vol_rank.notna()
    regimen_normal = vol_rank <= vol_percentil_max

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    valido_vals = valido.values
    regimen_vals = regimen_normal.values

    for i in range(len(idx)):
        if not valido_vals[i]:
            if posicion != 0:
                barras_en_posicion += 1
            continue

        zi = z_vals[i]

        if posicion == 0:
            if regimen_vals[i] and zi < -umbral_entrada:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif regimen_vals[i] and zi > umbral_entrada:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            if posicion == 1:
                if zi > -umbral_salida or barras_en_posicion >= hold_bars:
                    salidas_largo.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            elif posicion == -1:
                if zi < umbral_salida or barras_en_posicion >= hold_bars:
                    salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto