import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana_media": (50, 400, "int"),
    "umbral_entrada_z": (1.0, 3.0, "float"),
    "umbral_salida_z": (0.1, 1.5, "float"),
    "percentil_min": (0.0, 50.0, "float"),
    "hold_max": (24, 240, "int"),
}


def _spread_y_zscore(df_a, df_b, ventana_media, percentil_min):
    """
    df_a = gbpusd, df_b = eurusd (mismo orden que 'Instrumentos').
    spread = log(gbpusd) - beta*log(eurusd), con beta fijo = 1.
    Todo el cálculo es causal (rolling hacia atrás, sin center=True ni shift negativo).
    """
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a["close"].reindex(idx)
    close_b = df_b["close"].reindex(idx)

    log_a = np.log(close_a)
    log_b = np.log(close_b)
    spread = log_a - log_b

    media = spread.rolling(window=ventana_media, min_periods=ventana_media).mean()
    desv = spread.rolling(window=ventana_media, min_periods=ventana_media).std()

    z = (spread - media) / desv

    # Filtro de compresión: la desviación actual debe superar su propio
    # percentil bajo dentro de la misma ventana (calculado de forma trailing,
    # nunca sobre la serie completa).
    q = max(0.0, min(1.0, percentil_min / 100.0))
    umbral_desv = desv.rolling(window=ventana_media, min_periods=ventana_media).quantile(q)
    filtro_vol = desv >= umbral_desv

    return idx, spread, media, desv, z, filtro_vol


def indicators(df_a, df_b, ventana_media, umbral_entrada_z, umbral_salida_z, percentil_min, hold_max):
    idx, spread, media, desv, z, filtro_vol = _spread_y_zscore(
        df_a, df_b, ventana_media, percentil_min
    )

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["filtro_vol"] = filtro_vol
    out["umbral_entrada_z"] = float(umbral_entrada_z)
    out["umbral_salida_z"] = float(umbral_salida_z)
    return out


def generate_signals(df_a, df_b, ventana_media, umbral_entrada_z, umbral_salida_z, percentil_min, hold_max):
    idx, spread, media, desv, z, filtro_vol = _spread_y_zscore(
        df_a, df_b, ventana_media, percentil_min
    )

    n = len(idx)
    z_vals = z.to_numpy()
    filtro_vals = filtro_vol.to_numpy()

    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        fi = filtro_vals[i]

        if np.isnan(zi) or (not isinstance(fi, (bool, np.bool_)) and pd.isna(fi)):
            continue

        if posicion == 0:
            if bool(fi) and zi <= -umbral_entrada_z:
                entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif bool(fi) and zi >= umbral_entrada_z:
                entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            if posicion == 1:
                if abs(zi) <= umbral_salida_z or barras_en_pos >= hold_max:
                    salidas_largo[i] = True
                    posicion = 0
                    barras_en_pos = 0
            elif posicion == -1:
                if abs(zi) <= umbral_salida_z or barras_en_pos >= hold_max:
                    salidas_corto[i] = True
                    posicion = 0
                    barras_en_pos = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto