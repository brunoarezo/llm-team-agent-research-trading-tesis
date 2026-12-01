import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.5, "float"),
    "drift_max": (0.2, 2.0, "float"),
    "hold_max": (5, 60, "int"),
}


def _spread_stats(df_a, df_b, ventana):
    close_a = df_a["close"].astype(float)
    close_b = df_b["close"].reindex(df_a.index).astype(float)

    s = np.log(close_a) - np.log(close_b)

    ventana_larga = int(round(3 * ventana))

    media = s.rolling(ventana, min_periods=ventana).mean()
    desv = s.rolling(ventana, min_periods=ventana).std()
    z = (s - media) / desv

    media_larga = s.rolling(ventana_larga, min_periods=ventana_larga).mean()
    desv_larga = s.rolling(ventana_larga, min_periods=ventana_larga).std()

    return s, media, desv, z, media_larga, desv_larga


def indicators(df_a, df_b, ventana, z_entry, z_exit, drift_max, hold_max):
    s, media, desv, z, media_larga, desv_larga = _spread_stats(df_a, df_b, ventana)

    drift = (media - media_larga).abs()
    umbral_drift = drift_max * desv_larga
    banda_estable = drift < umbral_drift

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["drift"] = drift
    out["umbral_drift"] = umbral_drift
    out["banda_estable"] = banda_estable
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, drift_max, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, drift_max, hold_max)

    z_vals = ind["z"].to_numpy()
    estable_vals = ind["banda_estable"].to_numpy()
    valido_vals = (~ind["z"].isna() & ~ind["banda_estable"].isna()).to_numpy()

    n = len(ind)
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    hold_max_int = int(round(hold_max))
    estado = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]
        estable_i = bool(estable_vals[i])

        if estado == 0:
            if estable_i and zi < -z_entry:
                entradas_largo[i] = True
                estado = 1
                barras_en_pos = 0
            elif estable_i and zi > z_entry:
                entradas_corto[i] = True
                estado = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            reversion = abs(zi) < z_exit
            tiempo_agotado = barras_en_pos >= hold_max_int
            banda_rota = not estable_i

            if reversion or tiempo_agotado or banda_rota:
                if estado == 1:
                    salidas_largo[i] = True
                else:
                    salidas_corto[i] = True
                estado = 0
                barras_en_pos = 0

    idx = ind.index
    entradas_largo = pd.Series(entradas_largo, index=idx)
    salidas_largo = pd.Series(salidas_largo, index=idx)
    entradas_corto = pd.Series(entradas_corto, index=idx)
    salidas_corto = pd.Series(salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto