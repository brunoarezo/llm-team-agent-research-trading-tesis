import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "vent": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "z_salida": (0.0, 0.75, "float"),
    "hold_max": (6, 60, "int"),
    "vol_min_pct": (0.1, 0.6, "float"),
}


def _spread_zscore(df_a, df_b, vent):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    spread = log_a - log_b
    media = spread.rolling(window=vent, min_periods=vent).mean()
    desv = spread.rolling(window=vent, min_periods=vent).std()
    z = (spread - media) / desv
    return spread, media, desv, z


def indicators(df_a, df_b, vent, umbral_z, z_salida, hold_max, vol_min_pct):
    spread, media, desv, z = _spread_zscore(df_a, df_b, vent)

    desv_rank = desv.rolling(window=500, min_periods=vent).rank(pct=True)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = spread
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["desv_rank_pct"] = desv_rank
    return out


def generate_signals(df_a, df_b, vent, umbral_z, z_salida, hold_max, vol_min_pct):
    spread, media, desv, z = _spread_zscore(df_a, df_b, vent)
    desv_rank = desv.rolling(window=500, min_periods=vent).rank(pct=True)

    vol_ok = desv_rank > vol_min_pct

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_vals = z.to_numpy()
    vol_ok_vals = vol_ok.to_numpy()

    pos = 0  # 0 = sin posicion, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_largo = np.zeros(n, dtype=bool)
    sal_largo = np.zeros(n, dtype=bool)
    ent_corto = np.zeros(n, dtype=bool)
    sal_corto = np.zeros(n, dtype=bool)

    for i in range(n):
        zv = z_vals[i]
        valido = vol_ok_vals[i] and not math.isnan(zv) if not pd.isna(zv) else False

        if pd.isna(zv):
            if pos != 0:
                barras_en_pos += 1
            continue

        if pos == 0:
            if valido and zv < -umbral_z:
                ent_largo[i] = True
                pos = 1
                barras_en_pos = 0
            elif valido and zv > umbral_z:
                ent_corto[i] = True
                pos = -1
                barras_en_pos = 0
        elif pos == 1:
            barras_en_pos += 1
            if abs(zv) < z_salida or barras_en_pos >= hold_max:
                sal_largo[i] = True
                pos = 0
                barras_en_pos = 0
        elif pos == -1:
            barras_en_pos += 1
            if abs(zv) < z_salida or barras_en_pos >= hold_max:
                sal_corto[i] = True
                pos = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_largo, index=idx)
    salidas_largo = pd.Series(sal_largo, index=idx)
    entradas_corto = pd.Series(ent_corto, index=idx)
    salidas_corto = pd.Series(sal_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto