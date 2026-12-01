import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (3.0, 6.0, "float"),
    "vol_percentil": (0.80, 0.98, "float"),
}


def _log_ratio(df_a, df_b):
    return np.log(df_a["close"]) - np.log(df_b["close"])


def _z_score(r, ventana):
    media = r.shift(1).rolling(window=ventana, min_periods=ventana).mean()
    desv = r.shift(1).rolling(window=ventana, min_periods=ventana).std()
    z = (r - media) / desv
    return media, desv, z


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, vol_percentil):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    r = _log_ratio(df_a, df_b)
    media, desv, z = _z_score(r, ventana)

    ventana_larga = 4 * ventana
    desv_prev = desv.shift(1)
    umbral_desv = desv_prev.rolling(
        window=ventana_larga, min_periods=ventana_larga
    ).quantile(vol_percentil)
    regimen_estable = desv <= umbral_desv

    out = pd.DataFrame(index=idx)
    out["log_ratio"] = r
    out["media"] = media
    out["desviacion"] = desv
    out["z_score"] = z
    out["umbral_desviacion"] = umbral_desv
    out["regimen_estable"] = regimen_estable
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, vol_percentil):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, vol_percentil)
    z = ind["z_score"]
    estable = ind["regimen_estable"].fillna(False)
    valido = z.notna() & estable

    entradas_largo = valido & (z < -entry_z)
    entradas_corto = valido & (z > entry_z)

    z_abs = z.abs()
    salidas_por_reversion = z.notna() & (z_abs < exit_z)
    salidas_por_stop = z.notna() & (z_abs > stop_z)
    salidas = salidas_por_reversion | salidas_por_stop

    salidas_largo = salidas.copy()
    salidas_corto = salidas.copy()

    entradas_largo = entradas_largo.fillna(False)
    entradas_corto = entradas_corto.fillna(False)
    salidas_largo = salidas_largo.fillna(False)
    salidas_corto = salidas_corto.fillna(False)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto