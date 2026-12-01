import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entrada": (1.0, 3.0, "float"),
    "z_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 200, "int"),
    "vol_pctl_max": (0.7, 0.98, "float"),
}


def _compute_core(df_a, df_b, ventana):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(ventana, min_periods=ventana).mean()
    desviacion = r.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (r - media) / desviacion.replace(0.0, np.nan)

    ventana_larga = ventana * 3
    rank_pctl = desviacion.rolling(ventana_larga, min_periods=ventana_larga).apply(
        lambda x: (x[:-1] < x[-1]).sum() / (len(x) - 1) if len(x) > 1 else np.nan,
        raw=True,
    )

    return idx, r, media, desviacion, z, rank_pctl


def indicators(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_pctl_max):
    idx, r, media, desviacion, z, rank_pctl = _compute_core(df_a, df_b, ventana)

    out = pd.DataFrame(index=idx)
    out["spread_logratio"] = r
    out["media"] = media
    out["desviacion"] = desviacion
    out["z"] = z
    out["vol_percentil"] = rank_pctl
    return out


def generate_signals(df_a, df_b, ventana, z_entrada, z_salida, hold_max, vol_pctl_max):
    idx, r, media, desviacion, z, rank_pctl = _compute_core(df_a, df_b, ventana)

    n = len(idx)
    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    valido = z.notna() & rank_pctl.notna()
    vol_ok = rank_pctl < vol_pctl_max

    z_vals = z.values
    valido_vals = valido.values
    vol_ok_vals = vol_ok.values

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    entradas_largo_v = entradas_largo.values
    salidas_largo_v = salidas_largo.values
    entradas_corto_v = entradas_corto.values
    salidas_corto_v = salidas_corto.values

    for i in range(n):
        if not valido_vals[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if vol_ok_vals[i] and zi < -z_entrada:
                entradas_largo_v[i] = True
                posicion = 1
                barras_en_pos = 0
            elif vol_ok_vals[i] and zi > z_entrada:
                entradas_corto_v[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_largo_v[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_salida or barras_en_pos >= hold_max:
                salidas_corto_v[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto