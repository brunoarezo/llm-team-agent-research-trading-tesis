import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_media": (20, 200, "int"),
    "k_z": (1.0, 3.0, "float"),
    "k_salida": (0.1, 1.0, "float"),
    "k_vol_min": (0.3, 1.2, "float"),
    "hold_max": (10, 200, "int"),
}


def _spread(df_a, df_b):
    # df_a = usdcad, df_b = audusd
    # ambas patas expresadas como dolar corto: -ln(usdcad) - ln(audusd)
    return -np.log(df_a["close"]) - np.log(df_b["close"])


def indicators(df_a, df_b, n_media, k_z, k_salida, k_vol_min, hold_max):
    idx = df_a.index.intersection(df_b.index)
    df_a = df_a.loc[idx]
    df_b = df_b.loc[idx]

    s = _spread(df_a, df_b)

    media = s.rolling(n_media, min_periods=n_media).mean()
    desv = s.rolling(n_media, min_periods=n_media).std()
    z = (s - media) / desv

    # rango verdadero medio del spread (proxy de volatilidad reciente)
    rango_abs = s.diff().abs()
    atr_spread = rango_abs.rolling(n_media, min_periods=n_media).mean()
    mediana_larga = atr_spread.expanding(min_periods=n_media).median()

    out = pd.DataFrame(index=idx)
    out["spread"] = s
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["atr_spread"] = atr_spread
    out["mediana_larga"] = mediana_larga
    out["filtro_vol_ok"] = atr_spread >= (k_vol_min * mediana_larga)

    return out


def generate_signals(df_a, df_b, n_media, k_z, k_salida, k_vol_min, hold_max):
    ind = indicators(df_a, df_b, n_media, k_z, k_salida, k_vol_min, hold_max)

    idx = ind.index
    z = ind["z"]
    vol_ok = ind["filtro_vol_ok"].fillna(False)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    z_valido = z.notna()

    entra_largo_raw = z_valido & vol_ok & (z < -k_z)
    entra_corto_raw = z_valido & vol_ok & (z > k_z)
    sale_por_z = z_valido & (z.abs() <= k_salida)

    posicion = 0  # 0 = plana, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    entra_largo_vals = entra_largo_raw.to_numpy()
    entra_corto_vals = entra_corto_raw.to_numpy()
    sale_z_vals = sale_por_z.to_numpy()
    z_valido_vals = z_valido.to_numpy()

    out_entradas_largo = np.zeros(len(idx), dtype=bool)
    out_salidas_largo = np.zeros(len(idx), dtype=bool)
    out_entradas_corto = np.zeros(len(idx), dtype=bool)
    out_salidas_corto = np.zeros(len(idx), dtype=bool)

    for i in range(len(idx)):
        if posicion == 0:
            if entra_largo_vals[i]:
                out_entradas_largo[i] = True
                posicion = 1
                barras_en_pos = 0
            elif entra_corto_vals[i]:
                out_entradas_corto[i] = True
                posicion = -1
                barras_en_pos = 0
        else:
            barras_en_pos += 1
            debe_salir = False
            if z_valido_vals[i] and sale_z_vals[i]:
                debe_salir = True
            if barras_en_pos >= hold_max:
                debe_salir = True

            if debe_salir:
                if posicion == 1:
                    out_salidas_largo[i] = True
                else:
                    out_salidas_corto[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(out_entradas_largo, index=idx)
    salidas_largo = pd.Series(out_salidas_largo, index=idx)
    entradas_corto = pd.Series(out_entradas_corto, index=idx)
    salidas_corto = pd.Series(out_salidas_corto, index=idx)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto