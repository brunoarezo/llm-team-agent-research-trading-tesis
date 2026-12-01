import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "ventana_disp": (10, 100, "int"),
    "pct_disp": (0.2, 0.8, "float"),
    "hold_max": (10, 200, "int"),
}


def _calcular_base(df_a, df_b, ventana, ventana_disp):
    log_a = np.log(df_a["close"])
    log_b = np.log(df_b["close"])
    s = log_a - log_b
    media = s.rolling(window=ventana, min_periods=ventana).mean()
    desv = s.rolling(window=ventana, min_periods=ventana).std()
    z = (s - media) / desv

    cambios_s = s.diff()
    disp = cambios_s.rolling(window=ventana_disp, min_periods=ventana_disp).std()

    disp_pctl = disp.rolling(window=500, min_periods=ventana_disp).apply(
        lambda ventana_vals: (ventana_vals <= ventana_vals.iloc[-1]).mean(),
        raw=False,
    )

    return s, media, desv, z, disp, disp_pctl


def indicators(df_a, df_b, ventana, umbral_z, ventana_disp, pct_disp, hold_max):
    s, media, desv, z, disp, disp_pctl = _calcular_base(df_a, df_b, ventana, ventana_disp)

    out = pd.DataFrame(index=df_a.index)
    out["spread"] = s
    out["media_spread"] = media
    out["desv_spread"] = desv
    out["z"] = z
    out["disp"] = disp
    out["disp_percentil"] = disp_pctl
    out["regimen_disp_baja"] = disp_pctl < pct_disp
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, ventana_disp, pct_disp, hold_max):
    s, media, desv, z, disp, disp_pctl = _calcular_base(df_a, df_b, ventana, ventana_disp)

    valido = z.notna() & disp_pctl.notna()
    regimen_disp_baja = disp_pctl < pct_disp

    spread_barato = valido & regimen_disp_baja & (z < -umbral_z)
    spread_caro = valido & regimen_disp_baja & (z > umbral_z)

    n = len(df_a)
    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.to_numpy()
    barato_vals = spread_barato.to_numpy()
    caro_vals = spread_caro.to_numpy()
    valido_vals = valido.to_numpy()

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        zi = z_vals[i]
        zi_valido = valido_vals[i] and not np.isnan(zi)

        if en_largo:
            barras_en_pos += 1
            salir = (zi_valido and zi >= 0.0) or (barras_en_pos >= hold_max)
            if salir:
                sal_l[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = (zi_valido and zi <= 0.0) or (barras_en_pos >= hold_max)
            if salir:
                sal_c[i] = True
                en_corto = False
                barras_en_pos = 0

        if not en_largo and not en_corto:
            if barato_vals[i]:
                ent_l[i] = True
                en_largo = True
                barras_en_pos = 0
            elif caro_vals[i]:
                ent_c[i] = True
                en_corto = True
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=df_a.index)
    salidas_largo = pd.Series(sal_l, index=df_a.index)
    entradas_corto = pd.Series(ent_c, index=df_a.index)
    salidas_corto = pd.Series(sal_c, index=df_a.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto