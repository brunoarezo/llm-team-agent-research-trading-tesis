import numpy as np
import pandas as pd

PARAM_SPACE = {
    "n_z": (20, 120, "int"),
    "n_largo": (150, 600, "int"),
    "k_banda": (0.3, 2.0, "float"),
    "z_ent": (1.2, 3.0, "float"),
    "hold_max": (10, 96, "int"),
}


def _ratio_z(df_a, df_b, n_z, n_largo, k_banda, z_ent, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]
    idx = close_a.index.intersection(close_b.index)
    close_a = close_a.loc[idx]
    close_b = close_b.loc[idx]

    r = np.log(close_a) - np.log(close_b)

    media_corta = r.rolling(n_z, min_periods=n_z).mean()
    desv_corta = r.rolling(n_z, min_periods=n_z).std()
    # ventana cerrada antes de t: usamos valores hasta t-1
    media_corta = media_corta.shift(1)
    desv_corta = desv_corta.shift(1)

    z = (r - media_corta) / desv_corta.replace(0, np.nan)

    media_larga = r.rolling(n_largo, min_periods=n_largo).mean().shift(1)
    desv_larga = r.rolling(n_largo, min_periods=n_largo).std().shift(1)

    filtro_estacionario = (media_corta - media_larga).abs() < (k_banda * desv_larga)

    out = pd.DataFrame(index=idx)
    out["r"] = r
    out["media_corta"] = media_corta
    out["desv_corta"] = desv_corta
    out["media_larga"] = media_larga
    out["desv_larga"] = desv_larga
    out["z"] = z
    out["filtro_estacionario"] = filtro_estacionario
    return out


def indicators(df_a, df_b, n_z, n_largo, k_banda, z_ent, hold_max):
    return _ratio_z(df_a, df_b, n_z, n_largo, k_banda, z_ent, hold_max)


def generate_signals(df_a, df_b, n_z, n_largo, k_banda, z_ent, hold_max):
    ind = _ratio_z(df_a, df_b, n_z, n_largo, k_banda, z_ent, hold_max)
    z = ind["z"]
    filtro = ind["filtro_estacionario"].fillna(False)
    valido = z.notna() & filtro

    entradas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    z_abs_corte = 2.0 * z_ent
    z_reversion = 0.25

    en_largo = False
    en_corto = False
    barras_en_pos = 0

    z_vals = z.to_numpy()
    valido_vals = valido.to_numpy()
    n = len(z_vals)

    el = np.zeros(n, dtype=bool)
    ec = np.zeros(n, dtype=bool)
    sl = np.zeros(n, dtype=bool)
    sc = np.zeros(n, dtype=bool)

    for i in range(n):
        zt = z_vals[i]
        ok = valido_vals[i]
        zt_valido = ok and not np.isnan(zt)

        if en_largo:
            barras_en_pos += 1
            salir = False
            if zt_valido and abs(zt) <= z_reversion:
                salir = True
            elif zt_valido and abs(zt) > z_abs_corte:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                sl[i] = True
                en_largo = False
                barras_en_pos = 0
        elif en_corto:
            barras_en_pos += 1
            salir = False
            if zt_valido and abs(zt) <= z_reversion:
                salir = True
            elif zt_valido and abs(zt) > z_abs_corte:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True
            if salir:
                sc[i] = True
                en_corto = False
                barras_en_pos = 0
        else:
            if zt_valido:
                if zt <= -z_ent:
                    el[i] = True
                    en_largo = True
                    barras_en_pos = 0
                elif zt >= z_ent:
                    ec[i] = True
                    en_corto = True
                    barras_en_pos = 0

    entradas_largo = pd.Series(el, index=ind.index)
    salidas_largo = pd.Series(sl, index=ind.index)
    entradas_corto = pd.Series(ec, index=ind.index)
    salidas_corto = pd.Series(sc, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto