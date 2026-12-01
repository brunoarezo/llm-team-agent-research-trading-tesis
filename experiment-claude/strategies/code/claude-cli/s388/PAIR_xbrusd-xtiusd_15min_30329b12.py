import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (60, 400, "int"),
    "entry_z": (2.0, 3.5, "float"),
    "exit_z": (0.0, 0.5, "float"),
    "vol_pctl_max": (70.0, 98.0, "float"),
    "hold_max": (20, 300, "int"),
}


def _calc(df_a, df_b, ventana):
    dif = np.log(df_a["close"]) - np.log(df_b["close"])
    media = dif.rolling(ventana).mean()
    desv = dif.rolling(ventana).std()
    z = (dif - media) / desv
    vol_rank = desv.rolling(ventana).rank(pct=True)
    return dif, media, desv, z, vol_rank


def indicators(df_a, df_b, ventana, entry_z, exit_z, vol_pctl_max, hold_max):
    dif, media, desv, z, vol_rank = _calc(df_a, df_b, ventana)
    out = pd.DataFrame(index=df_a.index)
    out["dif"] = dif
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["vol_rank"] = vol_rank
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, vol_pctl_max, hold_max):
    dif, media, desv, z, vol_rank = _calc(df_a, df_b, ventana)
    n = len(df_a)

    entradas_largo = pd.Series(False, index=df_a.index)
    salidas_largo = pd.Series(False, index=df_a.index)
    entradas_corto = pd.Series(False, index=df_a.index)
    salidas_corto = pd.Series(False, index=df_a.index)

    z_vals = z.values
    vol_rank_vals = vol_rank.values
    vol_pctl_frac = vol_pctl_max / 100.0

    posicion = 0  # 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    for i in range(n):
        zi = z_vals[i]
        vri = vol_rank_vals[i]
        valid = np.isfinite(zi) and np.isfinite(vri)

        if posicion == 0:
            if valid and vri <= vol_pctl_frac:
                if zi < -entry_z:
                    entradas_largo.iloc[i] = True
                    posicion = 1
                    barras_en_pos = 0
                elif zi > entry_z:
                    entradas_corto.iloc[i] = True
                    posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if valid:
                if posicion == 1 and zi >= -exit_z:
                    salir = True
                elif posicion == -1 and zi <= exit_z:
                    salir = True
            if barras_en_pos >= hold_max:
                salir = True

            if salir:
                if posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto