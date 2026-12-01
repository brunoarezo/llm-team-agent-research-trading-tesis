import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (3, 40, "int"),
}


def _session_bar_index(df):
    dias = df.index.normalize()
    cambio = dias != pd.Series(dias).shift(1).values
    return pd.Series(np.cumsum(cambio) - np.cumsum(cambio)[0], index=df.index) - \
           pd.Series(cambio, index=df.index).groupby(dias).cumsum().where(cambio, 0).groupby(dias).transform("max") * 0 + \
           pd.Series(range(len(df)), index=df.index).groupby(dias).cumcount()


def indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(ventana, min_periods=ventana).mean()
    desv = spread.rolling(ventana, min_periods=ventana).std()
    z = (spread - media) / desv

    barra_sesion = _session_bar_index(close_a.to_frame())

    out = pd.DataFrame(index=idx)
    out["spread"] = spread
    out["media"] = media
    out["desv"] = desv
    out["z"] = z
    out["barra_sesion"] = barra_sesion
    return out


def generate_signals(df_a, df_b, ventana, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, ventana, z_entry, z_exit, hold_max)
    z = ind["z"]
    barra_sesion = ind["barra_sesion"]

    n = len(ind)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    en_posicion = 0  # 0 sin posicion, 1 largo spread, -1 corto spread
    barras_en_pos = 0

    z_vals = z.values
    puede_abrir = (barra_sesion.values > 0)

    for i in range(n):
        zi = z_vals[i]
        valido = not np.isnan(zi)

        if en_posicion == 0:
            if valido and puede_abrir[i]:
                if zi <= -z_entry:
                    entradas_largo.iloc[i] = True
                    en_posicion = 1
                    barras_en_pos = 0
                elif zi >= z_entry:
                    entradas_corto.iloc[i] = True
                    en_posicion = -1
                    barras_en_pos = 0
        else:
            barras_en_pos += 1
            salir = False
            if valido and abs(zi) <= z_exit:
                salir = True
            elif barras_en_pos >= hold_max:
                salir = True

            if salir:
                if en_posicion == 1:
                    salidas_largo.iloc[i] = True
                else:
                    salidas_corto.iloc[i] = True
                en_posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto