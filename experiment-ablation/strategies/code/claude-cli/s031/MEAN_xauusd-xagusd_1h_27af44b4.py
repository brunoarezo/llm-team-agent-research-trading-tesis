import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.0, "float"),
    "stop_z": (2.5, 6.0, "float"),
    "max_bars": (10, 120, "int"),
}


def _sesion_valida(index):
    return (index.hour >= 12) & (index.hour < 20)


def indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_bars):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=ventana, min_periods=ventana).mean()
    desv = spread.rolling(window=ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desv.replace(0.0, np.nan)

    sesion_ok = pd.Series(_sesion_valida(idx), index=idx)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "z": z,
            "sesion_ok": sesion_ok,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_bars):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, stop_z, max_bars)
    z = ind["z"]
    sesion_ok = ind["sesion_ok"]
    n = len(ind)

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    z_vals = z.to_numpy()
    sesion_vals = sesion_ok.to_numpy()
    valid = ~np.isnan(z_vals)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    ent_l = np.zeros(n, dtype=bool)
    sal_l = np.zeros(n, dtype=bool)
    ent_c = np.zeros(n, dtype=bool)
    sal_c = np.zeros(n, dtype=bool)

    for i in range(n):
        if not valid[i]:
            continue

        zi = z_vals[i]

        if posicion == 0:
            if sesion_vals[i]:
                if zi < -entry_z:
                    posicion = 1
                    barras_en_pos = 0
                    ent_l[i] = True
                elif zi > entry_z:
                    posicion = -1
                    barras_en_pos = 0
                    ent_c[i] = True
        else:
            barras_en_pos += 1
            salir = False

            if abs(zi) < exit_z:
                salir = True
            elif abs(zi) > stop_z:
                salir = True
            elif barras_en_pos >= max_bars:
                salir = True

            if salir:
                if posicion == 1:
                    sal_l[i] = True
                else:
                    sal_c[i] = True
                posicion = 0
                barras_en_pos = 0

    entradas_largo = pd.Series(ent_l, index=ind.index)
    salidas_largo = pd.Series(sal_l, index=ind.index)
    entradas_corto = pd.Series(ent_c, index=ind.index)
    salidas_corto = pd.Series(sal_c, index=ind.index)

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto