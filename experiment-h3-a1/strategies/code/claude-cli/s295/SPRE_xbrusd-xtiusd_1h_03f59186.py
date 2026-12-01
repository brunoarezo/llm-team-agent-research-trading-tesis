import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_win": (20, 200, "int"),
    "z_entry": (1.0, 3.0, "float"),
    "z_exit": (0.1, 1.0, "float"),
    "hold_max": (5, 120, "int"),
    "solape_off": (0.0, 1.0, "float"),
}


def _solape_mask(index, solape_off):
    # Solape aproximado de formación de precio conjunta Brent/WTI: sesión
    # europea (Brent) ~07-16 UTC y americana (WTI) ~13-21 UTC. Solape ~13-16 UTC.
    hours = index.hour
    en_solape = (hours >= 13) & (hours < 16)
    activo = solape_off >= 0.5
    if activo:
        return ~en_solape
    else:
        return pd.Series(True, index=index)


def indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, solape_off):
    common_index = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[common_index, "close"]
    close_b = df_b.loc[common_index, "close"]

    spread = np.log(close_a) - np.log(close_b)
    media = spread.rolling(window=z_win, min_periods=z_win).mean()
    desv = spread.rolling(window=z_win, min_periods=z_win).std()
    zscore = (spread - media) / desv.replace(0, np.nan)

    fuera_solape = _solape_mask(common_index, solape_off)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desv": desv,
            "zscore": zscore,
            "fuera_solape": fuera_solape,
        },
        index=common_index,
    )
    return out


def generate_signals(df_a, df_b, z_win, z_entry, z_exit, hold_max, solape_off):
    ind = indicators(df_a, df_b, z_win, z_entry, z_exit, hold_max, solape_off)
    z = ind["zscore"]
    fuera_solape = ind["fuera_solape"]

    n = len(z)
    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_pos = 0

    z_vals = z.to_numpy()
    fuera_vals = fuera_solape.to_numpy()

    for i in range(n):
        zi = z_vals[i]
        fi = fuera_vals[i]

        if np.isnan(zi):
            continue

        if posicion == 0:
            if fi and zi > z_entry:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_pos = 0
            elif fi and zi < -z_entry:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_pos = 0
        elif posicion == 1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_pos = 0
        elif posicion == -1:
            barras_en_pos += 1
            if abs(zi) < z_exit or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto