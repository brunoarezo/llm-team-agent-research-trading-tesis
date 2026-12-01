import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.0, 1.5, "float"),
    "hold_max": (5, 100, "int"),
    "vol_max": (1.2, 4.0, "float"),
}


def indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    spread = close_a * close_b

    media = spread.rolling(ventana, min_periods=ventana).mean()
    desviacion = spread.rolling(ventana, min_periods=ventana).std(ddof=0)
    z = (spread - media) / desviacion.replace(0.0, np.nan)

    vol_n = max(5, ventana // 4)
    retorno = spread.pct_change()
    vol_real = retorno.rolling(vol_n, min_periods=vol_n).std(ddof=0)
    vol_mediana = vol_real.rolling(ventana, min_periods=ventana).median()
    vol_ratio = vol_real / vol_mediana.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "spread": spread,
            "media": media,
            "desviacion": desviacion,
            "z": z,
            "vol_real": vol_real,
            "vol_mediana": vol_mediana,
            "vol_ratio": vol_ratio,
        },
        index=df_a.index,
    )
    return out


def generate_signals(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_max):
    ind = indicators(df_a, df_b, ventana, entry_z, exit_z, hold_max, vol_max)

    z = ind["z"].values
    vol_ratio = ind["vol_ratio"].values
    z_ok = ind["z"].notna().values

    idx = df_a.index
    n = len(idx)

    entradas_largo = pd.Series(False, index=idx)
    salidas_largo = pd.Series(False, index=idx)
    entradas_corto = pd.Series(False, index=idx)
    salidas_corto = pd.Series(False, index=idx)

    position = 0
    bars_in_pos = 0

    for i in range(n):
        if not z_ok[i]:
            continue

        zi = z[i]
        vi = vol_ratio[i]
        vol_permitido = (not np.isnan(vi)) and (vi <= vol_max)

        if position == 0:
            if vol_permitido and zi < -entry_z:
                entradas_largo.iloc[i] = True
                position = 1
                bars_in_pos = 0
            elif vol_permitido and zi > entry_z:
                entradas_corto.iloc[i] = True
                position = -1
                bars_in_pos = 0
        elif position == 1:
            bars_in_pos += 1
            if zi >= -exit_z or bars_in_pos >= hold_max:
                salidas_largo.iloc[i] = True
                position = 0
                bars_in_pos = 0
        elif position == -1:
            bars_in_pos += 1
            if zi <= exit_z or bars_in_pos >= hold_max:
                salidas_corto.iloc[i] = True
                position = 0
                bars_in_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto