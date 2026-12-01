import numpy as np
import pandas as pd

PARAM_SPACE = {
    "ventana": (20, 200, "int"),
    "umbral_z": (1.0, 3.0, "float"),
    "umbral_salida": (0.1, 1.0, "float"),
    "hold_max": (10, 60, "int"),
    "vol_pctl": (0.70, 0.95, "float"),
}


def indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_pctl):
    idx = df_a.index.intersection(df_b.index)
    close_a = df_a.loc[idx, "close"]
    close_b = df_b.loc[idx, "close"]

    log_spread = np.log(close_a) - np.log(close_b)
    media = log_spread.rolling(ventana, min_periods=ventana).mean()
    desvest = log_spread.rolling(ventana, min_periods=ventana).std()

    z = (log_spread - media) / desvest.replace(0, np.nan)

    # Percentil histórico (no futuro) de la desvest reciente dentro de una ventana de 500 barras
    vol_rank = desvest.rolling(500, min_periods=ventana).apply(
        lambda x: (x.rank(pct=True).iloc[-1]) if len(x) > 0 else np.nan,
        raw=False,
    )

    out = pd.DataFrame(
        {
            "close_a": close_a,
            "close_b": close_b,
            "log_spread": log_spread,
            "media": media,
            "desvest": desvest,
            "z": z,
            "vol_rank": vol_rank,
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_pctl):
    ind = indicators(df_a, df_b, ventana, umbral_z, umbral_salida, hold_max, vol_pctl)
    z = ind["z"]
    vol_rank = ind["vol_rank"]
    n = len(ind)

    entradas_largo = pd.Series(False, index=ind.index)
    salidas_largo = pd.Series(False, index=ind.index)
    entradas_corto = pd.Series(False, index=ind.index)
    salidas_corto = pd.Series(False, index=ind.index)

    valid = z.notna() & vol_rank.notna()

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    z_vals = z.values
    vol_vals = vol_rank.values
    valid_vals = valid.values

    for i in range(n):
        if not valid_vals[i]:
            if posicion != 0:
                barras_en_posicion += 1
                if barras_en_posicion >= hold_max:
                    if posicion == 1:
                        salidas_largo.iloc[i] = True
                    else:
                        salidas_corto.iloc[i] = True
                    posicion = 0
                    barras_en_posicion = 0
            continue

        zi = z_vals[i]
        voli = vol_vals[i]

        if posicion == 0:
            no_cambio_nivel = voli < vol_pctl
            if zi < -umbral_z and no_cambio_nivel:
                entradas_largo.iloc[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif zi > umbral_z and no_cambio_nivel:
                entradas_corto.iloc[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if zi > -umbral_salida or barras_en_posicion >= hold_max:
                salidas_largo.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0
        elif posicion == -1:
            barras_en_posicion += 1
            if zi < umbral_salida or barras_en_posicion >= hold_max:
                salidas_corto.iloc[i] = True
                posicion = 0
                barras_en_posicion = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto