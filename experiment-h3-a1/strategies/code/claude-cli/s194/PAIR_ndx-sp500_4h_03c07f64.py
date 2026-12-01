import pandas as pd
import numpy as np

PARAM_SPACE = {
    "lookback": (60, 400, "int"),
    "entry_z": (1.0, 3.0, "float"),
    "exit_z": (0.1, 1.2, "float"),
    "hold_max": (10, 120, "int"),
}


def indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    close_a = df_a["close"]
    close_b = df_b["close"]

    r = np.log(close_a) - np.log(close_b)
    media = r.rolling(window=lookback, min_periods=lookback).mean()
    sigma = r.rolling(window=lookback, min_periods=lookback).std()

    z = (r - media) / sigma
    z = z.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df_a.index)
    out["log_ratio"] = r
    out["media"] = media
    out["sigma"] = sigma
    out["z"] = z
    return out


def generate_signals(df_a, df_b, lookback, entry_z, exit_z, hold_max):
    ind = indicators(df_a, df_b, lookback, entry_z, exit_z, hold_max)
    z = ind["z"]
    n = len(z)

    entradas_largo = pd.Series(False, index=z.index)
    salidas_largo = pd.Series(False, index=z.index)
    entradas_corto = pd.Series(False, index=z.index)
    salidas_corto = pd.Series(False, index=z.index)

    # Estado: 0 = plano, 1 = largo spread, -1 = corto spread.
    # Contrato: A = ndx, B = sp500.
    # "Corto el spread" (vender ndx, comprar sp500) = spread CARO -> z > entry_z.
    # No se opera el lado barato (z < -entry_z): solo se entra en el extremo
    # caro del Nasdaq, según el razonamiento de la idea.
    estado = 0
    barras_en_pos = 0
    z_vals = z.to_numpy()

    for i in range(n):
        zi = z_vals[i]

        if np.isnan(zi):
            barras_en_pos = barras_en_pos + 1 if estado != 0 else 0
            continue

        if estado == 0:
            if zi > entry_z:
                entradas_corto.iloc[i] = True
                estado = -1
                barras_en_pos = 0
        elif estado == -1:
            barras_en_pos += 1
            if abs(zi) < exit_z or barras_en_pos >= hold_max:
                salidas_corto.iloc[i] = True
                estado = 0
                barras_en_pos = 0

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto