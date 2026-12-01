import numpy as np
import pandas as pd

PARAM_SPACE = {
    "z_n": (20, 200, "int"),
    "z_in": (1.0, 3.0, "float"),
    "z_out": (0.0, 1.5, "float"),
    "min_gap": (1, 20, "int"),
    "hold_max": (10, 100, "int"),
}


def _zscore(log_price, z_n):
    media = log_price.rolling(window=z_n, min_periods=z_n).mean()
    sigma = log_price.rolling(window=z_n, min_periods=z_n).std(ddof=0)
    sigma = sigma.replace(0.0, np.nan)
    return (log_price - media) / sigma


def indicators(df_a, df_b, z_n, z_in, z_out, min_gap, hold_max):
    log_a = np.log(df_a["close"])
    log_b = -np.log(df_b["close"])

    z_a = _zscore(log_a, z_n)
    z_b = _zscore(log_b, z_n)
    spread_z = (z_a - z_b).rename("spread_z")

    # Barras desde el ultimo cruce por cero del spread. Se calcula con un
    # bucle causal sobre arrays NUEVOS (np.full/np.zeros), nunca mutando
    # arrays tomados directamente de un objeto pandas: eso es lo que
    # provocaba "assignment destination is read-only" en el intento previo
    # (pandas puede entregar buffers de solo lectura vía .values/.to_numpy
    # sin copy=True bajo Copy-on-Write).
    spread_vals = spread_z.to_numpy(dtype=float, copy=True)
    n = len(spread_vals)
    bars_since_cross = np.full(n, np.nan, dtype=float)

    contador = np.nan
    signo_prev = 0.0
    for i in range(n):
        val = spread_vals[i]
        if np.isnan(val):
            continue
        signo = 1.0 if val > 0 else (-1.0 if val < 0 else 0.0)
        if signo_prev != 0.0 and signo != 0.0 and signo != signo_prev:
            contador = 0.0
        elif np.isnan(contador):
            contador = 0.0
        else:
            contador += 1.0
        bars_since_cross[i] = contador
        if signo != 0.0:
            signo_prev = signo

    out = pd.DataFrame(index=df_a.index)
    out["z_a"] = z_a
    out["z_b"] = z_b
    out["spread_z"] = spread_z
    out["bars_since_cross"] = bars_since_cross
    return out


def generate_signals(df_a, df_b, z_n, z_in, z_out, min_gap, hold_max):
    ind = indicators(df_a, df_b, z_n, z_in, z_out, min_gap, hold_max)

    spread_vals = ind["spread_z"].to_numpy(dtype=float, copy=True)
    gap_vals = ind["bars_since_cross"].to_numpy(dtype=float, copy=True)
    n = len(spread_vals)
    idx = df_a.index

    # Arrays booleanos recien creados (np.zeros) -> siempre son escribibles,
    # a diferencia de vistas obtenidas directamente de un DataFrame/Series.
    entradas_largo = np.zeros(n, dtype=bool)
    salidas_largo = np.zeros(n, dtype=bool)
    entradas_corto = np.zeros(n, dtype=bool)
    salidas_corto = np.zeros(n, dtype=bool)

    posicion = 0  # 0 = plano, 1 = largo spread, -1 = corto spread
    barras_en_posicion = 0

    for i in range(n):
        z = spread_vals[i]
        gap = gap_vals[i]
        if np.isnan(z) or np.isnan(gap):
            continue

        if posicion == 0:
            if z <= -z_in and gap >= min_gap:
                entradas_largo[i] = True
                posicion = 1
                barras_en_posicion = 0
            elif z >= z_in and gap >= min_gap:
                entradas_corto[i] = True
                posicion = -1
                barras_en_posicion = 0
        elif posicion == 1:
            barras_en_posicion += 1
            if abs(z) <= z_out or barras_en_posicion >= hold_max:
                salidas_largo[i] = True
                posicion = 0
                barras_en_posicion = 0
        else:  # posicion == -1
            barras_en_posicion += 1
            if abs(z) <= z_out or barras_en_posicion >= hold_max:
                salidas_corto[i] = True
                posicion = 0
                barras_en_posicion = 0

    entradas_largo = pd.Series(entradas_largo, index=idx, name="entradas_largo")
    salidas_largo = pd.Series(salidas_largo, index=idx, name="salidas_largo")
    entradas_corto = pd.Series(entradas_corto, index=idx, name="entradas_corto")
    salidas_corto = pd.Series(salidas_corto, index=idx, name="salidas_corto")

    return entradas_largo, salidas_largo, entradas_corto, salidas_corto