import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dosis_rango": (1.0, 2.5, "float"),
    "ventana_sigma": (30, 260, "int"),
    "frac_cierre": (0.2, 0.7, "float"),
    "objetivo": (0.3, 3.5, "float"),
    "tenencia": (2, 18, "int"),
}


def indicators(df, dosis_rango, ventana_sigma, frac_cierre, objetivo, tenencia):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    ret = close.pct_change()
    sigma = ret.rolling(window=ventana_sigma, min_periods=ventana_sigma).std()

    prev_close = close.shift(1)
    true_range = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    rango_sigma_unidades = true_range / (sigma * close)

    rango_valido = (high > low)
    pos_cierre = (close - low) / (high - low).where(rango_valido)

    out = pd.DataFrame(index=df.index)
    out["sigma"] = sigma
    out["true_range"] = true_range
    out["rango_sigma_unidades"] = rango_sigma_unidades
    out["pos_cierre"] = pos_cierre
    return out


def generate_signals(df, dosis_rango, ventana_sigma, frac_cierre, objetivo, tenencia):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    idx = df.index

    ind = indicators(df, dosis_rango, ventana_sigma, frac_cierre, objetivo, tenencia)
    true_range = ind["true_range"]
    rango_sigma_unidades = ind["rango_sigma_unidades"]
    pos_cierre = ind["pos_cierre"]

    hora = pd.Series(idx.hour, index=idx)
    hora_operable = hora.isin([4, 8, 12, 16])
    hora_no_operable = hora.isin([0, 20])

    rango_ok = true_range > 0
    cond_dosis = rango_sigma_unidades >= dosis_rango
    cond_cierre = pos_cierre <= frac_cierre

    señal_entrada_cruda = (
        hora_operable
        & rango_ok
        & cond_dosis
        & cond_cierre
        & ind["sigma"].notna()
    )

    n = len(idx)
    entradas = np.zeros(n, dtype=bool)
    salidas = np.zeros(n, dtype=bool)

    close_arr = close.to_numpy()
    high_arr = high.to_numpy()
    low_arr = low.to_numpy()
    true_range_arr = true_range.to_numpy()
    señal_arr = señal_entrada_cruda.to_numpy()
    no_operable_arr = hora_no_operable.to_numpy()

    en_posicion = False
    precio_entrada = 0.0
    r_entrada = 0.0
    barras_en_posicion = 0
    objetivo_precio = 0.0

    for i in range(n):
        if en_posicion:
            barras_en_posicion += 1
            vencio = barras_en_posicion >= tenencia
            alcanzo_objetivo = close_arr[i] >= objetivo_precio

            salir_aqui = False
            if alcanzo_objetivo:
                salir_aqui = True
            elif vencio:
                if not no_operable_arr[i]:
                    salir_aqui = True
                # si es barra no operable, se posterga (no se marca salida aun)

            if salir_aqui:
                salidas[i] = True
                en_posicion = False
                precio_entrada = 0.0
                r_entrada = 0.0
                barras_en_posicion = 0
                objetivo_precio = 0.0
                continue

        if (not en_posicion) and señal_arr[i]:
            entradas[i] = True
            en_posicion = True
            precio_entrada = close_arr[i]
            r_entrada = true_range_arr[i]
            barras_en_posicion = 0
            if precio_entrada > 0:
                objetivo_precio = precio_entrada * (1.0 + objetivo * r_entrada / precio_entrada)
            else:
                objetivo_precio = precio_entrada

    entradas = pd.Series(entradas, index=idx)
    salidas = pd.Series(salidas, index=idx)
    return entradas, salidas