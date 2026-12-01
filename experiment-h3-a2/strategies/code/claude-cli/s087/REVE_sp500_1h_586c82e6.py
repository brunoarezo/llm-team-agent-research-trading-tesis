import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "n_larga": (50, 300, "int"),
    "n_caida": (3, 20, "int"),
    "k_caida": (1.0, 4.0, "float"),
    "hold_max": (5, 60, "int"),
}


def indicators(df, n_vol, n_larga, n_caida, k_caida, hold_max):
    close = df["close"]
    log_close = np.log(close)
    r = log_close.diff()

    vol = r.rolling(n_vol).std()
    sma_larga = close.rolling(n_larga).mean()
    vol_mediana_larga = vol.rolling(n_larga).median()

    max_reciente = log_close.rolling(n_caida).max()
    caida = (log_close - max_reciente) / vol

    sma_caida = close.rolling(n_caida).mean()

    hora = pd.Series(df.index.hour, index=df.index)
    sesion = (hora >= 13) & (hora <= 21)

    out = pd.DataFrame(index=df.index)
    out["r"] = r
    out["vol"] = vol
    out["sma_larga"] = sma_larga
    out["vol_mediana_larga"] = vol_mediana_larga
    out["caida"] = caida
    out["sma_caida"] = sma_caida
    out["sesion"] = sesion
    out["tendencia_ok"] = close > sma_larga
    return out


def generate_signals(df, n_vol, n_larga, n_caida, k_caida, hold_max):
    close = df["close"]
    ind = indicators(df, n_vol, n_larga, n_caida, k_caida, hold_max)

    vol_max = 1.25  # margen fijo de régimen de volatilidad (no escala tamaño, solo filtra)
    stop_vol = 1.5  # múltiplo fijo de volatilidad para la invalidación de stop

    regimen_ok = ind["vol"] < (vol_max * ind["vol_mediana_larga"])
    condicion_entrada = (
        ind["tendencia_ok"]
        & (ind["caida"] < -k_caida)
        & regimen_ok
        & ind["sesion"]
    )

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = close.values
    sma_caida_vals = ind["sma_caida"].values
    vol_vals = ind["vol"].values
    cond_vals = condicion_entrada.values
    valid_vals = (
        ind["caida"].notna()
        & ind["vol"].notna()
        & ind["sma_larga"].notna()
        & ind["vol_mediana_larga"].notna()
        & ind["sma_caida"].notna()
    ).values

    en_posicion = False
    precio_entrada = 0.0
    vol_entrada = 0.0
    barras_en_posicion = 0

    for i in range(n):
        if not en_posicion:
            if valid_vals[i] and cond_vals[i]:
                entries.iloc[i] = True
                en_posicion = True
                precio_entrada = close_vals[i]
                vol_entrada = vol_vals[i]
                barras_en_posicion = 0
        else:
            barras_en_posicion += 1
            precio_actual = close_vals[i]
            recupero = precio_actual >= sma_caida_vals[i]
            tiempo_agotado = barras_en_posicion >= hold_max
            stop_invalidacion = precio_actual < (
                precio_entrada - stop_vol * vol_entrada * precio_entrada
            )

            if recupero or tiempo_agotado or stop_invalidacion:
                exits.iloc[i] = True
                en_posicion = False

    return entries, exits