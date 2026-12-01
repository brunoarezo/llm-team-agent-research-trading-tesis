import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "dosis": (0.1, 1.5, "float"),
    "ventana_sigma": (40, 220, "int"),
    "objetivo": (0.5, 3.0, "float"),
    "tenencia": (1, 5, "int"),
}


def indicators(df, dosis, ventana_sigma, objetivo, tenencia):
    close = df["close"]
    open_ = df["open"]

    # Retorno interno de la propia barra, calculado en TODAS las barras,
    # en una sola columna sin huecos.
    R = close / open_ - 1.0

    # Desviacion tipica rodante de R sobre las ultimas ventana_sigma barras,
    # exigiendo ventana_sigma observaciones completas, desplazada una barra
    # para que S_t no incluya R_t.
    S = R.rolling(window=ventana_sigma, min_periods=ventana_sigma).std()
    S = S.shift(1)

    hora = df.index.hour
    es_hora_14 = pd.Series(hora == 14, index=df.index)

    umbral = -dosis * S

    out = pd.DataFrame(index=df.index)
    out["R"] = R
    out["S"] = S
    out["umbral"] = umbral
    out["es_hora_14"] = es_hora_14
    out["objetivo_abs_R"] = objetivo * R.abs()
    return out


def generate_signals(df, dosis, ventana_sigma, objetivo, tenencia):
    ind = indicators(df, dosis, ventana_sigma, objetivo, tenencia)
    close = df["close"]
    n = len(df)

    R = ind["R"]
    umbral = ind["umbral"]
    es_hora_14 = ind["es_hora_14"]

    cond_entrada_base = (R <= umbral) & umbral.notna() & es_hora_14

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    posicion_abierta = False
    idx_entrada = -1
    precio_entrada = np.nan
    objetivo_ret = np.nan

    cond_arr = cond_entrada_base.to_numpy()
    close_arr = close.to_numpy()

    for i in range(n):
        if not posicion_abierta:
            if cond_arr[i]:
                entries.iloc[i] = True
                posicion_abierta = True
                idx_entrada = i
                precio_entrada = close_arr[i]
                objetivo_ret = objetivo * abs(R.iloc[i])
        else:
            barras_transcurridas = i - idx_entrada
            ret_actual = close_arr[i] / precio_entrada - 1.0

            cierra_por_tiempo = barras_transcurridas >= tenencia
            cierra_por_objetivo = (
                not math.isnan(objetivo_ret) and ret_actual >= objetivo_ret
            )

            if cierra_por_tiempo or cierra_por_objetivo:
                exits.iloc[i] = True
                posicion_abierta = False
                idx_entrada = -1
                precio_entrada = np.nan
                objetivo_ret = np.nan

    return entries, exits