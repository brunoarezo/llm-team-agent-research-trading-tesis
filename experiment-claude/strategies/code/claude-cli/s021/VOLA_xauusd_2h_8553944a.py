import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_vol": (10, 40, "int"),
    "n_ventana": (60, 250, "int"),
    "pct_bajo": (0.10, 0.40, "float"),
    "pct_alto": (0.60, 0.90, "float"),
    "hold_bars": (5, 60, "int"),
}


def indicators(df, n_vol, n_ventana, pct_bajo, pct_alto, hold_bars):
    close = df["close"]
    log_ret = np.log(close / close.shift(1))

    # Volatilidad realizada: desviación típica de los retornos de las n_vol barras cerradas
    # (shift(1) para que la barra actual no entre en su propio cálculo)
    vol_real = log_ret.rolling(window=n_vol, min_periods=n_vol).std().shift(1)

    # Percentiles móviles de esa volatilidad sobre una ventana larga previa
    umbral_bajo = vol_real.rolling(window=n_ventana, min_periods=n_ventana).quantile(pct_bajo)
    umbral_alto = vol_real.rolling(window=n_ventana, min_periods=n_ventana).quantile(pct_alto)

    out = pd.DataFrame(index=df.index)
    out["log_ret"] = log_ret
    out["vol_real"] = vol_real
    out["umbral_bajo"] = umbral_bajo
    out["umbral_alto"] = umbral_alto
    return out


def generate_signals(df, n_vol, n_ventana, pct_bajo, pct_alto, hold_bars):
    ind = indicators(df, n_vol, n_ventana, pct_bajo, pct_alto, hold_bars)

    vol_real = ind["vol_real"]
    umbral_bajo = ind["umbral_bajo"]
    umbral_alto = ind["umbral_alto"]

    valido = vol_real.notna() & umbral_bajo.notna() & umbral_alto.notna()

    cond_entrada = valido & (vol_real < umbral_bajo)
    cond_salida_vol = valido & (vol_real > umbral_alto)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    en_posicion = False
    barras_desde_entrada = 0

    cond_entrada_arr = cond_entrada.to_numpy()
    cond_salida_vol_arr = cond_salida_vol.to_numpy()

    for i in range(n):
        if en_posicion:
            barras_desde_entrada += 1
            salir = cond_salida_vol_arr[i] or (barras_desde_entrada >= hold_bars)
            if salir:
                exits.iloc[i] = True
                en_posicion = False
                barras_desde_entrada = 0
        else:
            if cond_entrada_arr[i]:
                entries.iloc[i] = True
                en_posicion = True
                barras_desde_entrada = 0

    return entries, exits