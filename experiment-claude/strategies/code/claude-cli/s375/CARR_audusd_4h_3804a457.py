import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ma_lenta": (20, 120, "int"),
    "ventana_dd": (10, 60, "int"),
    "dd_max": (0.5, 4.0, "float"),
    "dd_salida": (1.0, 6.0, "float"),
}


def indicators(df, ma_lenta, ventana_dd, dd_max, dd_salida):
    close = df["close"]

    media_lenta = close.rolling(ma_lenta).mean()

    retornos = close.pct_change()
    std_ventana = retornos.rolling(ventana_dd).std()

    max_cierres = close.rolling(ventana_dd).max()
    drawdown_entrada = (max_cierres - close) / std_ventana.replace(0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["media_lenta"] = media_lenta
    out["std_ventana"] = std_ventana
    out["max_cierres_ventana"] = max_cierres
    out["drawdown_entrada"] = drawdown_entrada
    return out


def generate_signals(df, ma_lenta, ventana_dd, dd_max, dd_salida):
    close = df["close"]

    media_lenta = close.rolling(ma_lenta).mean()
    retornos = close.pct_change()
    std_ventana = retornos.rolling(ventana_dd).std()
    max_cierres = close.rolling(ventana_dd).max()
    drawdown_entrada = (max_cierres - close) / std_ventana.replace(0, np.nan)

    condicion_entrada = (close > media_lenta) & (drawdown_entrada < dd_max)

    n = len(df)
    entradas = pd.Series(False, index=df.index)
    salidas = pd.Series(False, index=df.index)

    en_posicion = False
    max_desde_entrada = -np.inf

    close_vals = close.values
    media_vals = media_lenta.values
    std_vals = std_ventana.values
    cond_vals = condicion_entrada.values

    for i in range(n):
        if not en_posicion:
            if cond_vals[i]:
                entradas.iloc[i] = True
                en_posicion = True
                max_desde_entrada = close_vals[i]
        else:
            if close_vals[i] > max_desde_entrada:
                max_desde_entrada = close_vals[i]

            std_actual = std_vals[i]
            if std_actual is not None and not np.isnan(std_actual) and std_actual > 0:
                dd_actual = (max_desde_entrada - close_vals[i]) / std_actual
            else:
                dd_actual = 0.0

            media_actual = media_vals[i]
            salir_por_dd = dd_actual > dd_salida
            salir_por_media = (
                not np.isnan(media_actual) and close_vals[i] < media_actual
            )

            if salir_por_dd or salir_por_media:
                salidas.iloc[i] = True
                en_posicion = False
                max_desde_entrada = -np.inf

    return entradas, salidas