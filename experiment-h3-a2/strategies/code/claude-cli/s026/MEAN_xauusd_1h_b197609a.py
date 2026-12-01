import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_ini": (0, 23, "int"),
    "ventana_horas": (2, 12, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "hold_bars": (2, 16, "int"),
}


def indicators(df, hora_ini, ventana_horas, k_sigma, n_vol, hold_bars):
    # Retorno logarítmico intrabarra (open->close de la propia barra, ya cerrada)
    log_ret = np.log(df["close"] / df["open"])

    # Volatilidad horaria estimada con las n_vol barras PREVIAS a la actual
    # (shift(1) antes del rolling para excluir la barra en curso)
    vol_prev = log_ret.shift(1).rolling(window=n_vol, min_periods=n_vol).std()

    # Retorno normalizado por esa volatilidad (para inspección/depuración)
    norm_ret = log_ret / vol_prev

    # Pertenencia de la hora de la barra a la ventana nocturna [hora_ini, hora_ini+ventana_horas)
    hour = df.index.hour.values
    offset = (hour - hora_ini) % 24
    in_window = (offset < ventana_horas).astype(int)

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "vol_prev": vol_prev,
            "norm_ret": norm_ret,
            "in_window": in_window,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_ini, ventana_horas, k_sigma, n_vol, hold_bars):
    ind = indicators(df, hora_ini, ventana_horas, k_sigma, n_vol, hold_bars)

    # Condición de capitulación evaluada sobre la barra ya cerrada:
    # dentro de la ventana horaria, retorno negativo, y magnitud > k_sigma * vol previa
    condicion = (
        (ind["in_window"] == 1)
        & (ind["log_ret"] < 0)
        & (ind["log_ret"].abs() > (k_sigma * ind["vol_prev"]))
    )
    condicion = condicion.fillna(False)

    # Se desplaza una barra: la señal calculada con el cierre de la barra t
    # se ejecuta en la apertura de la barra t+1
    entries = condicion.shift(1, fill_value=False).astype(bool)

    # Salida incondicional hold_bars barras después de la entrada
    exits = entries.shift(hold_bars, fill_value=False).astype(bool)

    return entries, exits