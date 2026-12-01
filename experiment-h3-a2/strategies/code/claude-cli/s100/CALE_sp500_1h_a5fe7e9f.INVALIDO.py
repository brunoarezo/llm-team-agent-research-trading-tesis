import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_cierre": (14, 23, "int"),
    "hora_salida": (0, 10, "int"),
    "n_tendencia": (10, 100, "int"),
    "hold_max": (5, 40, "int"),
}


def indicators(df, hora_cierre, hora_salida, n_tendencia, hold_max):
    sma_tendencia = df["close"].rolling(window=n_tendencia, min_periods=n_tendencia).mean()
    hora = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    return pd.DataFrame(
        {
            "sma_tendencia": sma_tendencia,
            "hora": hora,
            "dia_semana": dow,
        },
        index=df.index,
    )


def generate_signals(df, hora_cierre, hora_salida, n_tendencia, hold_max):
    idx = df.index
    n = len(idx)

    close = df["close"]
    sma_tendencia = close.rolling(window=n_tendencia, min_periods=n_tendencia).mean()

    hour = idx.hour
    dow = idx.dayofweek  # 0 = lunes, 4 = viernes

    es_viernes_cierre = (dow == 4) & (hour == hora_cierre)
    es_lunes_salida = (dow == 0) & (hour == hora_salida)
    tendencia_alcista = close > sma_tendencia

    entry_cond = (es_viernes_cierre & tendencia_alcista).to_numpy()
    exit_hour_cond = es_lunes_salida.to_numpy()

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            # Salida en la barra del lunes correspondiente, o salida forzada
            # tras hold_max barras si esa barra nunca llega (p.ej. festivo).
            if exit_hour_cond[i] or bars_held >= hold_max:
                exits_arr[i] = True
                in_position = False
                bars_held = 0
                continue

        if (not in_position) and entry_cond[i]:
            entries_arr[i] = True
            in_position = True
            bars_held = 0

    entries = pd.Series(entries_arr, index=idx)
    exits = pd.Series(exits_arr, index=idx)

    return entries, exits