import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (0, 7, "int"),
    "lookback_bars": (3, 16, "int"),
    "hold_bars": (2, 8, "int"),
    "vol_cap": (0.8, 2.5, "float"),
}


def indicators(df, hora_entrada, lookback_bars, hold_bars, vol_cap):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno de la ventana previa YA CERRADA: cierre de la barra anterior
    # frente al cierre de hace lookback_bars barras (todo con shift >=1).
    close_prev = close.shift(1)
    close_prev_lb = close.shift(1 + lookback_bars)
    ret_prev_window = (close_prev - close_prev_lb) / close_prev_lb

    # Rango verdadero (true range) de la ventana cerrada [t-lookback_bars, t-1]
    high_roll = high.shift(1).rolling(lookback_bars).max()
    low_roll = low.shift(1).rolling(lookback_bars).min()
    tr_window = high_roll - low_roll

    # Mediana de las últimas 20 ventanas equivalentes de ese mismo true range,
    # calculada SOLO con datos ya cerrados (shift(1) ya aplicado dentro de tr_window).
    tr_median20 = tr_window.rolling(20).median()
    vol_ratio = tr_window / tr_median20

    hora = df.index.hour
    es_hora_entrada = pd.Series(hora == hora_entrada, index=df.index)

    # Máximo de las lookback_bars barras previas a la entrada (ya cerradas).
    max_prev_lb = high.shift(1).rolling(lookback_bars).max()

    out = pd.DataFrame(
        {
            "ret_prev_window": ret_prev_window,
            "tr_window": tr_window,
            "tr_median20": tr_median20,
            "vol_ratio": vol_ratio,
            "es_hora_entrada": es_hora_entrada.astype(float),
            "max_prev_lb": max_prev_lb,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, lookback_bars, hold_bars, vol_cap):
    ind = indicators(df, hora_entrada, lookback_bars, hold_bars, vol_cap)

    close = df["close"]

    cond_hora = ind["es_hora_entrada"] > 0.5
    cond_ret_negativo = ind["ret_prev_window"] < 0
    cond_vol_ok = ind["vol_ratio"] <= vol_cap

    entries = cond_hora & cond_ret_negativo & cond_vol_ok
    entries = entries.fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.where(entries.values)[0]
    max_prev_lb_vals = ind["max_prev_lb"].values
    close_vals = close.values

    for i in entry_idx:
        # Salida por tiempo fijo
        time_exit_idx = i + hold_bars
        ref_max = max_prev_lb_vals[i]

        # Buscamos la primera salida entre i+1 y time_exit_idx (inclusive),
        # ya sea por cierre por encima del máximo previo a la entrada, o por tiempo.
        j = i + 1
        limit = min(time_exit_idx, n - 1)
        exit_set = False
        while j <= limit:
            if not np.isnan(ref_max) and close_vals[j] > ref_max:
                exits.iloc[j] = True
                exit_set = True
                break
            j += 1
        if not exit_set and time_exit_idx < n:
            exits.iloc[time_exit_idx] = True
        elif not exit_set and time_exit_idx >= n:
            # no hay suficientes barras futuras; se sale en la última disponible
            exits.iloc[n - 1] = True

    return entries, exits