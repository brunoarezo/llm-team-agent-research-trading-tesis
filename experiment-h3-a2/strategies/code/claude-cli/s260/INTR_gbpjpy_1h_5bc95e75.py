import pandas as pd
import numpy as np

PARAM_SPACE = {
    "h_ini": (0, 23, "int"),        # hora de servidor en la que empieza la ventana de libro fino
    "n_horas": (1, 8, "int"),       # duración de la ventana (cierre NY -> apertura Tokio)
    "vol_n": (10, 100, "int"),      # nº de barras 1h para estimar sigma de los retornos
    "k_sigma": (0.5, 4.0, "float"), # múltiplo de sigma que debe superar el desplome
    "hold_bars": (1, 12, "int"),    # nº máximo de barras en posición tras la entrada
}

# Múltiplo fijo (no libre) de la magnitud del desplome de entrada usado como distancia de stop.
_STOP_MULT = 1.5


def indicators(df, h_ini, n_horas, vol_n, k_sigma, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Retorno log de la barra ya cerrada (usa solo close[t] y close[t-1]).
    log_ret = np.log(close / close.shift(1))

    # Sigma calculada con las vol_n barras PREVIAS a la barra actual (shift(1) antes del rolling
    # para excluir explícitamente el retorno de la barra en curso, evitando fuga de información).
    sigma = log_ret.shift(1).rolling(window=vol_n, min_periods=vol_n).std()

    # Punto medio del rango de la propia barra (high/low ya cerrados, sin look-ahead).
    mid_range = (high + low) / 2.0

    # Hora de servidor de cada barra cerrada.
    hour = pd.Series(df.index.hour, index=df.index).astype(float)

    # Ventana de libro fino [h_ini, h_ini + n_horas) con envoltura horaria (mod 24).
    delta_hour = (hour - h_ini) % 24
    in_window = (delta_hour < n_horas).astype(float)

    # Magnitud del desplome relativa a sigma (indicador continuo para auditar el umbral).
    drop_ratio = (-log_ret) / sigma

    out = pd.DataFrame(
        {
            "log_ret": log_ret,
            "sigma": sigma,
            "mid_range": mid_range,
            "hour": hour,
            "in_window": in_window,
            "drop_ratio": drop_ratio,
        },
        index=df.index,
    )
    return out


def generate_signals(df, h_ini, n_horas, vol_n, k_sigma, hold_bars):
    ind = indicators(df, h_ini, n_horas, vol_n, k_sigma, hold_bars)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].to_numpy()
    log_ret = ind["log_ret"].to_numpy()
    sigma = ind["sigma"].to_numpy()
    mid_range = ind["mid_range"].to_numpy()
    in_window = ind["in_window"].to_numpy()

    in_position = False
    entry_i = -1
    ref_close = np.nan   # cierre de la barra anterior al desplome (nivel de recuperación)
    stop_price = np.nan

    for i in range(n):
        if not in_position:
            if i == 0:
                continue
            valid = not (np.isnan(sigma[i]) or np.isnan(log_ret[i]) or np.isnan(mid_range[i]))
            if not valid:
                continue

            is_window = in_window[i] > 0.5
            is_drop = log_ret[i] < 0.0
            is_big = abs(log_ret[i]) > k_sigma * sigma[i]
            not_recovered = close[i] < mid_range[i]

            if is_window and is_drop and is_big and not_recovered:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                ref_close = close[i - 1]
                drop_price_mag = abs(ref_close - close[i])
                stop_price = close[i] - _STOP_MULT * drop_price_mag
        else:
            bars_held = i - entry_i
            recovered = close[i] > ref_close
            stopped = close[i] <= stop_price
            timed_out = bars_held >= hold_bars

            if recovered or stopped or timed_out:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                ref_close = np.nan
                stop_price = np.nan

    # Si la serie termina con la posición todavía abierta, se fuerza el cierre en la última barra.
    if in_position:
        exits.iloc[-1] = True

    return entries, exits