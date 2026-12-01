import pandas as pd
import numpy as np

PARAM_SPACE = {
    "k_sigma": (0.5, 3.0, "float"),
    "n_vol": (10, 60, "int"),
    "vol_pct": (0.2, 0.8, "float"),
    "close_pos_thresh": (0.2, 0.5, "float"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, k_sigma, n_vol, vol_pct, close_pos_thresh, hold_bars):
    # Retorno de la barra actual (usa solo close actual y close previo, sin futuro)
    ret = df["close"].pct_change()

    # Desviación de retornos sobre las n_vol barras terminadas en la barra actual
    ret_std = ret.rolling(n_vol, min_periods=n_vol).std()

    # Umbral de "actividad baja": percentil vol_pct del volumen sobre n_vol barras pasadas
    volume_threshold = df["volume"].rolling(n_vol, min_periods=n_vol).quantile(vol_pct)

    # Posición del cierre dentro del rango de la barra (0 = low, 1 = high)
    bar_range = (df["high"] - df["low"]).replace(0.0, np.nan)
    close_pos = (df["close"] - df["low"]) / bar_range

    # Punto medio del rango de cada barra (usado como referencia de salida)
    mid_range = (df["high"] + df["low"]) / 2.0

    out = pd.DataFrame(
        {
            "ret": ret,
            "ret_std": ret_std,
            "volume_threshold": volume_threshold,
            "close_pos": close_pos,
            "mid_range": mid_range,
        },
        index=df.index,
    )
    return out


def generate_signals(df, k_sigma, n_vol, vol_pct, close_pos_thresh, hold_bars):
    ind = indicators(df, k_sigma, n_vol, vol_pct, close_pos_thresh, hold_bars)

    # Condición de "salto sin confirmación de actividad": retorno muy negativo,
    # volumen bajo (por debajo del percentil vol_pct de las n_vol barras previas)
    # y cierre en la parte baja del rango de la barra.
    entry_cond = (
        (ind["ret"] < -k_sigma * ind["ret_std"])
        & (df["volume"] < ind["volume_threshold"])
        & (ind["close_pos"] < close_pos_thresh)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close_vals = df["close"].values
    entry_cond_vals = entry_cond.values
    mid_vals = ind["mid_range"].values

    in_position = False
    entry_i = -1
    trigger_mid = np.nan

    for i in range(n):
        if not in_position:
            if entry_cond_vals[i]:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                trigger_mid = mid_vals[i]
        else:
            bars_held = i - entry_i
            recovered = (not np.isnan(trigger_mid)) and (close_vals[i] > trigger_mid)
            if recovered or bars_held >= hold_bars:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                trigger_mid = np.nan

    return entries, exits