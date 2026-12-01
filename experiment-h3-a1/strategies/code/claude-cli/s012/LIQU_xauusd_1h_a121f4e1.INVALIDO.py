import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "k": (0.5, 3.0, "float"),
    "vol_lookback": (10, 40, "int"),
    "stat_lookback": (20, 100, "int"),
    "H": (2, 24, "int"),
    "m": (0.5, 3.0, "float"),
}


def _ny_window_flags(index):
    # Últimas dos barras horarias de la sesión de Nueva York (contado ~ 16:00-18:00 UTC,
    # equivalente a las 12:00-14:00 ET aprox., usamos 16:00 y 17:00 UTC como cierre de sesión).
    hours = index.hour
    is_window_bar = (hours == 16) | (hours == 17)
    is_window_end = (hours == 17)
    return is_window_bar, is_window_end


def indicators(df, k, vol_lookback, stat_lookback, H, m):
    close = df["close"]
    volume = df["volume"]

    is_window_bar, is_window_end = _ny_window_flags(df.index)

    # Cierre justo anterior al inicio de la ventana de cierre (dos barras antes del cierre de ventana)
    pre_window_close = close.shift(2)
    # R: rendimiento de la ventana de cierre ya completada, medido en la barra de fin de ventana
    R_raw = (close - pre_window_close) / pre_window_close
    R = R_raw.where(is_window_end)
    R = R.ffill()

    # Desviación típica de R sobre las últimas `stat_lookback` sesiones (usamos valores en fin de ventana)
    R_at_end = R_raw.where(is_window_end)
    S = R_at_end.rolling(stat_lookback, min_periods=max(5, stat_lookback // 3)).std()
    S = S.ffill()

    # Volumen acumulado de la ventana de cierre (suma de las dos barras) evaluado en la barra de fin de ventana
    window_volume = volume + volume.shift(1)
    window_volume_at_end = window_volume.where(is_window_end)
    median_window_volume = window_volume_at_end.rolling(
        vol_lookback, min_periods=max(3, vol_lookback // 3)
    ).median()
    median_window_volume = median_window_volume.ffill()
    window_volume_ffill = window_volume_at_end.ffill()

    # Cierre previo a la ventana, propagado hacia adelante hasta la próxima ventana
    pre_window_close_ffill = pre_window_close.where(is_window_end).ffill()

    out = pd.DataFrame(index=df.index)
    out["R"] = R
    out["S"] = S
    out["window_volume"] = window_volume_ffill
    out["median_window_volume"] = median_window_volume
    out["pre_window_close"] = pre_window_close_ffill
    out["is_window_end"] = is_window_end
    return out


def generate_signals(df, k, vol_lookback, stat_lookback, H, m):
    close = df["close"]
    ind = indicators(df, k, vol_lookback, stat_lookback, H, m)

    is_window_end = ind["is_window_end"]

    # Condición de desplazamiento bajista terminal y confirmación de volumen,
    # evaluadas SOLO en la barra de fin de ventana (dato ya cerrado).
    displacement_cond = ind["R"] < (-k * ind["S"])
    volume_cond = ind["window_volume"] > ind["median_window_volume"]

    trigger_at_end = is_window_end & displacement_cond & volume_cond

    # La entrada ocurre en la barra SIGUIENTE al cierre de la ventana (apertura de la barra posterior).
    entries = trigger_at_end.shift(1).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_idx = np.flatnonzero(entries.to_numpy())
    close_vals = close.to_numpy()
    pre_close_vals = ind["pre_window_close"].to_numpy()
    s_vals = ind["S"].to_numpy()

    for i in entry_idx:
        entry_price = close_vals[i]
        target = pre_close_vals[i]  # cierre previo a la ventana de desplazamiento
        stop_level = entry_price - m * s_vals[i] if not math.isnan(s_vals[i]) else -np.inf
        max_j = min(i + H, n - 1)
        exit_j = max_j  # por defecto, expiración temporal (b) se resuelve si no hay antes
        for j in range(i + 1, max_j + 1):
            price_j = close_vals[j]
            if not math.isnan(target) and price_j >= target:
                exit_j = j
                break
            if price_j <= stop_level:
                exit_j = j
                break
        else:
            exit_j = max_j
        if exit_j < n:
            exits.iloc[exit_j] = True

    return entries, exits