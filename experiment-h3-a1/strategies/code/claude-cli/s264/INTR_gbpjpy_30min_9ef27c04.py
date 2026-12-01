import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_inicio": (6, 10, "int"),
    "hora_entrada": (11, 15, "int"),
    "k_disp": (0.3, 3.0, "float"),
    "n_atr": (5, 30, "int"),
    "hold_bars": (1, 20, "int"),
}


def indicators(df, hora_inicio, hora_entrada, k_disp, n_atr, hold_bars):
    # hold_bars no participa en el cálculo de indicadores continuos (solo en la salida),
    # pero se declara para cumplir el contrato de parámetros explícitos.
    hour = df.index.hour
    minute = df.index.minute
    day = df.index.normalize()

    is_start_bar = pd.Series((hour == hora_inicio) & (minute == 0), index=df.index)

    # Open de la barra de hora_inicio, propagado hacia adelante SOLO dentro del mismo día
    # (ffill causal: nunca usa valores de barras futuras respecto al índice actual).
    start_open_raw = df["open"].where(is_start_bar)
    start_open = start_open_raw.groupby(day).ffill()

    # Cierre de la barra inmediatamente anterior (siempre causal).
    prev_close = df["close"].shift(1)

    # Desplazamiento acumulado (en unidades de precio) desde apertura de hora_inicio
    # hasta el cierre de la barra previa a la actual.
    r_abs = prev_close - start_open

    rango = df["high"] - df["low"]
    # Medias calculadas con barras estrictamente anteriores (shift(1)) para evitar
    # que la barra actual se autoincluya en su propio umbral de comparación.
    media_rango = rango.shift(1).rolling(n_atr, min_periods=n_atr).mean()
    media_volume = df["volume"].shift(1).rolling(n_atr, min_periods=n_atr).mean()

    out = pd.DataFrame(index=df.index)
    out["start_open"] = start_open
    out["prev_close"] = prev_close
    out["r_abs"] = r_abs
    out["rango"] = rango
    out["media_rango"] = media_rango
    out["media_volume"] = media_volume
    out["is_entry_bar"] = is_entry_bar_series(hour, minute, hora_entrada, df.index)
    return out


def is_entry_bar_series(hour, minute, hora_entrada, index):
    return pd.Series((hour == hora_entrada) & (minute == 0), index=index)


def generate_signals(df, hora_inicio, hora_entrada, k_disp, n_atr, hold_bars):
    ind = indicators(df, hora_inicio, hora_entrada, k_disp, n_atr, hold_bars)

    valid = ind["r_abs"].notna() & ind["media_rango"].notna() & ind["media_volume"].notna()
    cond_disp = ind["r_abs"] > (k_disp * ind["media_rango"])
    cond_vol = df["volume"] > ind["media_volume"]

    cond = ind["is_entry_bar"] & valid & cond_disp & cond_vol

    n = len(df)
    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    entry_positions = np.flatnonzero(cond.to_numpy())

    entries_arr = np.zeros(n, dtype=bool)
    exits_arr = np.zeros(n, dtype=bool)

    last_exit_idx = -1
    for pos in entry_positions:
        # Evitar entradas solapadas mientras ya hay una posición abierta.
        if pos <= last_exit_idx:
            continue

        entries_arr[pos] = True
        entry_low = low[pos]
        end_search = min(pos + hold_bars, n - 1)

        exit_pos = end_search
        for j in range(pos + 1, end_search + 1):
            if close[j] < entry_low:
                exit_pos = j
                break

        exits_arr[exit_pos] = True
        last_exit_idx = exit_pos

    entries = pd.Series(entries_arr, index=df.index)
    exits = pd.Series(exits_arr, index=df.index)
    return entries, exits