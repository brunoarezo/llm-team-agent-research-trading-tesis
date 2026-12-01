import pandas as pd
import numpy as np


PARAM_SPACE = {
    "hora_apertura": (7, 11, "int"),   # hora (en el índice de datos) de apertura de Fráncfort
    "vol_mult": (1.0, 4.0, "float"),   # múltiplo sobre la mediana de volumen del primer tramo
    "vol_n": (10, 60, "int"),          # nº de días históricos para la mediana de volumen
    "hold_bars": (1, 12, "int"),       # barras de 30min que se mantiene la posición
}


def indicators(df, hora_apertura, vol_mult, vol_n, hold_bars):
    idx = df.index

    is_first_bar = pd.Series(
        (idx.hour == hora_apertura) & (idx.minute == 0), index=idx
    )
    day = pd.Series(idx.normalize(), index=idx)

    bar_return = (df["close"] - df["open"]) / df["open"]

    first_bar_return_raw = bar_return.where(is_first_bar)
    first_bar_volume_raw = df["volume"].where(is_first_bar)

    # propaga hacia adelante SOLO dentro del mismo día: en cuanto la barra
    # inicial cierra, su valor queda "congelado" para el resto de la sesión
    first_bar_return = first_bar_return_raw.groupby(day).ffill()
    first_bar_volume = first_bar_volume_raw.groupby(day).ffill()

    # serie diaria (un valor por día) con el volumen de la barra inicial
    daily_first_volume = first_bar_volume_raw.groupby(day).first()

    min_periods = max(5, vol_n // 3)
    # shift(1) excluye el día en curso: la mediana usa solo días YA cerrados
    median_hist = (
        daily_first_volume.shift(1).rolling(vol_n, min_periods=min_periods).median()
    )

    median_first_bar_volume = day.map(median_hist)
    vol_ratio = first_bar_volume / median_first_bar_volume.replace(0, np.nan)

    condition = (first_bar_return > 0) & (vol_ratio > vol_mult)

    out = pd.DataFrame(index=idx)
    out["bar_return"] = bar_return
    out["is_first_bar"] = is_first_bar.astype(float)
    out["first_bar_return"] = first_bar_return
    out["first_bar_volume"] = first_bar_volume
    out["median_first_bar_volume"] = median_first_bar_volume
    out["vol_ratio"] = vol_ratio
    out["condition"] = condition.fillna(False).astype(float)

    return out


def generate_signals(df, hora_apertura, vol_mult, vol_n, hold_bars):
    ind = indicators(df, hora_apertura, vol_mult, vol_n, hold_bars)

    is_first_bar = ind["is_first_bar"].astype(bool)
    # barra siguiente a la que cierra el primer tramo: aquí ya se conoce
    # su retorno y volumen, por lo que se puede evaluar la condición
    is_second_bar = is_first_bar.shift(1).fillna(False).astype(bool)
    condition = ind["condition"].astype(bool)

    entries_raw = (condition & is_second_bar).to_numpy()
    is_first_bar_arr = is_first_bar.to_numpy()

    n = len(df.index)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_in_position = 0

    for i in range(n):
        if in_position:
            bars_in_position += 1
            # sale por tiempo (hold_bars) o al arrancar una nueva sesión
            # (proxy causal del cierre de la sesión europea, ya que no se
            # puede mirar hacia adelante para detectar la última barra
            # de la sesión actual)
            if bars_in_position >= hold_bars or is_first_bar_arr[i]:
                exits[i] = True
                in_position = False
                bars_in_position = 0
                continue

        if not in_position and entries_raw[i]:
            entries[i] = True
            in_position = True
            bars_in_position = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)

    return entries, exits