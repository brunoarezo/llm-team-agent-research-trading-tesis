import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_horas": (4, 16, "float"),
    "pctl_rango": (0.2, 0.6, "float"),
    "barras_semana": (14, 42, "int"),
    "hold_bars": (8, 30, "int"),
}


def _is_friday_window(idx, ventana_horas):
    dow = idx.dayofweek  # 4 = viernes
    # minutos hasta la medianoche del viernes (cierre semanal aproximado)
    horas_hasta_medianoche = (23 - idx.hour) + (60 - idx.minute) / 60.0
    en_viernes = dow == 4
    en_ventana = horas_hasta_medianoche <= ventana_horas
    return en_viernes & en_ventana


def indicators(df, ventana_horas, pctl_rango, barras_semana, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    rolling_high = high.rolling(window=int(barras_semana), min_periods=int(barras_semana)).max()
    rolling_low = low.rolling(window=int(barras_semana), min_periods=int(barras_semana)).min()
    rango_semana = rolling_high - rolling_low

    # posicion relativa del cierre dentro del rango de las ultimas barras_semana barras
    # (close - min) / (max - min), usando solo datos ya cerrados hasta la barra actual
    pos_en_rango = (close - rolling_low) / rango_semana.replace(0, np.nan)

    es_viernes_tardio = _is_friday_window(df.index, ventana_horas).astype(float)

    out = pd.DataFrame(index=df.index)
    out["rolling_high"] = rolling_high
    out["rolling_low"] = rolling_low
    out["rango_semana"] = rango_semana
    out["pos_en_rango"] = pos_en_rango
    out["es_viernes_tardio"] = es_viernes_tardio
    out["pctl_rango"] = float(pctl_rango)

    return out


def generate_signals(df, ventana_horas, pctl_rango, barras_semana, hold_bars):
    ind = indicators(df, ventana_horas, pctl_rango, barras_semana, hold_bars)

    es_viernes_tardio = ind["es_viernes_tardio"] > 0.5
    cierre_debil = ind["pos_en_rango"] <= pctl_rango
    rango_valido = ind["rango_semana"].notna() & (ind["rango_semana"] > 0)

    entries = es_viernes_tardio & cierre_debil & rango_valido
    entries = entries.fillna(False)

    close = df["close"]
    n = len(df)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entries.to_numpy())
    rolling_high_at_entry = ind["rolling_high"].to_numpy()
    close_vals = close.to_numpy()
    hold = int(hold_bars)

    for pos in entry_positions:
        nivel_salida_anticipada = rolling_high_at_entry[pos]
        limite_tiempo = min(pos + hold, n - 1)

        salida_marcada = False
        for j in range(pos + 1, limite_tiempo + 1):
            if not np.isnan(nivel_salida_anticipada) and close_vals[j] > nivel_salida_anticipada:
                exits.iloc[j] = True
                salida_marcada = True
                break
        if not salida_marcada:
            exits.iloc[limite_tiempo] = True

    return entries, exits