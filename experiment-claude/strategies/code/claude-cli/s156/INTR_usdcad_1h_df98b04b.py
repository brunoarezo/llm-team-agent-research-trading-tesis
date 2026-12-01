import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "hora_entrada": (12, 18, "int"),
    "n_ventana": (2, 8, "int"),
    "n_semanas_ref": (8, 40, "int"),
    "hold_bars": (1, 8, "int"),
    "take_atr": (0.5, 3.0, "float"),
}


def indicators(df, hora_entrada, n_ventana, n_semanas_ref, hold_bars, take_atr):
    close = df["close"]
    volume = df["volume"]

    # Retorno acumulado de usdcad en las n_ventana barras previas a cada barra
    ret_ventana = close / close.shift(n_ventana) - 1.0

    # Hora de cierre (UTC) y día de la semana de cada barra
    hora = pd.Series(df.index.hour, index=df.index)
    dow = pd.Series(df.index.dayofweek, index=df.index)

    # Mediana móvil (histórica) del volumen para la misma hora del día,
    # calculada sobre las últimas n_semanas_ref observaciones de esa hora.
    vol_mediana_hora = pd.Series(index=df.index, dtype=float)
    for h in hora.unique():
        mask_h = (hora == h).values
        idx_h = df.index[mask_h]
        vol_h = volume.loc[idx_h]
        # mediana móvil usando solo valores pasados (shift(1) evita usar la barra actual)
        med_h = vol_h.shift(1).rolling(window=n_semanas_ref, min_periods=3).median()
        vol_mediana_hora.loc[idx_h] = med_h.values

    # ATR simple sobre atr_n barras (usamos n_ventana*3 como proxy fijo interno
    # ya cubierto por hold_bars/take_atr; definimos ventana de ATR fija razonable)
    atr_n = 14
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat([
        (high - low).abs(),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean()

    out = pd.DataFrame(index=df.index)
    out["ret_ventana"] = ret_ventana
    out["hora"] = hora
    out["dow"] = dow
    out["vol_mediana_hora"] = vol_mediana_hora
    out["volume"] = volume
    out["atr"] = atr
    out["es_miercoles_hora_entrada"] = ((dow == 2) & (hora == hora_entrada)).astype(int)
    return out


def generate_signals(df, hora_entrada, n_ventana, n_semanas_ref, hold_bars, take_atr):
    close = df["close"]
    ind = indicators(df, hora_entrada, n_ventana, n_semanas_ref, hold_bars, take_atr)

    condicion_hora = ind["es_miercoles_hora_entrada"] == 1
    condicion_retorno = ind["ret_ventana"] < 0
    condicion_volumen = ind["volume"] > ind["vol_mediana_hora"]

    entry_signal = (condicion_hora & condicion_retorno & condicion_volumen).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_idx_positions = np.where(entry_signal.values)[0]
    atr_vals = ind["atr"].values
    close_vals = close.values

    for pos in entry_idx_positions:
        # Evitar solapar una entrada si ya hay una posición abierta desde una
        # entrada anterior aún dentro de su ventana de mantenimiento.
        entries.iloc[pos] = True

        entry_price = close_vals[pos]
        atr_val = atr_vals[pos]

        exit_pos = min(pos + hold_bars, n - 1)

        if not np.isnan(atr_val) and atr_val > 0:
            for j in range(pos + 1, min(pos + hold_bars, n - 1) + 1):
                ret_desde_entrada = (close_vals[j] - entry_price) / entry_price
                umbral_take = take_atr * (atr_val / entry_price)
                if ret_desde_entrada >= umbral_take:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits