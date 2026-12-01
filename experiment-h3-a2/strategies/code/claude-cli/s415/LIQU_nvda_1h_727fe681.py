import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n_dias": (5, 60, "int"),
    "umbral_tics": (0.4, 0.95, "float"),
    "max_caida": (0.002, 0.02, "float"),
    "hold_bars": (1, 6, "int"),
}


def _session_position(idx):
    """Posición ordinal de cada barra dentro de su sesión (fecha calendario)."""
    dates = pd.Series(idx.date, index=idx)
    pos = dates.groupby(dates).cumcount()
    return pos


def _session_bar_count(idx):
    """Cantidad total de barras de la sesión a la que pertenece cada barra."""
    dates = pd.Series(idx.date, index=idx)
    counts = dates.groupby(dates).transform("count")
    return counts


def indicators(df, n_dias, umbral_tics, max_caida, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]
    idx = df.index

    hour = pd.Series(idx.hour, index=idx)

    # Mediana del volumen de la MISMA hora del día en las n_dias sesiones previas,
    # desplazada una barra para no usar la barra actual.
    vol_por_hora = volume.groupby(hour)
    mediana_misma_hora = vol_por_hora.transform(
        lambda s: s.rolling(window=n_dias, min_periods=max(3, n_dias // 2)).median().shift(1)
    )

    ratio_tics = volume / mediana_misma_hora

    rango = (high - low).replace(0.0, np.nan)
    pos_en_rango = (close - low) / rango  # 0 = cierre en el mínimo, 1 = en el máximo

    retorno_barra = close / df["open"] - 1.0

    out = pd.DataFrame(index=idx)
    out["ratio_tics"] = ratio_tics
    out["pos_en_rango"] = pos_en_rango
    out["retorno_barra"] = retorno_barra
    out["mediana_misma_hora"] = mediana_misma_hora
    return out


def generate_signals(df, n_dias, umbral_tics, max_caida, hold_bars):
    ind = indicators(df, n_dias, umbral_tics, max_caida, hold_bars)
    idx = df.index
    close = df["close"]
    high = df["high"]

    pos_sesion = _session_position(idx)
    n_barras_sesion = _session_bar_count(idx)
    es_primera = pos_sesion == 0
    es_ultima = pos_sesion == (n_barras_sesion - 1)
    no_extremo = (~es_primera) & (~es_ultima)

    cond_liquidez = ind["ratio_tics"] < umbral_tics
    cond_retroceso_barra = ind["pos_en_rango"] < (1.0 / 3.0)
    cond_caida_ordenada = (ind["retorno_barra"] < 0) & (ind["retorno_barra"] > -max_caida)

    entries = (
        cond_liquidez
        & cond_retroceso_barra
        & cond_caida_ordenada
        & no_extremo
    ).fillna(False)

    # Salida: pasadas hold_bars barras desde la entrada, o antes si el cierre
    # supera el máximo de la barra de entrada, o forzoso al final de sesión.
    n = len(df)
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    pos_sesion_arr = pos_sesion.to_numpy()
    n_barras_arr = n_barras_sesion.to_numpy()

    for ep in entry_positions:
        entry_high = high_arr[ep]
        exit_pos = None
        max_i = min(n - 1, ep + hold_bars)
        for i in range(ep + 1, max_i + 1):
            # cierre forzoso si es última barra de su sesión
            if pos_sesion_arr[i] == (n_barras_arr[i] - 1):
                exit_pos = i
                break
            # salida anticipada si el cierre supera el máximo de la barra de entrada
            if close_arr[i] > entry_high:
                exit_pos = i
                break
        if exit_pos is None:
            exit_pos = max_i
        exits.iloc[exit_pos] = True

    return entries, exits