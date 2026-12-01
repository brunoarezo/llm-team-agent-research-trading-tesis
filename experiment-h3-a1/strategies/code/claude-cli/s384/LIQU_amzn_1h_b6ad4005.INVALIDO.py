import pandas as pd
import numpy as np

PARAM_SPACE = {
    "sweep_lookback": (5, 40, "int"),
    "vol_mult": (1.1, 3.0, "float"),
    "vol_sma_window": (20, 80, "int"),
    "conc_frac": (0.2, 0.8, "float"),
    "hold_max": (2, 20, "int"),
}


def indicators(df, sweep_lookback, vol_mult, vol_sma_window, conc_frac, hold_max):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    volume = df["volume"]

    # Mínimo de las sweep_lookback barras ANTERIORES a la barra actual
    # (excluye la barra actual, por eso se calcula sobre el shift(1))
    prior_min_low = low.shift(1).rolling(sweep_lookback).min()

    # Barrido de mínimos: el low de la barra actual perfora ese mínimo previo
    sweep = low < prior_min_low

    # SMA de volumen calculada hasta la barra anterior (sin incluir la actual)
    vol_sma_prev = volume.shift(1).rolling(vol_sma_window).mean()
    vol_ratio = volume / vol_sma_prev
    vol_expansion = vol_ratio > vol_mult

    # Concesión de precio dentro de la barra: cuánto rebotó el close desde el low
    bar_range = (high - low).replace(0, np.nan)
    concession = (close - low) / bar_range
    concession_ok = concession > conc_frac

    # Filtro de estructura: tendencia alcista de fondo
    sma200 = close.rolling(200).mean()
    structure_ok = close > sma200

    out = pd.DataFrame(index=df.index)
    out["prior_min_low"] = prior_min_low
    out["sweep"] = sweep.astype(float)
    out["vol_ratio"] = vol_ratio
    out["vol_expansion"] = vol_expansion.astype(float)
    out["concession"] = concession
    out["concession_ok"] = concession_ok.astype(float)
    out["sma200"] = sma200
    out["structure_ok"] = structure_ok.astype(float)
    out["close_prev_sweep_bar"] = close  # referencia para salida
    return out


def generate_signals(df, sweep_lookback, vol_mult, vol_sma_window, conc_frac, hold_max):
    close = df["close"]
    low = df["low"]
    high = df["high"]
    volume = df["volume"]

    ind = indicators(df, sweep_lookback, vol_mult, vol_sma_window, conc_frac, hold_max)

    # Condición completa evaluada EN la barra de barrido (barra cerrada)
    sweep_bar_signal = (
        (ind["sweep"] > 0.5)
        & (ind["vol_expansion"] > 0.5)
        & (ind["concession_ok"] > 0.5)
        & (ind["structure_ok"] > 0.5)
    )

    # La entrada se decide "con la barra previa ya cerrada": se opera en la
    # barra siguiente a la barra de barrido, usando la señal desplazada 1.
    entries = sweep_bar_signal.shift(1).fillna(False).astype(bool)

    # close de la barra anterior a la de barrido (nivel de recuperación objetivo)
    close_before_sweep = close.shift(1)

    n = len(df)
    entries_arr = entries.to_numpy()
    close_arr = close.to_numpy()
    target_arr = close_before_sweep.to_numpy()

    exits_arr = np.zeros(n, dtype=bool)

    in_position = False
    entry_idx = -1
    target_level = np.nan

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            recovered = (not np.isnan(target_level)) and (close_arr[i] > target_level)
            forced = bars_held >= hold_max
            if recovered or forced:
                exits_arr[i] = True
                in_position = False
                entry_idx = -1
                target_level = np.nan
                # no reentrar en la misma barra
                continue

        if (not in_position) and entries_arr[i]:
            in_position = True
            entry_idx = i
            target_level = target_arr[i]

    exits = pd.Series(exits_arr, index=df.index)
    entries = pd.Series(entries_arr, index=df.index)

    return entries, exits