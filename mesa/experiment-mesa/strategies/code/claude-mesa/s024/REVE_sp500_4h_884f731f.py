import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "v_frac": (0.4, 0.85, "float"),   # tope duro 0.85 reforzado también en el código
    "k": (3, 20, "int"),
    "hold_bars": (5, 30, "int"),      # tope duro 30 (5 jornadas de broker)
}

_BROKER_HOURS_ENTRADA = (12, 16, 20)


def _median_vol_misma_hora(volume: pd.Series, hour: np.ndarray) -> pd.Series:
    """Mediana de volumen de las ultimas 60 barras cerradas ANTERIORES a t
    que comparten la misma hora de broker que t. Shift(1) garantiza que la
    barra t nunca entra en su propia referencia."""
    out = pd.Series(np.nan, index=volume.index, dtype=float)
    for h in _BROKER_HOURS_ENTRADA:
        mask = hour == h
        if not mask.any():
            continue
        idx_h = volume.index[mask]
        vol_h = volume.loc[idx_h]
        med_h = vol_h.rolling(window=60, min_periods=20).median().shift(1)
        out.loc[idx_h] = med_h.values
    return out


def indicators(df, v_frac, k, hold_bars):
    close = df["close"]
    volume = df["volume"]
    hour = df.index.hour.values

    # tope duro sobre v_frac escrito explicitamente en la condicion
    v_frac_cap = min(float(v_frac), 0.85)

    roll_min_close = close.rolling(window=k, min_periods=k).min()
    roll_max_close = close.rolling(window=k, min_periods=k).max()

    median_vol_hora = _median_vol_misma_hora(volume, hour)

    vol_ratio = volume / median_vol_hora

    is_hora_valida = pd.Series(np.isin(hour, _BROKER_HOURS_ENTRADA), index=df.index)
    is_min_ordinal = close <= roll_min_close
    es_valle_volumen = vol_ratio <= v_frac_cap

    out = pd.DataFrame(index=df.index)
    out["roll_min_close"] = roll_min_close
    out["roll_max_close"] = roll_max_close
    out["median_vol_hora"] = median_vol_hora
    out["vol_ratio"] = vol_ratio
    out["v_frac_cap"] = v_frac_cap
    out["is_hora_valida"] = is_hora_valida
    out["is_min_ordinal"] = is_min_ordinal
    out["es_valle_volumen"] = es_valle_volumen
    return out


def generate_signals(df, v_frac, k, hold_bars):
    n = len(df)
    close = df["close"].values
    hour = df.index.hour.values

    ind = indicators(df, v_frac=v_frac, k=k, hold_bars=hold_bars)

    candidate = (
        ind["is_hora_valida"].fillna(False).values
        & ind["is_min_ordinal"].fillna(False).values
        & ind["es_valle_volumen"].fillna(False).values
    )
    roll_max_close = ind["roll_max_close"].values

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_bars_cap = min(int(hold_bars), 30)

    in_position = False
    exit_target = -1

    for t in range(n):
        if in_position:
            if t == exit_target:
                exits[t] = True
                in_position = False
            continue

        if not candidate[t]:
            continue
        if np.isnan(roll_max_close[t]):
            continue

        # abre posicion nueva (no hay otra abierta)
        entries[t] = True
        in_position = True

        k_max_en_entrada = roll_max_close[t]
        hold_exit = min(t + hold_bars_cap, n - 1)

        early_exit = None
        limite_busqueda = min(t + hold_bars_cap, n - 1)
        for j in range(t + 1, limite_busqueda + 1):
            if close[j] > k_max_en_entrada:
                early_exit = j
                break

        exit_idx = early_exit if early_exit is not None else hold_exit
        if exit_idx <= t:
            exit_idx = min(t + 1, n - 1)

        # ninguna salida en la barra de hora 0: se traslada a la siguiente
        if hour[exit_idx] == 0:
            exit_idx = min(exit_idx + 1, n - 1)

        exit_target = exit_idx
        if exit_target <= t:
            # si no queda espacio al final de la serie, la posicion
            # simplemente no se cierra dentro de los datos disponibles
            in_position = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s