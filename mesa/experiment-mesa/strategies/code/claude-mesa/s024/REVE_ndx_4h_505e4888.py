import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "loc_thr": (0.15, 0.55, "float"),
    "v_frac": (0.50, 0.95, "float"),
    "hold_bars": (2, 6, "int"),
}

_HOUR_ENTRY = 12   # constante de la idea: hora de broker evaluada para entrada
_HOUR_SKIP = 0     # la barra de hora 0 nunca se opera
_MV_WINDOW = 60    # constante: ventana de barras de hora 12 para la mediana de volumen


def indicators(df, loc_thr, v_frac, hold_bars):
    hours = df.index.hour
    hour12_mask = pd.Series(hours == _HOUR_ENTRY, index=df.index)

    rng = df["high"] - df["low"]

    close_loc = pd.Series(np.nan, index=df.index)
    valid_rng = rng > 0
    close_loc.loc[valid_rng] = (
        (df["close"] - df["low"]) / rng
    ).loc[valid_rng]

    # Mediana de volumen de las ultimas _MV_WINDOW barras de hora 12
    # ESTRICTAMENTE anteriores a t. Se calcula sobre la subsecuencia de
    # barras de hora 12 (ya ordenada en el tiempo) y se usa shift(1) para
    # excluir la propia barra: no hay informacion futura involucrada.
    vol_h12_seq = df["volume"][hour12_mask]
    mv_h12_seq = vol_h12_seq.shift(1).rolling(
        window=_MV_WINDOW, min_periods=_MV_WINDOW
    ).median()

    mv = pd.Series(np.nan, index=df.index)
    mv.loc[mv_h12_seq.index] = mv_h12_seq.values

    out = pd.DataFrame(
        {
            "rng": rng,
            "close_loc": close_loc,
            "volume": df["volume"],
            "mv": mv,
            "hour12_mask": hour12_mask,
        },
        index=df.index,
    )
    return out


def generate_signals(df, loc_thr, v_frac, hold_bars):
    ind = indicators(df, loc_thr, v_frac, hold_bars)

    hours = df.index.hour
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condicion de entrada candidata (antes de aplicar la restriccion de
    # una operacion por dia y de no-solape, que exige estado secuencial).
    entry_cond = (
        ind["hour12_mask"]
        & (ind["rng"] > 0)
        & (ind["close_loc"] <= loc_thr)
        & ind["mv"].notna()
        & (ind["volume"] < (v_frac * ind["mv"]))
    )
    entry_cond = entry_cond.fillna(False).to_numpy()

    close_arr = df["close"].to_numpy()
    high_arr = df["high"].to_numpy()
    hours_arr = hours.to_numpy()
    days_arr = df.index.normalize().to_numpy()

    # Tope duro de 6 barras (una jornada de broker), ligado al mecanismo.
    eff_hold = int(min(hold_bars, 6))

    in_position = False
    entry_pos = None
    entry_high = None
    scheduled_exit_pos = None
    last_entry_day = None

    for i in range(n):
        if in_position:
            if i > entry_pos:
                if close_arr[i] > entry_high:
                    # Recompra completa de la caida: salida anticipada.
                    # Regla de medianoche tambien aplica aqui.
                    if hours_arr[i] != _HOUR_SKIP:
                        target = i
                    else:
                        target = i + 1
                    if target < n:
                        exits.iloc[target] = True
                    else:
                        exits.iloc[i] = True
                    in_position = False
                    continue
                elif i == scheduled_exit_pos:
                    exits.iloc[i] = True
                    in_position = False
                    continue
            continue
        else:
            if hours_arr[i] == _HOUR_SKIP:
                continue
            if entry_cond[i]:
                day = days_arr[i]
                if last_entry_day is not None and day == last_entry_day:
                    continue
                entries.iloc[i] = True
                in_position = True
                entry_pos = i
                entry_high = high_arr[i]
                last_entry_day = day

                exit_pos = i + eff_hold
                if exit_pos < n and hours_arr[exit_pos] == _HOUR_SKIP:
                    exit_pos += 1
                scheduled_exit_pos = exit_pos

    return entries, exits