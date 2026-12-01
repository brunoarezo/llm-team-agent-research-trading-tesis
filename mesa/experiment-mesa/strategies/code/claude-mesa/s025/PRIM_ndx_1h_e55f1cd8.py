import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "h_dec": (16, 23, "int"),
    "n_sig": (20, 300, "int"),
    "thr_sig": (0.2, 2.5, "float"),
    "hold": (1, 5, "int"),
}


def indicators(df, h_dec, n_sig, thr_sig, hold):
    hours = df.index.hour
    dates = df.index.normalize()

    log_ret = np.log(df["close"] / df["close"].shift(1))
    sigma = log_ret.rolling(window=n_sig, min_periods=n_sig).std().shift(1)

    is_contado = hours >= 16
    contado_series = pd.Series(np.where(is_contado, df["open"].values, np.nan), index=df.index)

    # apertura_contado por fecha: primer valor contado disponible en cada fecha, propagado dentro del día
    grp = contado_series.groupby(dates)
    apertura_contado_por_fecha = grp.transform(lambda s: s.ffill())
    # pero no debe usar barras futuras: ffill dentro del grupo usando solo valores ya vistos
    # recomputamos de forma causal: para cada fecha, tomar el primer contado y mantenerlo fijo desde ahí
    apertura_contado = pd.Series(np.nan, index=df.index)
    current_date = None
    current_open = np.nan
    for i in range(len(df)):
        d = dates[i]
        if d != current_date:
            current_date = d
            current_open = np.nan
        if is_contado[i] and np.isnan(current_open):
            current_open = df["open"].iloc[i]
        apertura_contado.iloc[i] = current_open

    # m: numero de barras contado de esa fecha, cerradas hasta t inclusive
    m = pd.Series(0, index=df.index, dtype=float)
    current_date = None
    count = 0
    for i in range(len(df)):
        d = dates[i]
        if d != current_date:
            current_date = d
            count = 0
        if is_contado[i]:
            count += 1
        m.iloc[i] = count

    avance_norm = (df["close"] / apertura_contado - 1) / (sigma * np.sqrt(m))
    avance_norm = avance_norm.replace([np.inf, -np.inf], np.nan)

    out = pd.DataFrame(index=df.index)
    out["sigma"] = sigma
    out["apertura_contado"] = apertura_contado
    out["m"] = m
    out["avance_norm"] = avance_norm
    out["hour"] = hours
    return out


def generate_signals(df, h_dec, n_sig, thr_sig, hold):
    ind = indicators(df, h_dec, n_sig, thr_sig, hold)
    hours = df.index.hour
    dates = df.index.normalize()

    sigma_valid = ind["sigma"] > 0
    has_apertura = ind["apertura_contado"].notna()
    is_posterior = pd.Series(False, index=df.index)
    current_date = None
    seen_apertura_idx = None
    for i in range(len(df)):
        d = dates[i]
        if d != current_date:
            current_date = d
            seen_apertura_idx = None
        if hours[i] >= 16 and seen_apertura_idx is None:
            seen_apertura_idx = i
        elif seen_apertura_idx is not None and i > seen_apertura_idx:
            is_posterior.iloc[i] = True

    cond_hour = hours == h_dec
    cond_thr = ind["avance_norm"] >= thr_sig
    cond_not_midnight = hours != 0

    raw_entry = (
        cond_hour
        & has_apertura
        & is_posterior
        & cond_thr
        & sigma_valid
        & cond_not_midnight
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    exit_target_idx = None

    for i in range(n):
        if in_position:
            if i == exit_target_idx:
                if hours[i] == 0:
                    exit_target_idx = i + 1
                else:
                    exits.iloc[i] = True
                    in_position = False
                    exit_target_idx = None
                continue
            elif exit_target_idx is not None and i > exit_target_idx:
                # deferred exit case where we had pushed forward
                exits.iloc[i] = True
                in_position = False
                exit_target_idx = None
                continue

        if not in_position:
            if bool(raw_entry.iloc[i]):
                entries.iloc[i] = True
                in_position = True
                exit_target_idx = i + hold
                if exit_target_idx >= n:
                    exit_target_idx = None
                    # no hay barra futura suficiente, se mantendra abierta hasta el final
                    in_position = True

    return entries, exits