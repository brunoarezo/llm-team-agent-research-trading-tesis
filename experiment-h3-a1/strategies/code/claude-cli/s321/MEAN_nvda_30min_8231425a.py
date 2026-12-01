import pandas as pd
import numpy as np

PARAM_SPACE = {
    "min_barras": (2, 8, "int"),
    "k_sigma": (1.0, 3.0, "float"),
    "hold_max": (2, 10, "int"),
    "bars_per_session": (8, 20, "int"),
}


def _session_causal_features(df, bars_per_session):
    """Calcula vwap causal (solo con barras YA CERRADAS anteriores del mismo
    día), sigma causal de (close - vwap) y la posición de la barra dentro de
    la sesión, usando exclusivamente información disponible hasta la barra
    actual. El fin de sesión se determina por un número fijo de barras
    (bars_per_session), nunca contando barras futuras del propio día."""
    day = pd.Series(df.index.date, index=df.index)

    typical_price = (df["high"] + df["low"] + df["close"]) / 3.0
    tp_vol = typical_price * df["volume"]

    cum_tp_vol = tp_vol.groupby(day).cumsum()
    cum_vol = df["volume"].groupby(day).cumsum()

    # Se desplaza 1 barra dentro del día: el VWAP usado en la barra actual
    # solo incorpora barras YA CERRADAS anteriores del mismo día.
    cum_tp_vol_prev = cum_tp_vol.groupby(day).shift(1)
    cum_vol_prev = cum_vol.groupby(day).shift(1)
    vwap = cum_tp_vol_prev / cum_vol_prev

    # Posición de la barra dentro de la sesión (0 = primera barra del día).
    # cumcount solo cuenta barras hasta la actual, nunca mira hacia delante.
    bars_since_open = df.groupby(day).cumcount()

    diff = df["close"] - vwap
    # Desviación típica expansiva (causal) de (close - vwap) dentro del día:
    # en cada barra solo usa esa barra y las anteriores del mismo día.
    sigma = diff.groupby(day).transform(lambda s: s.expanding().std())

    # Barra que se asume última de la sesión: se define por un número FIJO
    # de barras por sesión (parámetro), no por contar barras futuras del día
    # en los datos (eso sería mirar al futuro).
    is_last_bar = bars_since_open == (bars_per_session - 1)

    return vwap, sigma, bars_since_open, is_last_bar, diff


def indicators(df, min_barras, k_sigma, hold_max, bars_per_session):
    vwap, sigma, bars_since_open, is_last_bar, diff = _session_causal_features(
        df, bars_per_session
    )

    with np.errstate(divide="ignore", invalid="ignore"):
        zscore = diff / sigma

    out = pd.DataFrame(index=df.index)
    out["vwap"] = vwap
    out["sigma"] = sigma
    out["diff_close_vwap"] = diff
    out["zscore"] = zscore
    out["bars_since_open"] = bars_since_open
    out["is_last_bar"] = is_last_bar.astype(float)
    out["closed_bars_count"] = bars_since_open + 1
    return out


def generate_signals(df, min_barras, k_sigma, hold_max, bars_per_session):
    ind = indicators(df, min_barras, k_sigma, hold_max, bars_per_session)
    vwap = ind["vwap"]
    sigma = ind["sigma"]
    bars_since_open = ind["bars_since_open"]
    close = df["close"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        vwap_i = vwap.iloc[i]
        sigma_i = sigma.iloc[i]
        close_i = close.iloc[i]
        bso_i = bars_since_open.iloc[i]
        is_last_bar_i = bso_i == (bars_per_session - 1)

        if in_position:
            bars_held += 1
            recovered = (not pd.isna(vwap_i)) and (close_i >= vwap_i)
            if recovered or bars_held >= hold_max or is_last_bar_i:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
        else:
            enough_closed_bars = (bso_i + 1) >= min_barras
            not_last_bar = not is_last_bar_i
            valid_stats = (
                (not pd.isna(vwap_i))
                and (not pd.isna(sigma_i))
                and sigma_i > 0
            )
            extreme_deviation = valid_stats and (close_i < vwap_i - k_sigma * sigma_i)

            if enough_closed_bars and not_last_bar and extreme_deviation:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0

    return entries, exits