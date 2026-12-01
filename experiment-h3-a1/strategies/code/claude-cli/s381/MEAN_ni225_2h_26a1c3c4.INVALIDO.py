import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "pos_cierre": (0.1, 0.5, "float"),
    "rango_mult": (1.0, 3.0, "float"),
    "n_rango": (5, 30, "int"),
    "hold_bars": (1, 10, "int"),
}

_EPS = 1e-9


def _build_causal_features(df, n_rango):
    """Construye todas las series causales necesarias, usando solo
    información disponible en el momento de cada barra (nada de shift(-n))."""
    close = df["close"]
    high = df["high"]
    low = df["low"]

    date = pd.Series(df.index.date, index=df.index)

    # True en la primera barra de cada jornada (se sabe en el momento:
    # compara la fecha de la barra actual con la de la barra anterior).
    is_new_day = date.ne(date.shift(1))
    is_new_day.iloc[0] = False

    # Rango y posición del cierre dentro del rango, de la propia barra
    # (ambos ya materializados al cerrar la barra).
    rng = high - low
    rng_avg = rng.rolling(n_rango, min_periods=n_rango).mean()
    pos = (close - low) / (rng + _EPS)

    # El cierre de "la jornada" es, por construcción, el close de la última
    # barra de esa jornada. En la barra t donde is_new_day[t] es True, la
    # barra t-1 fue justamente esa última barra: su close (conocido en t,
    # porque t-1 ya cerró) es el day_close de la jornada que acaba de
    # terminar. Solo marcamos ese valor en las barras de transición y
    # propagamos hacia adelante (ffill), nunca hacia atrás.
    close_prev_bar = close.shift(1)
    day_close_at_transition = close_prev_bar.where(is_new_day)
    last_known_day_close = day_close_at_transition.ffill()

    # El day_close de la jornada previa a la que acaba de cerrar: el valor
    # conocido justo antes de esta transición (shift(1) de la serie ffill,
    # que solo contiene información pasada).
    prev_day_close = last_known_day_close.shift(1)

    return pd.DataFrame(
        {
            "is_new_day": is_new_day,
            "rng": rng,
            "rng_avg": rng_avg,
            "pos": pos,
            "day_close": last_known_day_close,
            "prev_day_close": prev_day_close,
        },
        index=df.index,
    )


def indicators(df, pos_cierre, rango_mult, n_rango, hold_bars):
    feats = _build_causal_features(df, n_rango)

    out = pd.DataFrame(index=df.index)
    out["rango_barra"] = feats["rng"]
    out["rango_promedio"] = feats["rng_avg"]
    out["pos_cierre_barra"] = feats["pos"]
    out["day_close"] = feats["day_close"]
    out["prev_day_close"] = feats["prev_day_close"]
    out["is_last_bar_prev"] = feats["is_new_day"].shift(1).fillna(False)
    return out


def generate_signals(df, pos_cierre, rango_mult, n_rango, hold_bars):
    n = len(df)
    feats = _build_causal_features(df, n_rango)

    is_new_day = feats["is_new_day"]
    rng = feats["rng"]
    rng_avg = feats["rng_avg"]
    pos = feats["pos"]
    day_close = feats["day_close"]
    prev_day_close = feats["prev_day_close"]

    # Todo lo referido a "la barra de cierre de la jornada" (barra t-1)
    # se evalúa en la barra t usando valores desplazados un paso: en t ya
    # sabemos que t-1 cerró, así que sus valores son información pasada.
    pos_prev = pos.shift(1)
    rng_prev = rng.shift(1)
    rng_avg_prev = rng_avg.shift(1)
    day_close_prev = day_close.shift(1)
    prev_day_close_prev = prev_day_close.shift(1)
    high_prev = df["high"].shift(1)

    cond_pos = pos_prev < pos_cierre
    cond_rango = rng_prev > (rango_mult * rng_avg_prev)
    cond_bajista = day_close_prev < prev_day_close_prev

    signal_bar = (
        is_new_day
        & cond_pos
        & cond_rango
        & cond_bajista
        & rng_avg_prev.notna()
        & day_close_prev.notna()
        & prev_day_close_prev.notna()
    )

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"]
    high = df["high"]

    in_position = False
    bars_in_trade = 0
    signal_high = np.nan  # high de la barra de señal (t-1 respecto a la entrada)

    signal_bar_vals = signal_bar.values
    high_prev_vals = high_prev.values
    close_vals = close.values
    high_vals = high.values

    for i in range(n):
        if not in_position:
            if signal_bar_vals[i]:
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                signal_high = high_prev_vals[i]
        else:
            bars_in_trade += 1
            exit_now = False
            if bars_in_trade >= hold_bars:
                exit_now = True
            elif not math.isnan(signal_high) and close_vals[i] > signal_high:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                signal_high = np.nan

    return entries, exits