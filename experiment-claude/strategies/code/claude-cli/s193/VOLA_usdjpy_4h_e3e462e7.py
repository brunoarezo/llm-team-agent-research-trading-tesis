import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Estrategia: Venta de prima de volatilidad en usdjpy 4h
# Compra tras caída de rango expandido (barra de pánico) sin continuación
# bajista en la barra siguiente.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "atr_n": (5, 30, "int"),            # periodo del ATR (rango verdadero medio)
    "k_exp": (1.2, 3.0, "float"),        # múltiplo de ATR que define "rango expandido"
    "close_quantile": (0.1, 0.5, "float"),  # umbral de cuartil inferior del cierre en el rango de la barra
    "hold_max": (3, 20, "int"),          # barras máximas en posición
    "stop_k": (0.2, 2.0, "float"),       # múltiplo de ATR para el stop bajo el low de la barra de pánico
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, atr_n, k_exp, close_quantile, hold_max, stop_k):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rng = (high - low)
    rng_safe = rng.replace(0.0, np.nan)
    close_frac = (close - low) / rng_safe  # posición del cierre dentro del rango de la barra [0,1]
    close_frac = close_frac.fillna(0.5)

    tr_atr_ratio = tr / atr.replace(0.0, np.nan)

    is_expanded = tr > (k_exp * atr)
    is_bear_close = close < open_
    is_low_quartile = close_frac <= close_quantile

    panic_score = (is_expanded & is_bear_close & is_low_quartile).fillna(False).astype(float)

    mid = (high + low) / 2.0
    stop_ref = low - stop_k * atr  # nivel de referencia de stop si esta barra fuera la barra de pánico

    out = pd.DataFrame(
        {
            "tr": tr,
            "atr": atr,
            "range_": rng,
            "close_frac": close_frac,
            "tr_atr_ratio": tr_atr_ratio,
            "panic_score": panic_score,
            "mid": mid,
            "stop_ref": stop_ref,
        },
        index=df.index,
    )
    return out


def generate_signals(df, atr_n, k_exp, close_quantile, hold_max, stop_k):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    tr = _true_range(df)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rng = (high - low)
    rng_safe = rng.replace(0.0, np.nan)
    close_frac = (close - low) / rng_safe
    close_frac = close_frac.fillna(0.5)

    is_panic = (
        (tr > (k_exp * atr))
        & (close < open_)
        & (close_frac <= close_quantile)
    ).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    panic_low = np.nan
    panic_mid = np.nan
    stop_level = np.nan
    bars_held = 0

    is_panic_arr = is_panic.to_numpy()
    low_arr = low.to_numpy()
    high_arr = high.to_numpy()
    close_arr = close.to_numpy()
    atr_arr = atr.to_numpy()

    for i in range(1, n):
        if not in_position:
            # confirmación: barra anterior fue de pánico y la barra actual no hizo low inferior
            if is_panic_arr[i - 1] and (low_arr[i] >= low_arr[i - 1]):
                entries.iloc[i] = True
                in_position = True
                panic_low = low_arr[i - 1]
                panic_mid = (high_arr[i - 1] + low_arr[i - 1]) / 2.0
                atr_ref = atr_arr[i - 1]
                if np.isnan(atr_ref):
                    atr_ref = 0.0
                stop_level = panic_low - stop_k * atr_ref
                bars_held = 0
        else:
            bars_held += 1
            exit_now = False

            if close_arr[i] > panic_mid:
                exit_now = True
            elif bars_held >= hold_max:
                exit_now = True
            elif low_arr[i] < stop_level:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False

    return entries, exits