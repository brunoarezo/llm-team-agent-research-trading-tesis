import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_apertura": (7, 11, "int"),
    "noct_n": (4, 40, "int"),
    "shock_mult": (1.0, 4.0, "float"),
    "hold_bars": (1, 6, "int"),
    "stop_atr": (1.0, 4.0, "float"),
}

# Ventanas internas fijas (no forman parte del espacio de optimización porque
# su efecto queda absorbido por los parámetros declarados, pero determinan
# el cálculo causal de la volatilidad histórica y del ATR).
_HIST_N = 40   # sesiones previas usadas para la desviación típica del retorno nocturno
_ATR_N = 14    # barras usadas para el ATR


def indicators(df, hora_apertura, noct_n, shock_mult, hold_bars, stop_atr):
    idx = df.index
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Barra de apertura del contado: la que arranca exactamente en hora_apertura:00
    is_open_bar = pd.Series(
        (idx.hour == hora_apertura) & (idx.minute == 0), index=idx
    )

    # Retorno acumulado de las noct_n barras cerradas inmediatamente antes de la barra actual.
    # Usa solo cierres estrictamente anteriores a la barra en curso (shift(1) en adelante).
    overnight_ret = close.shift(1) / close.shift(1 + noct_n) - 1

    # Serie compacta con un valor por sesión (solo en las barras de apertura),
    # y desviación típica causal: en cada apertura se usa la std de las
    # hist_n sesiones ANTERIORES (shift(1) excluye la sesión actual).
    overnight_at_open = overnight_ret.where(is_open_bar)
    overnight_compact = overnight_at_open.dropna()
    hist_std_compact = (
        overnight_compact.shift(1).rolling(_HIST_N, min_periods=_HIST_N).std()
    )
    hist_std = hist_std_compact.reindex(idx).ffill()

    shock_threshold = shock_mult * hist_std

    # ATR causal: se calcula con barras hasta t-1 (shift(1) tras el rolling)
    # para que en la barra de entrada el ATR ya esté formado con información pasada.
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(_ATR_N, min_periods=_ATR_N).mean().shift(1)

    out = pd.DataFrame(index=idx)
    out["overnight_ret"] = overnight_ret
    out["hist_std"] = hist_std
    out["shock_threshold"] = shock_threshold
    out["atr"] = atr
    out["is_open_bar"] = is_open_bar.astype(float)
    return out


def generate_signals(df, hora_apertura, noct_n, shock_mult, hold_bars, stop_atr):
    ind = indicators(df, hora_apertura, noct_n, shock_mult, hold_bars, stop_atr)
    idx = df.index

    is_open_bar = ind["is_open_bar"] > 0.5
    overnight_ret = ind["overnight_ret"]
    shock_threshold = ind["shock_threshold"]
    atr = ind["atr"]

    cond_positive = (overnight_ret > 0).fillna(False)
    cond_not_shock = (overnight_ret.abs() < shock_threshold).fillna(False)

    entries = (is_open_bar & cond_positive & cond_not_shock).fillna(False)

    n = len(df)
    open_arr = df["open"].to_numpy()
    low_arr = df["low"].to_numpy()
    atr_arr = atr.to_numpy()

    exits = pd.Series(False, index=idx)
    entry_positions = np.flatnonzero(entries.to_numpy())

    for pos in entry_positions:
        entry_price = open_arr[pos]
        atr_val = atr_arr[pos]
        if np.isnan(atr_val):
            stop_level = -np.inf
        else:
            stop_level = entry_price - stop_atr * atr_val

        exit_pos = min(pos + hold_bars, n - 1)
        chosen = exit_pos
        for j in range(pos, exit_pos + 1):
            if low_arr[j] <= stop_level:
                chosen = j
                break
        exits.iat[chosen] = True

    return entries, exits