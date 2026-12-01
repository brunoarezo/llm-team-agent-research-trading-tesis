import pandas as pd
import numpy as np

PARAM_SPACE = {
    "q": (0.60, 0.97, "float"),
    "dens_min": (0.10, 0.50, "float"),
    "buf_atr": (0.05, 0.60, "float"),
    "hold": (3, 13, "int"),
}


def _atr(df, window):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(window, min_periods=window).mean()


def indicators(df, q, dens_min, buf_atr, hold):
    W = 12

    close = df["close"]

    # Ventana = las W barras anteriores a t (de t-W a t-1), sin incluir la barra actual.
    prev_close = close.shift(1)

    # ATR calculado sobre la ventana previa (ventana de W barras terminando en t-1)
    atr_w = _atr(df, W).shift(1)

    # Techo = cuantil q de los cierres de la ventana previa (W cierres, de t-W a t-1)
    techo = prev_close.rolling(W, min_periods=W).quantile(q)

    # Densidad: fracción de los W cierres de la ventana en [techo - 0.5*ATRw, techo]
    banda_inf = techo - 0.5 * atr_w

    def _dens_frac(closes_window, lo, hi):
        # closes_window: array de W cierres; lo, hi: escalares para esa ventana
        if np.isnan(lo) or np.isnan(hi):
            return np.nan
        mask = (closes_window >= lo) & (closes_window <= hi)
        return mask.mean()

    dens = pd.Series(np.nan, index=df.index)
    vals = prev_close.values
    lo_vals = banda_inf.values
    hi_vals = techo.values
    for i in range(len(df)):
        if i < W:
            continue
        lo = lo_vals[i]
        hi = hi_vals[i]
        if np.isnan(lo) or np.isnan(hi):
            continue
        window_vals = vals[i - W:i]
        if np.isnan(window_vals).any():
            continue
        dens.iloc[i] = _dens_frac(window_vals, lo, hi)

    out = pd.DataFrame(index=df.index)
    out["atr_w"] = atr_w
    out["techo"] = techo
    out["banda_inf"] = banda_inf
    out["dens"] = dens
    out["close"] = close
    return out


def generate_signals(df, q, dens_min, buf_atr, hold):
    W = 12
    hold = int(round(hold))
    hold = max(1, min(hold, 13))

    ind = indicators(df, q, dens_min, buf_atr, hold)
    close = df["close"]
    n = len(df)

    techo = ind["techo"]
    atr_w = ind["atr_w"]
    banda_inf = ind["banda_inf"]
    dens = ind["dens"]

    cond_dens = dens >= dens_min
    cond_conquista = close > (techo + buf_atr * atr_w)

    raw_signal = cond_dens & cond_conquista & techo.notna() & atr_w.notna() & dens.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    entry_price = None
    frozen_techo = None
    frozen_atr = None

    # La señal se evalúa al cierre de la barra t, y se ejecuta (entra) en la apertura
    # de la barra siguiente operable (t+1). No se usa shift(-1): se recorre
    # secuencialmente y se marca la señal en la barra de ejecución (i+1).
    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            close_i = close.iloc[i]

            exit_now = False

            # Invalidación estructural con techo/ATR congelados en la entrada
            if close_i < (frozen_techo - 0.5 * frozen_atr):
                exit_now = True

            # Stop en ATR congelado
            if close_i < (entry_price - 2.0 * frozen_atr):
                exit_now = True

            # Tope de tenencia
            if bars_held >= hold:
                exit_now = True

            if exit_now:
                exits.iloc[i] = True
                in_position = False
                entry_idx = None
                entry_price = None
                frozen_techo = None
                frozen_atr = None
            continue

        if not in_position and i > 0:
            # señal evaluada en la barra anterior (i-1), ejecutada en apertura de i
            if raw_signal.iloc[i - 1]:
                entries.iloc[i] = True
                in_position = True
                entry_idx = i
                entry_price = df["open"].iloc[i]
                frozen_techo = techo.iloc[i - 1]
                frozen_atr = atr_w.iloc[i - 1]

    return entries, exits