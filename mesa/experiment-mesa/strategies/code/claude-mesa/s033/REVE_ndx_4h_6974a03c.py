import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "n": (4, 16, "int"),
    "dom_rel_max": (0.70, 1.30, "float"),
    "hold": (3, 12, "int"),
}

_ATR_PERIOD = 20
_D_MIN = 0.8
_K_MIN = 4


def _atr(df, period):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def indicators(df, n, dom_rel_max, hold):
    close = df["close"]
    atr20 = _atr(df, _ATR_PERIOD)
    # ATR congelado: valor de la barra anterior a la ventana de n barras
    atr_prev_window = atr20.shift(n)

    # D = close_inicio_ventana - close_actual (descenso acumulado)
    close_start = close.shift(n - 1)
    D = close_start - close

    # close es el minimo de los n cierres de la ventana
    roll_min = close.rolling(n).min()
    is_min = (close == roll_min)

    max_step = pd.Series(np.nan, index=df.index)
    mean_step = pd.Series(np.nan, index=df.index)
    k_count = pd.Series(np.nan, index=df.index)
    dom_rel = pd.Series(np.nan, index=df.index)

    close_vals = close.values
    n_len = len(close_vals)

    for i in range(n_len):
        if i - n + 1 < 1:
            continue
        window = close_vals[i - n + 1: i + 1]
        prev_val = close_vals[i - n]
        full_window = np.concatenate(([prev_val], window))
        diffs = full_window[:-1] - full_window[1:]
        steps = diffs[diffs > 0]
        k = steps.shape[0]
        if k >= _K_MIN:
            mstep = steps.max()
            mn = steps.mean()
            Hk = sum(1.0 / j for j in range(1, k + 1))
            k_count.iloc[i] = k
            max_step.iloc[i] = mstep
            mean_step.iloc[i] = mn
            if mn > 0 and Hk > 0:
                dom_rel.iloc[i] = (mstep / mn) / Hk

    out = pd.DataFrame(index=df.index)
    out["atr20"] = atr20
    out["atr_prev_window"] = atr_prev_window
    out["D"] = D
    out["is_min"] = is_min.astype(float)
    out["k_count"] = k_count
    out["max_step"] = max_step
    out["mean_step"] = mean_step
    out["dom_rel"] = dom_rel
    out["dom_rel_max"] = dom_rel_max
    return out


def generate_signals(df, n, dom_rel_max, hold):
    ind = indicators(df, n, dom_rel_max, hold)
    close = df["close"]
    n_len = len(df)

    magnitud_ok = (
        (ind["is_min"] == 1.0)
        & (ind["D"] >= _D_MIN * ind["atr_prev_window"])
        & ind["atr_prev_window"].notna()
    )
    textura_ok = (
        ind["k_count"].notna()
        & (ind["k_count"] >= _K_MIN)
        & (ind["dom_rel"] <= dom_rel_max)
    )
    signal = magnitud_ok & textura_ok

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_idx = None
    entry_price = None
    atr_at_entry = None

    # señal evaluada al cierre de la barra i -> ejecucion en apertura de i+1
    signal_vals = signal.values
    close_vals = close.values
    atr_vals = ind["atr_prev_window"].values

    for i in range(n_len):
        exec_idx = i  # barra de ejecucion actual (apertura)

        if in_position:
            # Salida por tiempo: evaluada en cierre de barra anterior,
            # se liquida en apertura de exec_idx cuando han pasado 'hold'
            # barras operables desde la entrada.
            if exec_idx - entry_idx >= hold:
                exits.iloc[exec_idx] = True
                in_position = False
                entry_idx = None
                entry_price = None
                atr_at_entry = None
                continue

            # Salida por riesgo: evaluada al cierre de la barra anterior
            # a exec_idx (close <= precio_entrada - 2.0*ATR_congelado)
            prev_bar = exec_idx - 1
            if prev_bar >= 0 and entry_price is not None and atr_at_entry is not None:
                if close_vals[prev_bar] <= entry_price - 2.0 * atr_at_entry:
                    exits.iloc[exec_idx] = True
                    in_position = False
                    entry_idx = None
                    entry_price = None
                    atr_at_entry = None
                    continue

        else:
            # Entrada: señal evaluada al cierre de la barra anterior a exec_idx
            prev_bar = exec_idx - 1
            if prev_bar >= 0 and signal_vals[prev_bar]:
                entries.iloc[exec_idx] = True
                in_position = True
                entry_idx = exec_idx
                entry_price = close_vals[exec_idx]
                atr_at_entry = atr_vals[prev_bar]

    return entries, exits