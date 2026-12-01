import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_low": (5, 30, "int"),
    "er_max": (0.10, 0.50, "float"),
    "k_drop": (0.5, 3.0, "float"),
}


def _operable_mask(df):
    # La barra de 00:00 (devolucion nocturna sobre libro fino) no es operable:
    # no puede ser barra de senal ni de ejecucion.
    return df.index.hour != 0


def _compute_core(df, n_low, er_max, k_drop):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    is_operable = pd.Series(_operable_mask(df), index=df.index)

    # Camino total de cierres y desplazamiento neto sobre la MISMA ventana n_low
    diffs_abs = close.diff().abs()
    sum_abs = diffs_abs.rolling(n_low, min_periods=n_low).sum()
    net_drop = close.shift(n_low) - close

    with np.errstate(divide="ignore", invalid="ignore"):
        er_baja = net_drop / sum_abs
    er_baja = er_baja.where(sum_abs > 0)

    # C[t] es el minimo de los n_low cierres que terminan en t
    rolling_min_close = close.rolling(n_low, min_periods=n_low).min()
    is_new_low = close <= rolling_min_close

    # R30: media de (H-L) sobre las 30 barras OPERABLES cerradas anteriores a t
    hl_range = high - low
    hl_operable_only = hl_range[is_operable]
    r30_on_operable = hl_operable_only.rolling(30, min_periods=30).mean()
    r30_prior_on_operable = r30_on_operable.shift(1)
    r30 = r30_prior_on_operable.reindex(df.index).ffill()

    drop_magnitude_ok = net_drop >= (k_drop * r30)

    er_valid = (er_baja > 0) & (er_baja <= er_max)

    raw_signal = (
        is_operable
        & is_new_low
        & er_valid
        & drop_magnitude_ok
        & (sum_abs > 0)
    ).fillna(False)

    return {
        "is_operable": is_operable,
        "er_baja": er_baja,
        "r30": r30,
        "net_drop": net_drop,
        "sum_abs": sum_abs,
        "is_new_low": is_new_low,
        "drop_magnitude_ok": drop_magnitude_ok,
        "raw_signal": raw_signal,
    }


def indicators(df, n_low, er_max, k_drop):
    core = _compute_core(df, n_low, er_max, k_drop)
    out = pd.DataFrame(index=df.index)
    out["er_baja"] = core["er_baja"]
    out["r30"] = core["r30"]
    out["net_drop"] = core["net_drop"]
    out["sum_abs"] = core["sum_abs"]
    out["is_new_low"] = core["is_new_low"].astype(float)
    out["drop_magnitude_ok"] = core["drop_magnitude_ok"].astype(float)
    out["raw_signal"] = core["raw_signal"].astype(float)
    return out


def generate_signals(df, n_low, er_max, k_drop):
    core = _compute_core(df, n_low, er_max, k_drop)
    is_operable = core["is_operable"].to_numpy()
    raw_signal = core["raw_signal"].to_numpy()
    r30 = core["r30"].to_numpy()

    open_ = df["open"].to_numpy()
    close = df["close"].to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    hold_max = 16  # presupuesto de ciclo literal, no es un eje de optimizacion

    in_position = False
    pending_entry = False
    pending_exit = False
    entry_price = 0.0
    entry_r30 = 0.0
    bars_held = 0

    for i in range(n):
        if pending_entry and is_operable[i]:
            # Regla de medianoche (c): si la apertura ya satisface la salida, se cancela
            if not (np.isfinite(entry_r30) and entry_r30 > 0 and close[i] >= open_[i]):
                entries[i] = True
                in_position = True
                entry_price = open_[i]
                entry_r30 = r30[i]
                bars_held = 0
            pending_entry = False
            continue

        if pending_exit and is_operable[i]:
            exits[i] = True
            in_position = False
            pending_exit = False
            continue

        if in_position:
            bars_held += 1
            target = entry_price + 1.0 * entry_r30
            cond_price = np.isfinite(target) and close[i] >= target
            cond_hold = bars_held >= hold_max
            if cond_price or cond_hold:
                if is_operable[i]:
                    exits[i] = True
                    in_position = False
                else:
                    pending_exit = True
        else:
            if (not pending_entry) and is_operable[i] and raw_signal[i]:
                pending_entry = True

    entries_s = pd.Series(entries, index=df.index)
    exits_s = pd.Series(exits, index=df.index)
    return entries_s, exits_s