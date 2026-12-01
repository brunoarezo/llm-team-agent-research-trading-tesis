import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_atr": (10, 40, "int"),
    "k_rango": (1.3, 3.5, "float"),
    "hold_bars": (4, 30, "int"),
    "stop_mult": (0.2, 1.2, "float"),
}


def _core(df, n_atr, k_rango, hold_bars, stop_mult):
    """
    Calcula, de forma causal (solo con barras cerradas), todas las series
    intermedias necesarias tanto para `indicators` como para `generate_signals`.

    Convención temporal para la barra "actual" i (última barra cerrada, = t
    en la idea):
      - sufijo _t1  -> valores de la barra anterior (t-1), vía shift(1)
      - sufijo _t2  -> valores de dos barras atrás (t-2), vía shift(2)
      - sin sufijo  -> valores de la propia barra i (t), ya cerrada
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]

    # --- Rango verdadero y ATR, calculados solo con datos pasados/cerrados ---
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(window=n_atr, min_periods=n_atr).mean()

    # ATR "de referencia" para juzgar si la barra t-1 fue extrema: se toma
    # el ATR calculado hasta t-2, para no contaminar el promedio con la
    # propia barra de dislocación que se está evaluando.
    atr_baseline = atr.shift(2)

    # --- Campos de la barra de dislocación (t-1) y de t-2 ---
    high_t1 = high.shift(1)
    low_t1 = low.shift(1)
    close_t1 = close.shift(1)
    close_t2 = close.shift(2)
    range_t1 = high_t1 - low_t1

    safe_range_t1 = range_t1.replace(0.0, np.nan)
    pos_t1 = (close_t1 - low_t1) / safe_range_t1  # posición del cierre dentro del rango propio de t-1

    midpoint_t1 = (high_t1 + low_t1) / 2.0

    # --- Condiciones de entrada ---
    # (a) barra t-1: rango >= k_rango * ATR_baseline, cerró en el tercio
    #     inferior de su propio rango, y por debajo del cierre de t-2
    cond_dislocacion = (
        (range_t1 >= k_rango * atr_baseline)
        & (pos_t1 <= (1.0 / 3.0))
        & (close_t1 < close_t2)
    )
    # (b) barra t (última cerrada) NO prolongó el mínimo de t-1
    cond_no_confirmacion = low >= low_t1

    entries_raw = cond_dislocacion & cond_no_confirmacion
    entries = entries_raw.fillna(False)

    # --- Propagación causal (solo hacia adelante en el tiempo, ffill) de los
    # valores de referencia fijados en la barra de entrada, hasta la próxima
    # entrada. ffill solo usa información pasada, nunca futura. ---
    idx = np.arange(len(df))
    entry_bar_idx = pd.Series(np.where(entries.values, idx, np.nan), index=df.index).ffill()
    bars_since_entry = idx - entry_bar_idx

    active_mid = midpoint_t1.where(entries).ffill()
    active_low_ref = low_t1.where(entries).ffill()
    active_atr_ref = atr_baseline.where(entries).ffill()

    # --- Condiciones de salida ---
    exit_target = close >= active_mid
    exit_hold = bars_since_entry >= hold_bars
    exit_stop = close < (active_low_ref - stop_mult * active_atr_ref)

    exits_raw = exit_target | exit_hold | exit_stop
    exits = exits_raw.fillna(False)

    return {
        "atr": atr,
        "atr_baseline": atr_baseline,
        "range_t1": range_t1,
        "pos_t1": pos_t1,
        "close_t1": close_t1,
        "close_t2": close_t2,
        "midpoint_t1": midpoint_t1,
        "bars_since_entry": bars_since_entry,
        "active_mid": active_mid,
        "active_low_ref": active_low_ref,
        "active_atr_ref": active_atr_ref,
        "entries": entries,
        "exits": exits,
    }


def indicators(df, n_atr, k_rango, hold_bars, stop_mult):
    core = _core(df, n_atr, k_rango, hold_bars, stop_mult)
    return pd.DataFrame(
        {
            "atr": core["atr"],
            "atr_baseline": core["atr_baseline"],
            "range_t1": core["range_t1"],
            "pos_t1": core["pos_t1"],
            "midpoint_t1": core["midpoint_t1"],
            "bars_since_entry": core["bars_since_entry"],
            "active_mid": core["active_mid"],
            "active_low_ref": core["active_low_ref"],
            "active_atr_ref": core["active_atr_ref"],
        },
        index=df.index,
    )


def generate_signals(df, n_atr, k_rango, hold_bars, stop_mult):
    core = _core(df, n_atr, k_rango, hold_bars, stop_mult)
    entries = core["entries"].astype(bool)
    exits = core["exits"].astype(bool)
    return entries, exits