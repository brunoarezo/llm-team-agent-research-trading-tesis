import pandas as pd
import numpy as np

PARAM_SPACE = {
    "overlap_hour": (12, 17, "int"),   # hora de apertura de la barra de solape DAX/Wall Street
    "umbral_atr": (0.1, 2.5, "float"), # multiplo de ATR exigido al retorno acumulado
    "n_atr": (5, 30, "int"),           # barras usadas para el ATR
    "hold_bars": (1, 8, "int"),        # barras que se mantiene la posicion tras la entrada
}


def _compute_core(df, overlap_hour, umbral_atr, n_atr):
    """Calculos compartidos entre indicators() y generate_signals().

    Todo se referencia con shift(1) o con datos de barras ya cerradas
    respecto a la barra evaluada, para no usar informacion futura.
    """
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]

    prev_close = close.shift(1)

    # True range y ATR, disponibles al ABRIR la barra actual (usan solo
    # barras ya cerradas: shift(1) sobre el ATR calculado hasta la barra previa).
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_closed = tr.rolling(window=n_atr, min_periods=n_atr).mean()
    atr = atr_closed.shift(1)

    # Apertura de la sesion europea = open de la primera barra de cada dia.
    day_key = df.index.normalize()
    session_open = df.groupby(day_key)["open"].transform("first")

    # Retorno acumulado desde la apertura europea hasta la ultima barra
    # ya cerrada antes de la barra evaluada (close.shift(1), nunca la propia barra).
    ref_close = close.shift(1)
    ret_acum = ref_close - session_open

    threshold_level = umbral_atr * atr

    hour_mask = pd.Series(df.index.hour == overlap_hour, index=df.index)

    valid = atr.notna() & ret_acum.notna()

    raw_signal = (
        hour_mask
        & valid
        & (ret_acum > 0)
        & (ret_acum > threshold_level)
    )

    return {
        "session_open": session_open,
        "ref_close": ref_close,
        "ret_acum": ret_acum,
        "atr": atr,
        "threshold_level": threshold_level,
        "hour_mask": hour_mask,
        "raw_signal": raw_signal.fillna(False),
    }


def indicators(df, overlap_hour, umbral_atr, n_atr, hold_bars):
    core = _compute_core(df, overlap_hour, umbral_atr, n_atr)

    out = pd.DataFrame(index=df.index)
    out["session_open"] = core["session_open"]
    out["ref_close_prev_bar"] = core["ref_close"]
    out["ret_acum"] = core["ret_acum"]
    out["atr"] = core["atr"]
    out["threshold_level"] = core["threshold_level"]
    out["overlap_bar"] = core["hour_mask"].astype(float)
    out["raw_signal"] = core["raw_signal"].astype(float)
    # hold_bars no genera una serie continua propia (es un contador de
    # barras), se documenta su efecto sobre la salida en generate_signals.
    out["hold_bars_param"] = float(hold_bars)
    return out


def generate_signals(df, overlap_hour, umbral_atr, n_atr, hold_bars):
    core = _compute_core(df, overlap_hour, umbral_atr, n_atr)
    raw_signal = core["raw_signal"]

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    close = df["close"].values
    low = df["low"].values
    raw_signal_arr = raw_signal.values

    in_position = False
    entry_idx = -1
    entry_low = None

    for i in range(n):
        if in_position:
            bars_held = i - entry_idx
            if bars_held >= 1:
                stop_hit = close[i] < entry_low
                time_hit = bars_held >= hold_bars
                if stop_hit or time_hit:
                    exits.iloc[i] = True
                    in_position = False
                    entry_idx = -1
                    entry_low = None
            continue

        if raw_signal_arr[i]:
            entries.iloc[i] = True
            in_position = True
            entry_idx = i
            entry_low = low[i]

    return entries, exits