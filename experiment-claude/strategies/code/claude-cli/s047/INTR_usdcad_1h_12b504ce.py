import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_ini": (4, 18, "int"),      # hora (UTC) de inicio de la ventana americana
    "ventana_h": (2, 8, "int"),      # duración en horas de la ventana americana
    "barras_senal": (1, 6, "int"),   # numero de barra dentro de la ventana usada como barra de senal (j)
    "umbral_k": (0.1, 3.0, "float"), # umbral de desplazamiento, en multiplos de ATR/close
    "atr_n": (5, 30, "int"),         # periodo del ATR usado como referencia de volatilidad
}


def _build(df, hora_ini, ventana_h, barras_senal, umbral_k, atr_n):
    idx = df.index
    hours = idx.hour

    window_end = hora_ini + ventana_h
    is_window = (hours >= hora_ini) & (hours < window_end)
    is_window = pd.Series(is_window, index=idx)

    session_date = idx.normalize()

    # numero de barra dentro de la ventana (0-based), solo valido donde is_window es True
    cum_in_session = is_window.astype(int).groupby(session_date).cumsum()
    window_bar_num = cum_in_session - 1

    # apertura de la primera barra de la ventora, propagada (hacia adelante) dentro del mismo dia
    first_open_raw = df["open"].where(is_window & (window_bar_num == 0))
    first_open = first_open_raw.groupby(session_date).ffill()

    ret_ventana = df["close"] / first_open - 1.0

    # ATR con datos ya cerrados (sin lookahead: usa close.shift(1))
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean()

    rng = (df["high"] - df["low"]).replace(0.0, np.nan)
    rango_pos = (df["close"] - df["low"]) / rng

    umbral_frac = umbral_k * atr / df["close"]

    # barra de senal efectiva: debe quedar al menos una barra libre antes del cierre forzoso
    n_bars_signal = max(1, min(int(barras_senal), ventana_h - 2)) if ventana_h - 2 >= 1 else 1
    signal_bar_mask = is_window & (window_bar_num == n_bars_signal)

    last_bar_mask = is_window & (window_bar_num == (ventana_h - 1))

    out = pd.DataFrame(index=idx)
    out["ret_ventana"] = ret_ventana
    out["atr"] = atr
    out["umbral_frac"] = umbral_frac
    out["rango_pos"] = rango_pos
    out["window_bar_num"] = window_bar_num.astype(float)
    out["signal_bar_mask"] = signal_bar_mask
    out["last_bar_mask"] = last_bar_mask
    out["is_window"] = is_window
    out["session_date"] = session_date

    return out


def indicators(df, hora_ini, ventana_h, barras_senal, umbral_k, atr_n):
    built = _build(df, hora_ini, ventana_h, barras_senal, umbral_k, atr_n)
    return built[["ret_ventana", "atr", "umbral_frac", "rango_pos", "window_bar_num"]]


def generate_signals(df, hora_ini, ventana_h, barras_senal, umbral_k, atr_n):
    built = _build(df, hora_ini, ventana_h, barras_senal, umbral_k, atr_n)

    cond_desplazamiento = built["ret_ventana"] > built["umbral_frac"]
    cond_tercio_superior = built["rango_pos"] >= (2.0 / 3.0)

    signal_raw = (
        built["signal_bar_mask"]
        & cond_desplazamiento
        & cond_tercio_superior
        & built["atr"].notna()
        & built["ret_ventana"].notna()
    )
    signal_raw = signal_raw.fillna(False)

    # entrada en la apertura de la barra siguiente a la barra de senal
    entries = signal_raw.shift(1, fill_value=False)

    # low de la barra de senal, propagado dentro del mismo dia para poder comparar en barras futuras
    signal_low_raw = df["low"].where(signal_raw)
    signal_low_ffill = signal_low_raw.groupby(built["session_date"]).ffill()

    stop_exit = built["is_window"] & signal_low_ffill.notna() & (df["low"] < signal_low_ffill)
    exits = (built["last_bar_mask"] | stop_exit).fillna(False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits