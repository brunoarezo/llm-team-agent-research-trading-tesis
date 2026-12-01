import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "gap_atr": (0.1, 1.5, "float"),
    "close_pos": (0.3, 0.9, "float"),
    "vol_mult": (0.5, 3.0, "float"),
    "hold_bars": (1, 8, "int"),
}


def _session_date(df):
    return pd.Series(df.index.date, index=df.index)


def indicators(df, gap_atr, close_pos, vol_mult, hold_bars):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    open_ = df["open"]
    volume = df["volume"]

    date = _session_date(df)

    # --- Primera barra de la sesión: cambia de fecha respecto a la barra anterior.
    # shift(1) mira hacia atrás -> no usa información futura.
    is_first_bar = date.ne(date.shift(1))

    # --- Proxy de última barra de la sesión regular (no se puede detectar el
    # cambio de día futuro sin shift(-1), que está prohibido). Se usa la hora
    # de la propia barra, información ya conocida en el momento de la barra.
    is_last_bar = pd.Series(df.index.hour >= 15, index=df.index)

    # --- ATR(14) causal sobre barras de 1h
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(14, min_periods=14).mean()

    # --- Máximo de la sesión anterior (nunca el de hoy): se calcula el máximo
    # diario y se desplaza un día hacia atrás antes de mapearlo a cada barra.
    daily_high = high.groupby(date).max()
    prev_session_high_by_day = daily_high.shift(1)
    prev_session_high = date.map(prev_session_high_by_day)
    prev_session_high = pd.Series(prev_session_high.values, index=df.index, dtype=float)

    gap_raw = open_ - prev_session_high
    gap_in_atr = gap_raw / atr.replace(0.0, np.nan)

    # --- Posición del cierre dentro del rango de la barra
    rng = (high - low)
    close_pos_val = np.where(rng > 0, (close - low) / rng, np.nan)
    close_pos_val = pd.Series(close_pos_val, index=df.index)

    # --- Volumen de la primera barra vs mediana de las últimas 20 sesiones
    first_bar_vol = volume.where(is_first_bar)
    daily_first_vol = first_bar_vol.groupby(date).first()
    rolling_median_vol = daily_first_vol.rolling(20, min_periods=5).median().shift(1)
    vol_threshold = date.map(rolling_median_vol)
    vol_threshold = pd.Series(vol_threshold.values, index=df.index, dtype=float)
    vol_ratio = volume / vol_threshold.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "atr": atr,
            "prev_session_high": prev_session_high,
            "gap_in_atr": gap_in_atr,
            "close_pos_val": close_pos_val,
            "vol_ratio": vol_ratio,
            "is_first_bar": is_first_bar.astype(float),
            "is_last_bar": is_last_bar.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, gap_atr, close_pos, vol_mult, hold_bars):
    ind = indicators(df, gap_atr, close_pos, vol_mult, hold_bars)

    close = df["close"]
    low = df["low"]

    cond_gap = ind["gap_in_atr"] >= gap_atr
    cond_close = ind["close_pos_val"] >= close_pos
    cond_vol = ind["vol_ratio"] >= vol_mult
    is_first_bar = ind["is_first_bar"] >= 0.5
    is_last_bar = ind["is_last_bar"] >= 0.5

    raw_entry = is_first_bar & cond_gap & cond_close & cond_vol
    raw_entry = raw_entry.fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    position_open = False
    entry_low = None
    bars_since_entry = 0

    close_vals = close.values
    low_vals = low.values
    raw_entry_vals = raw_entry.values
    is_last_bar_vals = is_last_bar.values

    for i in range(len(df)):
        if position_open:
            bars_since_entry += 1
            exit_now = False
            if close_vals[i] < entry_low:
                exit_now = True
            elif bars_since_entry >= hold_bars:
                exit_now = True
            elif is_last_bar_vals[i]:
                exit_now = True
            if exit_now:
                exits.iloc[i] = True
                position_open = False

        if not position_open:
            if raw_entry_vals[i]:
                entries.iloc[i] = True
                position_open = True
                entry_low = low_vals[i]
                bars_since_entry = 0

    return entries, exits