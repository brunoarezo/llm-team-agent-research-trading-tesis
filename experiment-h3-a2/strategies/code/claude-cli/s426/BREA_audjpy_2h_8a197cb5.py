import numpy as np
import pandas as pd

PARAM_SPACE = {
    "hora_corte": (2, 14, "int"),
    "margen_bps": (0.0, 20.0, "float"),
    "rango_max_atr": (0.3, 3.0, "float"),
    "hold_barras": (1, 10, "int"),
}


def _atr(df, periodo=14):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(periodo, min_periods=periodo).mean()


def indicators(df, hora_corte, margen_bps, rango_max_atr, hold_barras):
    idx = df.index
    day = idx.normalize()
    hour = idx.hour

    # Una barra de 2h se considera "asiática" si su cierre (hora de apertura + 2)
    # cae dentro de la ventana 00:00-hora_corte. Solo usa barras ya cerradas.
    asian_mask = (hour + 2) <= hora_corte

    high_asian = df["high"].where(asian_mask)
    low_asian = df["low"].where(asian_mask)

    # Máximo/mínimo acumulado dentro de la ventana asiática, luego mantenido
    # (ffill) para el resto del día una vez que la ventana se cierra.
    asian_high = high_asian.groupby(day).cummax()
    asian_high = asian_high.groupby(day).ffill()

    asian_low = low_asian.groupby(day).cummin()
    asian_low = asian_low.groupby(day).ffill()

    atr = _atr(df, 14)

    range_width = asian_high - asian_low
    threshold = asian_high * (1.0 + margen_bps / 10000.0)

    out = pd.DataFrame(index=idx)
    out["asian_high"] = asian_high
    out["asian_low"] = asian_low
    out["range_width"] = range_width
    out["atr"] = atr
    out["threshold"] = threshold
    out["post_cutoff"] = (~asian_mask).astype(int)
    return out


def generate_signals(df, hora_corte, margen_bps, rango_max_atr, hold_barras):
    idx = df.index
    day = idx.normalize()
    hour = idx.hour

    ind = indicators(df, hora_corte, margen_bps, rango_max_atr, hold_barras)
    asian_high = ind["asian_high"]
    atr = ind["atr"]
    range_width = ind["range_width"]
    threshold = ind["threshold"]

    asian_mask = (hour + 2) <= hora_corte
    post_cutoff = ~asian_mask

    range_ok = range_width < (rango_max_atr * atr)
    breakout = df["close"] > threshold

    raw_signal = (
        post_cutoff
        & breakout
        & range_ok
        & asian_high.notna()
        & atr.notna()
    )

    # Solo la primera barra del día en que se cumple la condición dispara entrada.
    day_cum = raw_signal.groupby(day).cumsum()
    entries = raw_signal & (day_cum == 1)

    bar_pos = pd.Series(np.arange(len(df)), index=idx)
    entry_bar = bar_pos.where(entries).groupby(day).ffill()
    bars_since_entry = bar_pos - entry_bar

    hold_exit = entry_bar.notna() & (bars_since_entry >= hold_barras)
    failed_breakout = entry_bar.notna() & (df["close"] < asian_high)
    last_bar_of_day = hour == 22

    exits = hold_exit | failed_breakout | last_bar_of_day

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)

    return entries, exits