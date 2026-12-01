import pandas as pd
import numpy as np


PARAM_SPACE = {
    "barras_ventana": (2, 8, "int"),      # longitud de la ventana de cobertura en barras de 1h
    "k_ext": (0.3, 3.0, "float"),         # extension minima (en ATR) para considerar bloque vendedor
    "k_max": (1.0, 6.0, "float"),         # desvio diario maximo (en ATR) para descartar movimiento macro
    "hold_bars": (2, 20, "int"),          # barras maximas en la operacion
    "stop_atr": (0.5, 4.0, "float"),      # stop en multiplos de ATR por debajo de la entrada
}


def _atr20(df):
    high = df["high"]
    low = df["low"]
    close = df["close"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()], axis=1
    ).max(axis=1)
    return tr.rolling(20, min_periods=20).mean()


def indicators(df, barras_ventana, k_ext, k_max, hold_bars, stop_atr):
    open_ = df["open"]
    high = df["high"]
    low = df["low"]
    close = df["close"]
    volume = df["volume"]
    idx = df.index

    atr = _atr20(df)

    date = pd.Series(idx.date, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    # Volumen promedio historico por hora del dia, usando solo dias ANTERIORES
    # (expanding + shift(1) sobre la serie agregada por dia -> nada del dia actual
    # ni de dias futuros entra en el calculo).
    vol_pivot = pd.DataFrame({"date": date.values, "hour": hour.values, "volume": volume.values}).pivot_table(
        index="date", columns="hour", values="volume", aggfunc="mean"
    )
    hist_avg = vol_pivot.expanding(min_periods=1).mean().shift(1)

    valid_rows = hist_avg.notna().any(axis=1)
    anchor_hour_by_day = pd.Series(np.nan, index=hist_avg.index, dtype=float)
    if valid_rows.any():
        anchor_hour_by_day.loc[valid_rows] = hist_avg.loc[valid_rows].idxmax(axis=1).astype(float)

    anchor_hour = date.map(anchor_hour_by_day)

    in_window = (hour >= anchor_hour) & (hour < (anchor_hour + barras_ventana))

    # Apertura de la ventana de cobertura: open de la barra ancla, propagada
    # hacia adelante solo dentro del mismo dia (nunca hacia atras ni con datos futuros).
    window_start_open = open_.where(hour == anchor_hour)
    window_open = window_start_open.groupby(date).ffill()

    day_open = open_.groupby(date).transform("first")

    rng = high - low
    prev_rng = rng.shift(1)
    close_pos_in_range = (close - low) / rng.replace(0, np.nan)

    ext_dev = (window_open - close) / atr
    deviation = (close - day_open).abs() / atr

    out = pd.DataFrame(
        {
            "atr": atr,
            "anchor_hour": anchor_hour,
            "in_window": in_window.astype(float),
            "window_open": window_open,
            "day_open": day_open,
            "range": rng,
            "prev_range": prev_rng,
            "close_pos_in_range": close_pos_in_range,
            "ext_dev": ext_dev,
            "deviation": deviation,
        },
        index=idx,
    )
    return out


def generate_signals(df, barras_ventana, k_ext, k_max, hold_bars, stop_atr):
    ind = indicators(df, barras_ventana, k_ext, k_max, hold_bars, stop_atr)

    atr = ind["atr"]
    window_open = ind["window_open"]
    in_window = ind["in_window"] > 0.5
    ext_condition = ind["ext_dev"] >= k_ext
    absorption = (ind["range"] < ind["prev_range"]) & (
        ind["close_pos_in_range"] >= (2.0 / 3.0)
    )
    macro_filter = ind["deviation"] <= k_max

    entries = in_window & ext_condition & absorption & macro_filter & atr.notna() & window_open.notna()
    entries = entries.fillna(False).astype(bool)

    close = df["close"]
    idx = df.index
    date = pd.Series(idx.date, index=idx)

    entry_group = entries.cumsum()
    bars_since_entry = entries.groupby(entry_group).cumcount()

    has_open_trade = entry_group > 0

    time_exit = has_open_trade & (bars_since_entry >= hold_bars)

    entry_price = close.where(entries).ffill()
    entry_atr = atr.where(entries).ffill()
    entry_window_open = window_open.where(entries).ffill()
    entry_day = date.where(entries.values).ffill()

    recovery_exit = has_open_trade & (close >= entry_window_open)
    stop_exit = has_open_trade & (close <= (entry_price - stop_atr * entry_atr))
    # Cierre forzado: en cuanto cambia el dia de calendario respecto al dia
    # de entrada (proxy causal del cierre de sesion, sin usar informacion futura).
    forced_exit = has_open_trade & (date.values != entry_day.values)

    exits = has_open_trade & (time_exit | recovery_exit | stop_exit | forced_exit)
    exits = exits.fillna(False).astype(bool)

    return entries, exits