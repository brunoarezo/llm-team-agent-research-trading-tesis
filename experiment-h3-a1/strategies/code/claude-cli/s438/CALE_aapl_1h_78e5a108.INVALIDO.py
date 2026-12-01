import numpy as np
import pandas as pd

PARAM_SPACE = {
    "close_pos_pct": (0.1, 0.6, "float"),
    "last_bar_ret_max": (-0.5, 0.1, "float"),
    "vol_mult": (0.0, 2.0, "float"),
    "hold_bars": (1, 5, "int"),
    "range_lookback_days": (1, 5, "int"),
}


def _session_maps(df, range_lookback_days):
    """Construye, de forma causal, el día calendario, el rango (high/low)
    de los últimos `range_lookback_days` días y el volumen mediano del
    último tramo horario de las últimas 20 sesiones."""
    day = pd.Series(df.index.date, index=df.index)

    # Posición de la barra dentro de la sesión (1 = primera barra del día).
    bar_num_in_day = day.groupby(day).cumcount() + 1

    # Barra final de la sesión: la última marca horaria de cada día.
    # Se basa únicamente en la fecha de la barra (información de calendario,
    # no en precios futuros): se necesita saber cuándo cierra la sesión.
    next_day = day.shift(-1)
    is_last_bar = (day != next_day) | next_day.isna()

    # Rango diario (máximo/mínimo) de cada sesión completa, agregado por día.
    daily_high = df["high"].groupby(day).max()
    daily_low = df["low"].groupby(day).min()

    # Rango acumulado de los últimos `range_lookback_days` días (incluye el
    # día en curso: en la última barra de la sesión el día ya está completo,
    # así que no hay fuga de información).
    roll_high = daily_high.rolling(int(range_lookback_days), min_periods=1).max()
    roll_low = daily_low.rolling(int(range_lookback_days), min_periods=1).min()

    range_high = day.map(roll_high)
    range_low = day.map(roll_low)

    # Volumen de la última barra de cada sesión, y su mediana sobre las
    # 20 sesiones previas (se excluye el día actual con shift(1)).
    daily_last_vol = df["volume"].groupby(day).last()
    median_last_vol = daily_last_vol.shift(1).rolling(20, min_periods=1).median()
    median_vol_map = day.map(median_last_vol)

    return day, bar_num_in_day, is_last_bar, range_high, range_low, median_vol_map


def indicators(df, close_pos_pct, last_bar_ret_max, vol_mult, hold_bars, range_lookback_days):
    (
        day,
        bar_num_in_day,
        is_last_bar,
        range_high,
        range_low,
        median_vol_map,
    ) = _session_maps(df, range_lookback_days)

    bar_ret_pct = df["close"].pct_change() * 100.0

    span = (range_high - range_low).replace(0.0, np.nan)
    close_pos = (df["close"] - range_low) / span
    close_pos = close_pos.clip(lower=0.0, upper=1.0).fillna(1.0)

    vol_ratio = df["volume"] / median_vol_map.replace(0.0, np.nan)

    out = pd.DataFrame(index=df.index)
    out["bar_ret_pct"] = bar_ret_pct
    out["close_pos"] = close_pos
    out["range_high"] = range_high
    out["range_low"] = range_low
    out["vol_ratio"] = vol_ratio
    out["bar_num_in_day"] = bar_num_in_day.astype(float)
    out["is_last_bar"] = is_last_bar.astype(float)
    return out


def generate_signals(df, close_pos_pct, last_bar_ret_max, vol_mult, hold_bars, range_lookback_days):
    ind = indicators(
        df,
        close_pos_pct=close_pos_pct,
        last_bar_ret_max=last_bar_ret_max,
        vol_mult=vol_mult,
        hold_bars=hold_bars,
        range_lookback_days=range_lookback_days,
    )

    weak_close = ind["bar_ret_pct"] <= last_bar_ret_max
    low_tercile = ind["close_pos"] <= close_pos_pct

    if vol_mult > 0.0:
        vol_ok = ind["vol_ratio"] >= vol_mult
    else:
        vol_ok = pd.Series(True, index=df.index)

    entries = (ind["is_last_bar"] > 0.5) & weak_close & low_tercile & vol_ok
    entries = entries.fillna(False)

    exits = ind["bar_num_in_day"] == float(hold_bars)
    exits = exits.fillna(False)

    return entries, exits