import pandas as pd
import numpy as np
import math

# Horas fijas de sesion (UTC) para el traspaso Londres -> Nueva York en xtiusd.
# No son parametros libres: son limites de calendario, no algo a optimizar.
EU_START_HOUR = 7   # apertura de la ventana europea
EU_END_HOUR = 13     # cierre de la ventana europea / primera barra de NY

PARAM_SPACE = {
    "ret_thr": (0.1, 2.0, "float"),
    "act_ma_n": (5, 30, "int"),
    "hold_bars": (2, 16, "int"),
    "stop_pct": (0.005, 0.05, "float"),
    "vol_window": (5, 30, "int"),
}


def _daily_frame(df, act_ma_n, vol_window):
    """Construye, sin usar informacion futura, las series diarias necesarias:
    volumen total de la ventana europea, media movil de ese volumen (excluyendo
    el dia en curso) y volatilidad diaria reciente (excluyendo el dia en curso).
    """
    day = df.index.normalize()

    hours = df.index.hour
    mask_eu = (hours >= EU_START_HOUR) & (hours < EU_END_HOUR)

    # Volumen total de la ventana europea, por dia.
    eu_vol_total = df["volume"].where(mask_eu, 0.0).groupby(day).sum()

    # Media movil de la actividad europea de los ultimos act_ma_n dias,
    # desplazada para no incluir el dia actual (solo dias ya cerrados).
    act_eu_ma_daily = (
        eu_vol_total.rolling(act_ma_n, min_periods=act_ma_n).mean().shift(1)
    )

    # Volatilidad diaria reciente calculada con cierres diarios pasados
    # (shift(1) excluye el dia actual, que aun no ha terminado).
    daily_close = df["close"].groupby(day).last()
    daily_ret = daily_close.pct_change()
    daily_vol = daily_ret.rolling(vol_window, min_periods=vol_window).std().shift(1)

    return day, mask_eu, act_eu_ma_daily, daily_vol


def indicators(df, ret_thr, act_ma_n, hold_bars, stop_pct, vol_window):
    day, mask_eu, act_eu_ma_daily, daily_vol_daily = _daily_frame(
        df, act_ma_n, vol_window
    )

    # Broadcast de series diarias a nivel de barra (sin usar informacion futura:
    # cada dia solo recibe el valor calculado con dias estrictamente anteriores).
    day_key = pd.Series(day, index=df.index)
    act_eu_ma_bar = day_key.map(act_eu_ma_daily)
    vol_daily_recent_bar = day_key.map(daily_vol_daily)

    # Retorno acumulado de close dentro de la ventana europea, materializado
    # progresivamente y congelado al cerrar la ventana (ffill solo hacia adelante).
    hours = df.index.hour
    minutes = df.index.minute

    eu_open_masked = df["close"].where((hours == EU_START_HOUR) & (minutes == 0))
    eu_open_ffill = eu_open_masked.groupby(day).ffill()

    eu_close_masked = df["close"].where(mask_eu)
    eu_close_ffill = eu_close_masked.groupby(day).ffill()

    ret_eu = eu_close_ffill / eu_open_ffill - 1.0

    # Actividad (volumen) acumulada de la ventana europea, congelada tras cerrarla.
    act_eu = df["volume"].where(mask_eu, 0.0).groupby(day).cumsum()

    out = pd.DataFrame(index=df.index)
    out["ret_eu"] = ret_eu
    out["act_eu"] = act_eu
    out["vol_daily_recent"] = vol_daily_recent_bar
    out["act_eu_ma"] = act_eu_ma_bar
    out["ret_threshold"] = ret_thr * vol_daily_recent_bar
    return out


def generate_signals(df, ret_thr, act_ma_n, hold_bars, stop_pct, vol_window):
    ind = indicators(df, ret_thr, act_ma_n, hold_bars, stop_pct, vol_window)

    hours = df.index.hour
    minutes = df.index.minute
    # Primera barra posterior al cierre completo de la ventana europea.
    entry_window = (hours == EU_END_HOUR) & (minutes == 0)

    valid = (
        ind["ret_eu"].notna()
        & ind["vol_daily_recent"].notna()
        & ind["act_eu"].notna()
        & ind["act_eu_ma"].notna()
    )

    cond_ret = ind["ret_eu"] > (ret_thr * ind["vol_daily_recent"])
    cond_act = ind["act_eu"] > ind["act_eu_ma"]

    entries = entry_window & valid & cond_ret & cond_act
    entries = entries.fillna(False).astype(bool)

    # Identificador de "operacion" incremental: cada entrada abre un nuevo grupo.
    entry_id = entries.cumsum()
    bars_since_entry = entries.groupby(entry_id).cumcount()

    close = df["close"]
    entry_price = close.where(entries).groupby(entry_id).transform("first")

    in_trade = entry_id > 0
    exit_scheduled = in_trade & (bars_since_entry == hold_bars)

    stop_price = entry_price * (1.0 - stop_pct)
    stop_hit = (
        in_trade
        & (bars_since_entry >= 1)
        & (bars_since_entry <= hold_bars)
        & (close < stop_price)
    )

    raw_exit = exit_scheduled | stop_hit
    # Nos quedamos solo con la primera ocurrencia de salida dentro de cada operacion.
    exit_rank = raw_exit.groupby(entry_id).cumsum()
    exits = raw_exit & (exit_rank == 1)
    exits = exits.fillna(False).astype(bool)

    return entries, exits