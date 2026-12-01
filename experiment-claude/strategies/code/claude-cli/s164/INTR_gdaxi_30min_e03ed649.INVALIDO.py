import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Patrón intradía de continuación del primer tramo de la sesión europea
# en GDAXI 30min, con confirmación de expansión de actividad de tics.
#
# Se asume que `df` contiene únicamente barras de 30min de la sesión de
# contado europea (sin pre-market ni sesión nocturna). El "tramo de apertura"
# son las primeras `open_bars` barras completas de cada día de negociación.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "open_bars": (2, 8, "int"),      # nº de barras de 30min que forman el tramo inicial
    "ret_min": (0.1, 2.0, "float"),  # múltiplo del ATR% diario exigido al retorno del tramo
    "vol_mult": (1.0, 3.0, "float"), # múltiplo de la mediana de volumen del tramo (20 sesiones)
    "hold_bars": (2, 20, "int"),     # nº de barras que se mantiene la posición
    "pos_thresh": (0.5, 1.0, "float"),  # posición mínima del cierre dentro del rango del tramo
}


def _build_core(df, open_bars):
    """Construye, de forma causal, la estructura del tramo de apertura por día."""
    day = df.index.normalize()
    day_s = pd.Series(day, index=df.index)

    grp_day = df.groupby(day)
    bar_idx = grp_day.cumcount()
    day_size = grp_day["close"].transform("size")
    is_last_bar = bar_idx == (day_size - 1)

    is_leg = bar_idx < open_bars

    # Máximo/mínimo del tramo: acumulado causal dentro del tramo, luego congelado
    # (ffill) para el resto del día una vez el tramo se ha cerrado.
    masked_high = df["high"].where(is_leg)
    masked_low = df["low"].where(is_leg)

    leg_high = masked_high.groupby(day_s).cummax().groupby(day_s).ffill()
    leg_low = masked_low.groupby(day_s).cummin().groupby(day_s).ffill()

    # Volumen acumulado del tramo: suma causal dentro del tramo (0 fuera de él,
    # por lo que el cumsum queda congelado automáticamente tras el tramo).
    masked_vol = df["volume"].where(is_leg, 0.0)
    leg_vol = masked_vol.groupby(day_s).cumsum()

    # Apertura del tramo = open de la primera barra del día (causal, ffill hacia delante).
    first_open = df["open"].where(bar_idx == 0)
    leg_open = first_open.groupby(day_s).ffill()

    # Cierre del tramo: solo se conoce a partir de la barra bar_idx == open_bars-1.
    leg_close_raw = df["close"].where(bar_idx == (open_bars - 1))
    leg_close = leg_close_raw.groupby(day_s).ffill()

    tramo_closed = bar_idx >= (open_bars - 1)
    is_trigger_bar = bar_idx == (open_bars - 1)

    return {
        "day": day_s,
        "bar_idx": bar_idx,
        "is_last_bar": is_last_bar,
        "is_leg": is_leg,
        "leg_high": leg_high,
        "leg_low": leg_low,
        "leg_vol": leg_vol,
        "leg_open": leg_open,
        "leg_close": leg_close,
        "tramo_closed": tramo_closed,
        "is_trigger_bar": is_trigger_bar,
    }


def _daily_atr_frac(df, day_s):
    """ATR(14) diario expresado como fracción del cierre previo, desplazado un
    día completo para que, dentro de cualquier barra del día D, solo se use
    información de días ya cerrados (D-1 y anteriores)."""
    grp_day = df.groupby(day_s)
    d_high = grp_day["high"].max()
    d_low = grp_day["low"].min()
    d_close = grp_day["close"].last()
    prev_close = d_close.shift(1)

    tr = pd.concat(
        [
            d_high - d_low,
            (d_high - prev_close).abs(),
            (d_low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)

    atr14 = tr.rolling(14, min_periods=14).mean()
    atr_frac_daily = (atr14 / d_close).shift(1)  # solo días completados antes de D
    return atr_frac_daily


def _daily_vol_median20(leg_vol, day_s):
    """Mediana de los últimos 20 tramos equivalentes, excluyendo el día actual."""
    daily_leg_vol = leg_vol.groupby(day_s).last()
    median20 = daily_leg_vol.rolling(20, min_periods=20).median().shift(1)
    return median20


def indicators(df, open_bars, ret_min, vol_mult, hold_bars, pos_thresh):
    core = _build_core(df, open_bars)
    day_s = core["day"]

    tramo_ret = core["leg_close"] / core["leg_open"] - 1.0

    atr_frac_daily = _daily_atr_frac(df, day_s)
    atr_frac_intraday = day_s.map(atr_frac_daily)
    threshold_ret = ret_min * atr_frac_intraday

    median20_daily = _daily_vol_median20(core["leg_vol"], day_s)
    median20_intraday = day_s.map(median20_daily)
    vol_ratio = core["leg_vol"] / median20_intraday

    leg_range = core["leg_high"] - core["leg_low"]
    position_in_range = (core["leg_close"] - core["leg_low"]) / leg_range.replace(0.0, np.nan)

    out = pd.DataFrame(
        {
            "bar_idx": core["bar_idx"].astype(float),
            "is_trigger_bar": core["is_trigger_bar"].astype(float),
            "leg_open": core["leg_open"],
            "leg_high": core["leg_high"],
            "leg_low": core["leg_low"],
            "leg_close": core["leg_close"],
            "leg_vol": core["leg_vol"],
            "tramo_ret": tramo_ret,
            "atr_frac_intraday": atr_frac_intraday,
            "threshold_ret": threshold_ret,
            "vol_ratio": vol_ratio,
            "position_in_range": position_in_range,
            "is_last_bar": core["is_last_bar"].astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, open_bars, ret_min, vol_mult, hold_bars, pos_thresh):
    core = _build_core(df, open_bars)
    ind = indicators(df, open_bars, ret_min, vol_mult, hold_bars, pos_thresh)

    trigger = core["is_trigger_bar"]

    cond_ret = (ind["tramo_ret"] > 0) & (ind["tramo_ret"] > ind["threshold_ret"])
    cond_vol = ind["vol_ratio"] > vol_mult
    cond_pos = ind["position_in_range"] >= pos_thresh

    entries = trigger & cond_ret & cond_vol & cond_pos
    entries = entries.fillna(False).astype(bool)

    # Salida por tiempo: hold_bars barras después de la barra de entrada.
    time_exit = entries.shift(hold_bars).fillna(False).astype(bool)

    # Invalidación: el cierre cae por debajo del mínimo del tramo de apertura,
    # solo evaluable una vez el tramo ha finalizado.
    invalidation_exit = core["tramo_closed"] & (df["close"] < core["leg_low"])
    invalidation_exit = invalidation_exit.fillna(False).astype(bool)

    # Cierre forzoso al final de la sesión de contado europea.
    forced_close = core["is_last_bar"].fillna(False).astype(bool)

    exits = time_exit | invalidation_exit | forced_close
    exits = exits.fillna(False).astype(bool)

    return entries, exits