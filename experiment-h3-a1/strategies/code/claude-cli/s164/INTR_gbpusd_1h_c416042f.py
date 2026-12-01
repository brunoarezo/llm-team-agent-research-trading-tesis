import pandas as pd
import numpy as np

# Estrategia: continuación del desequilibrio de la sesión europea (Londres)
# hacia el solapamiento Londres-Nueva York en GBPUSD 1h.
# Solo se opera en largo.

PARAM_SPACE = {
    "hora_ancla": (13, 17, "int"),      # hora (CET) de cierre de la barra ancla = apertura del solapamiento
    "mom_atr": (0.1, 2.0, "float"),     # múltiplo de ATR exigido al desplazamiento de la mañana europea
    "hold_bars": (1, 6, "int"),         # barras que se mantiene la posición tras la entrada
    "stop_atr": (0.5, 3.0, "float"),    # stop en múltiplos de ATR por debajo del mínimo de la barra ancla
    "vol_lookback": (10, 40, "int"),    # nº de mañanas previas usadas para la mediana de volumen
}

HORA_APERTURA_EU = 9   # apertura de la sesión europea (CET), fija según la tesis
ATR_PERIOD = 14


def _atr(df, period=ATR_PERIOD):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def indicators(df, hora_ancla, mom_atr, hold_bars, stop_atr, vol_lookback):
    hour = pd.Series(df.index.hour, index=df.index)
    day = pd.Series(df.index.normalize(), index=df.index)

    atr = _atr(df)

    # Apertura europea (09:00 CET): se propaga hacia adelante dentro del mismo
    # día -> en la barra ancla (posterior) ya es información pasada.
    is_eu_open = hour == HORA_APERTURA_EU
    eu_open_close = df["close"].where(is_eu_open)
    eu_open_price = eu_open_close.groupby(day).ffill()

    is_anchor = hour == hora_ancla
    ret_eu = (df["close"] / eu_open_price) - 1.0
    mom_threshold = mom_atr * atr / df["close"]

    # Volumen acumulado de la mañana europea (09:00 -> hora_ancla), causal (cumsum por día).
    morning_mask = (hour >= HORA_APERTURA_EU) & (hour <= hora_ancla)
    vol_morning = df["volume"].where(morning_mask, 0.0)
    vol_acum = vol_morning.groupby(day).cumsum()

    # Volumen total de la mañana (valor final, leído en la barra ancla) y su
    # mediana histórica, excluyendo el día actual (shift(1) sobre la serie diaria).
    morning_total_vol = vol_acum.where(is_anchor)
    daily_vol = morning_total_vol.groupby(day).first()
    lookback = max(int(vol_lookback), 2)
    daily_vol_median = (
        daily_vol.rolling(lookback, min_periods=max(lookback // 2, 2)).median().shift(1)
    )
    vol_ref = day.map(daily_vol_median)

    # Nivel de stop fijado en la barra ancla, propagado solo durante la
    # ventana de holding y desplazado una barra (se activa desde la barra siguiente).
    stop_level_raw = (df["low"] - stop_atr * atr).where(is_anchor)
    ffill_limit = max(int(hold_bars) - 1, 0)
    stop_level_active = (
        stop_level_raw.groupby(day).ffill(limit=ffill_limit).groupby(day).shift(1)
    )

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["eu_open_price"] = eu_open_price
    out["ret_eu"] = ret_eu
    out["mom_threshold"] = mom_threshold
    out["vol_acum_manana"] = vol_acum
    out["vol_mediana_ref"] = vol_ref
    out["stop_level_active"] = stop_level_active
    out["is_anchor"] = is_anchor.astype(float)
    return out


def generate_signals(df, hora_ancla, mom_atr, hold_bars, stop_atr, vol_lookback):
    ind = indicators(df, hora_ancla, mom_atr, hold_bars, stop_atr, vol_lookback)

    is_anchor = ind["is_anchor"] > 0.5
    momentum_ok = ind["ret_eu"] > ind["mom_threshold"]
    volume_ok = ind["vol_acum_manana"] > ind["vol_mediana_ref"]

    entries = (is_anchor & momentum_ok & volume_ok).fillna(False).astype(bool)

    exit_time = entries.shift(int(hold_bars)).fillna(False)
    stop_hit = (df["close"] < ind["stop_level_active"]).fillna(False)

    exits = (exit_time | stop_hit).fillna(False).astype(bool)

    return entries, exits