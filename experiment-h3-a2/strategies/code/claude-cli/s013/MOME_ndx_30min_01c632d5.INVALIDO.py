import numpy as np
import pandas as pd

# --------------------------------------------------------------------------
# Persistencia del flujo de rebalanceo de futuros en el Nasdaq: continuación
# de la última hora americana medida sobre la sesión previa cerrada.
#
# Convención de barras: cada fila está indexada por su hora de APERTURA.
# La "barra de las 20:00" abarca 20:00-20:30 (cierra a las 20:30, que es el
# valor `close_20h` de la idea). La "barra de las 20:30" abarca 20:30-21:00
# y es, a la vez, la última ventana de la sesión: se entra en su apertura y
# se cierra en su propio cierre (o antes, si salta el stop intradía).
# --------------------------------------------------------------------------

PARAM_SPACE = {
    "r_min": (0.001, 0.03, "float"),   # retorno mínimo de sesión hasta la barra de decisión (20:00)
    "pos_hi": (0.5, 0.95, "float"),    # posición mínima dentro del rango de sesión (cercanía al máximo)
    "n_days": (5, 40, "int"),          # nº de sesiones previas para la mediana de volumen acumulado
    "k_stop": (0.2, 2.0, "float"),     # múltiplo del rango de sesión usado como stop intradía
}

_DECISION_HOUR, _DECISION_MIN = 20, 0   # barra cuyo cierre es "close_20h"
_ENTRY_HOUR, _ENTRY_MIN = 20, 30        # apertura de la última ventana de la sesión
_EXIT_HOUR, _EXIT_MIN = 21, 0           # cierre programado de la sesión (cierre de contado)


def indicators(df, r_min, pos_hi, n_days, k_stop):
    day = df.index.normalize()

    decision_mask = pd.Series(
        (df.index.hour == _DECISION_HOUR) & (df.index.minute == _DECISION_MIN),
        index=df.index,
    )

    session_open = df.groupby(day)["open"].transform("first")
    cum_max_high = df.groupby(day)["high"].cummax()
    cum_min_low = df.groupby(day)["low"].cummin()
    cum_vol = df.groupby(day)["volume"].cumsum()

    rng = (cum_max_high - cum_min_low).replace(0.0, np.nan)
    r = df["close"] / session_open - 1.0
    pos = (df["close"] - cum_min_low) / rng

    # --- umbral histórico de volumen: mediana de las últimas n_days sesiones
    #     (usa solo sesiones PREVIAS, nunca la sesión en curso) -------------
    vol_decision_raw = cum_vol.where(decision_mask)
    daily_vol = vol_decision_raw.dropna()
    daily_vol_by_day = daily_vol.groupby(daily_vol.index.normalize()).first()
    vol_median_hist = (
        daily_vol_by_day.shift(1)
        .rolling(n_days, min_periods=max(3, n_days // 3))
        .median()
    )
    day_key = pd.Series(day, index=df.index)
    vol_umbral = day_key.map(vol_median_hist)

    # --- condiciones evaluadas exactamente en la barra de decisión (20:00),
    #     propagadas hacia adelante dentro de la misma sesión hasta la
    #     apertura de la barra de entrada (20:30) --------------------------
    r_decision = r.where(decision_mask).groupby(day).ffill()
    pos_decision = pos.where(decision_mask).groupby(day).ffill()
    vol_cond_raw = (cum_vol > vol_umbral).where(decision_mask)
    vol_ok_decision = vol_cond_raw.astype(float).groupby(day).ffill()

    stop_level_raw = (df["close"] - k_stop * rng).where(decision_mask)
    stop_level = stop_level_raw.groupby(day).ffill()

    out = pd.DataFrame(index=df.index)
    out["session_open"] = session_open
    out["r_sesion"] = r
    out["pos_sesion"] = pos
    out["vol_cum_sesion"] = cum_vol
    out["vol_umbral_mediana"] = vol_umbral
    out["r_decision"] = r_decision
    out["pos_decision"] = pos_decision
    out["vol_ok_decision"] = vol_ok_decision
    out["stop_level"] = stop_level
    return out


def generate_signals(df, r_min, pos_hi, n_days, k_stop):
    ind = indicators(df, r_min, pos_hi, n_days, k_stop)

    entry_mask = (df.index.hour == _ENTRY_HOUR) & (df.index.minute == _ENTRY_MIN)
    exit_mask = (df.index.hour == _EXIT_HOUR) & (df.index.minute == _EXIT_MIN)

    condicion = (
        (ind["r_decision"] > r_min)
        & (ind["pos_decision"] > pos_hi)
        & (ind["vol_ok_decision"] > 0.5)
    )

    entries = condicion & entry_mask

    # Stop intradía: si en la propia barra de entrada el precio ya perfora
    # el nivel de stop, se cierra ahí mismo en lugar de esperar al cierre
    # programado de la sesión (21:00).
    stop_hit = df["low"] < ind["stop_level"]
    exits = exit_mask | (entry_mask & stop_hit)

    entries = entries.fillna(False).astype(bool)
    exits = exits.fillna(False).astype(bool)
    return entries, exits