import pandas as pd
import numpy as np
import math

# ---------------------------------------------------------------------------
# PARAM_SPACE
# ---------------------------------------------------------------------------
# hora_inicio / hhoras definen la ventana horaria de mínima profundidad
#   (cierre americano -> apertura asiática), en hora del servidor.
# umbral_sigma controla cuántas sigmas de retorno de 15min se exige para
#   considerar que hubo un desplazamiento de inmediatez.
# vent_vol es la ventana (en barras de 15min) usada para estimar la
#   volatilidad, la mediana de volumen y la media de precio de referencia.
# hold_bars es el horizonte máximo de la operación.
PARAM_SPACE = {
    "hora_inicio": (0, 23, "int"),
    "hhoras": (2, 10, "int"),
    "umbral_sigma": (1.0, 4.0, "float"),
    "vent_vol": (48, 600, "int"),
    "hold_bars": (2, 30, "int"),
}

# Constantes fijas (no son "parámetros libres" de la idea, son umbrales
# estructurales del filtro de actividad y del stop):
_PERCENTIL_TICS = 1.5   # volumen de la barra por debajo de 1.5x su mediana -> "no extremo"
_STOP_MULT = 3.0        # stop a 3 sigma por debajo del precio de entrada


def _hour_in_window(hours, hora_inicio, hhoras):
    hora_fin = (hora_inicio + hhoras) % 24
    if hora_fin > hora_inicio:
        return (hours >= hora_inicio) & (hours < hora_fin)
    else:
        # la ventana cruza la medianoche
        return (hours >= hora_inicio) | (hours < hora_fin)


def indicators(df, hora_inicio, hhoras, umbral_sigma, vent_vol, hold_bars):
    close = df["close"]
    volume = df["volume"]

    vent_vol_i = max(int(vent_vol), 2)

    ret = close.pct_change()

    # Estadísticos calculados SOLO con información hasta la barra anterior
    # (shift(1) sobre el rolling evita usar la barra actual en su propio umbral).
    roll_std = ret.rolling(vent_vol_i, min_periods=vent_vol_i).std()
    vol_std_ref = roll_std.shift(1)

    roll_median_vol = volume.rolling(vent_vol_i, min_periods=vent_vol_i).median()
    vol_median_ref = roll_median_vol.shift(1)

    roll_mean_close = close.rolling(vent_vol_i, min_periods=vent_vol_i).mean()
    # media de referencia de la barra anterior a la actual (close.shift(1) vs
    # roll_mean_close.shift(1): ambos usan información hasta t-1, sin fuga).
    mean_close_ref = roll_mean_close.shift(1)
    prev_close = close.shift(1)

    hours = df.index.hour
    hour_ok = pd.Series(
        _hour_in_window(hours, int(hora_inicio), int(hhoras)), index=df.index
    )

    out = pd.DataFrame(index=df.index)
    out["ret"] = ret
    out["vol_std_ref"] = vol_std_ref
    out["vol_median_ref"] = vol_median_ref
    out["mean_close_ref"] = mean_close_ref
    out["prev_close"] = prev_close
    out["hour_ok"] = hour_ok.astype(float)
    out["umbral_abs"] = float(umbral_sigma) * vol_std_ref
    out["volume"] = volume
    return out


def generate_signals(df, hora_inicio, hhoras, umbral_sigma, vent_vol, hold_bars):
    ind = indicators(df, hora_inicio, hhoras, umbral_sigma, vent_vol, hold_bars)

    close = df["close"].to_numpy()
    volume = ind["volume"].to_numpy()
    ret = ind["ret"].to_numpy()
    vol_std_ref = ind["vol_std_ref"].to_numpy()
    vol_median_ref = ind["vol_median_ref"].to_numpy()
    mean_close_ref = ind["mean_close_ref"].to_numpy()
    prev_close = ind["prev_close"].to_numpy()
    hour_ok = ind["hour_ok"].to_numpy().astype(bool)

    n = len(df)
    umbral_sigma_f = float(umbral_sigma)
    hold_bars_i = max(int(hold_bars), 1)

    # Condiciones de entrada (vectorizadas), con NaN -> False
    with np.errstate(invalid="ignore"):
        cond_drop = (ret < 0) & (np.abs(ret) > umbral_sigma_f * vol_std_ref)
        cond_not_extreme = volume < (_PERCENTIL_TICS * vol_median_ref)
        cond_no_trend = prev_close > mean_close_ref

    valid = (
        ~np.isnan(vol_std_ref)
        & ~np.isnan(vol_median_ref)
        & ~np.isnan(mean_close_ref)
        & ~np.isnan(prev_close)
    )

    eligible = hour_ok & cond_drop & cond_not_extreme & cond_no_trend & valid
    eligible = np.where(np.isnan(eligible.astype(float)), False, eligible)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_prev_close = 0.0
    stop_level = 0.0
    bars_held = 0

    for i in range(n):
        if not in_position:
            if eligible[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
                entry_prev_close = prev_close[i]  # cierre de la barra previa a la entrada
                std_at_entry = vol_std_ref[i]
                if np.isnan(std_at_entry):
                    std_at_entry = 0.0
                stop_level = close[i] - _STOP_MULT * std_at_entry * close[i]
        else:
            bars_held += 1
            price = close[i]
            cond_a = price >= entry_prev_close
            cond_b = bars_held >= hold_bars_i
            cond_c = price < stop_level
            if cond_a or cond_b or cond_c:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits