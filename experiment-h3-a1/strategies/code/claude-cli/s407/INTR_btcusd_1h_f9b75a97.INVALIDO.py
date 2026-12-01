import numpy as np
import pandas as pd
import math

# ---------------------------------------------------------------------------
# Estrategia: estacionalidad intradía condicionada en btcusd.
# Se compra en la apertura del lunes europeo cuando el fin de semana recién
# cerrado (sábado 00:00 - domingo 23:00, 48 barras de 1h) muestra actividad
# de volumen anormalmente baja frente a su propia norma histórica Y además
# el precio cayó durante ese fin de semana delgado.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "semanas_norma": (4, 52, "int"),
    "ratio_actividad": (0.3, 1.2, "float"),
    "caida_fds_bps": (0.0, 400.0, "float"),
    "hold_bars": (2, 48, "int"),
}


def _weekend_metrics(df, semanas_norma):
    """Calcula, por barra, las métricas del fin de semana recién cerrado,
    válidas únicamente en la primera barra del lunes (hora 0). No usa
    información futura: todo se construye con shift() hacia atrás."""

    semanas_norma = int(round(semanas_norma))

    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)   # lunes=0 ... domingo=6
    hour = pd.Series(idx.hour, index=idx)

    is_monday_open = (dow == 0) & (hour == 0)

    # Guarda de alineación: la barra 48 posiciones atrás debe ser
    # sábado 00:00 (inicio del bloque de fin de semana de 48 barras).
    dow_shift48 = dow.shift(48)
    hour_shift48 = hour.shift(48)
    valid_align = (dow_shift48 == 5) & (hour_shift48 == 0)

    monday_mask = is_monday_open & valid_align

    volume = df["volume"]
    close = df["close"]

    # Volumen total del fin de semana = suma de las 48 barras previas
    # (sábado 00:00 .. domingo 23:00), sin incluir la barra actual.
    act_fds = volume.shift(1).rolling(window=48, min_periods=48).sum()

    # Cierre del viernes (49 barras atrás = viernes 23:00) y cierre del
    # domingo (1 barra atrás = domingo 23:00).
    friday_close = close.shift(49)
    sunday_close = close.shift(1)
    weekend_ret = sunday_close / friday_close - 1.0

    # Norma histórica: mediana de act_fds sobre los últimos `semanas_norma`
    # fines de semana ANTERIORES (excluye el que se acaba de cerrar).
    act_fds_monday = act_fds[monday_mask]
    norma_monday = (
        act_fds_monday.shift(1)
        .rolling(window=semanas_norma, min_periods=semanas_norma)
        .median()
    )
    norma_full = norma_monday.reindex(idx)

    ratio_activity = act_fds / norma_full

    return {
        "act_fds": act_fds,
        "act_norma": norma_full,
        "ratio_activity": ratio_activity,
        "weekend_ret": weekend_ret,
        "friday_close": friday_close,
        "monday_mask": monday_mask,
    }


def indicators(df, semanas_norma, ratio_actividad, caida_fds_bps, hold_bars):
    # hold_bars no afecta a los valores continuos del indicador (solo a la
    # salida), pero se declara igual para cumplir el contrato.
    m = _weekend_metrics(df, semanas_norma)

    out = pd.DataFrame(index=df.index)
    out["act_fds"] = m["act_fds"]
    out["act_norma"] = m["act_norma"]
    out["ratio_activity"] = m["ratio_activity"]
    out["weekend_ret"] = m["weekend_ret"]
    out["friday_close"] = m["friday_close"]
    out["caida_umbral"] = -float(caida_fds_bps) / 10000.0
    out["ratio_umbral"] = float(ratio_actividad)
    return out


def generate_signals(df, semanas_norma, ratio_actividad, caida_fds_bps, hold_bars):
    hold_bars = int(round(hold_bars))
    if hold_bars < 1:
        hold_bars = 1

    m = _weekend_metrics(df, semanas_norma)
    ratio_activity = m["ratio_activity"]
    weekend_ret = m["weekend_ret"]
    friday_close = m["friday_close"]
    monday_mask = m["monday_mask"]

    umbral_caida = -float(caida_fds_bps) / 10000.0

    cond_thin = ratio_activity < float(ratio_actividad)
    cond_drop = weekend_ret < umbral_caida

    entry_mask = (
        monday_mask
        & cond_thin
        & cond_drop
        & ratio_activity.notna()
        & weekend_ret.notna()
        & friday_close.notna()
    )

    n = len(df)
    close_vals = df["close"].values
    friday_close_vals = friday_close.values

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.where(entry_mask.values)[0]

    for pos in entry_positions:
        entries.iloc[pos] = True

        fc = friday_close_vals[pos]
        end_pos = min(pos + hold_bars, n - 1)
        exit_pos = end_pos

        if not np.isnan(fc):
            for j in range(pos + 1, end_pos + 1):
                if close_vals[j] >= fc:
                    exit_pos = j
                    break

        exits.iloc[exit_pos] = True

    return entries, exits