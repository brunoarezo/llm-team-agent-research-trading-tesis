import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Prima overnight del S&P 500, escalada por rango, sin filtro de dirección
# ---------------------------------------------------------------------------
# Tesis: casi todo el retorno del S&P 500 se genera fuera del horario de
# contado (16:00 ET -> 9:30 ET del día siguiente). El tenedor de inventario
# nocturno asume riesgo de gap que no puede cubrir intradía, y cobra una
# prima por ello. No se filtra la entrada por dirección, cierre en fortaleza
# ni amplitud de rango binaria (eso fue lo que falló antes): se compra al
# cierre de la barra que cierra el contado americano, todos los días, sin
# excepción. El único uso del rango intradía es dimensionar cuánto dura el
# hold (más corto si el día fue más volátil de lo habitual, más largo si fue
# más tranquilo de lo habitual), acotado siempre cerca de hold_bars.
#
# El fallo previo ("la señal no dispara nunca") venía de encadenar
# condiciones que se anulaban entre sí. Aquí la entrada depende de una única
# condición (distancia en horas a hora_cierre <= tolerancia_horas), sin
# ningún AND adicional que pueda contradecirla.
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "hora_cierre": (14, 23, "int"),        # hora aproximada del cierre del contado americano
    "tolerancia_horas": (0, 3, "int"),     # tolerancia en horas para casar la barra de cierre
    "hold_bars": (3, 15, "int"),           # nº de barras base a mantener la posición overnight
    "rango_lookback": (5, 40, "int"),      # ventana (barras) para el rango relativo de referencia
    "max_hold": (5, 25, "int"),            # tope duro de barras en posición
}


def indicators(df, hora_cierre, tolerancia_horas, hold_bars, rango_lookback, max_hold):
    idx = df.index
    hour = pd.Series(idx.hour, index=idx, dtype=float)

    # Distancia circular (0-24h) entre la hora de la barra y hora_cierre.
    raw_dist = (hour - float(hora_cierre)).abs()
    dist_to_close = np.minimum(raw_dist, 24.0 - raw_dist)

    # Rango relativo de la propia barra (información contemporánea, no futura).
    rel_range = (df["high"] - df["low"]) / df["close"].replace(0, np.nan)

    # Rango relativo "normal" reciente: media móvil causal (incluye la barra
    # actual y hasta rango_lookback barras pasadas, nunca futuras).
    rango_baseline = rel_range.rolling(window=int(rango_lookback), min_periods=1).mean()

    # Cuánto se desvía el rango de hoy respecto de su propio promedio reciente.
    hold_multiplier = rel_range / rango_baseline.replace(0, np.nan)
    hold_multiplier = hold_multiplier.replace([np.inf, -np.inf], np.nan).fillna(1.0)
    # Se acota el efecto para que el hold no se dispare ni se desplome: como
    # mucho el doble o la mitad del hold base, siempre cerca de la reapertura
    # del día siguiente.
    hold_multiplier = hold_multiplier.clip(lower=0.5, upper=2.0)

    hold_efectivo_raw = float(hold_bars) / hold_multiplier
    hold_efectivo = hold_efectivo_raw.clip(lower=1.0, upper=float(max_hold))

    out = pd.DataFrame(
        {
            "hour": hour,
            "dist_to_close": dist_to_close,
            "rel_range": rel_range,
            "rango_baseline": rango_baseline,
            "hold_multiplier": hold_multiplier,
            "hold_efectivo": hold_efectivo,
        },
        index=idx,
    )
    return out


def generate_signals(df, hora_cierre, tolerancia_horas, hold_bars, rango_lookback, max_hold):
    ind = indicators(df, hora_cierre, tolerancia_horas, hold_bars, rango_lookback, max_hold)

    # Entrada: única condición, sin filtros adicionales que la contradigan.
    entries = (ind["dist_to_close"] <= float(tolerancia_horas)).fillna(False)

    n = len(df)
    exits = pd.Series(False, index=df.index)

    hold_int = ind["hold_efectivo"].round().astype(int)
    hold_int = hold_int.clip(lower=1, upper=int(max_hold))

    entry_positions = np.flatnonzero(entries.to_numpy())

    last_exit_pos = -1
    for pos in entry_positions:
        if pos <= last_exit_pos:
            # Ya hay una posición abierta desde una entrada anterior; se
            # ignora esta señal redundante (mismo comportamiento que
            # tendría un motor de portfolio sin acumulación de posiciones).
            continue
        target = pos + int(hold_int.iloc[pos])
        target = min(target, n - 1)
        exits.iloc[target] = True
        last_exit_pos = target

    exits = exits.fillna(False)

    return entries, exits