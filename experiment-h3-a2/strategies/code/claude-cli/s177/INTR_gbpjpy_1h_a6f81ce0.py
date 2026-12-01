import pandas as pd
import numpy as np

# Periodo fijo del ATR: no es parte de la tesis (que se centra en horario y
# umbral de retorno), por lo que se deja constante para respetar el máximo
# de 5 parámetros libres.
ATR_PERIOD = 14
# Hora UTC en la que se fuerza el cierre de cualquier posición abierta para
# no arrastrar riesgo overnight (antes del rollover FX ~22:00 UTC).
HORA_CIERRE_FORZADO = 21

PARAM_SPACE = {
    "hora_entrada": (8, 16, "int"),      # hora UTC de cierre de la barra de entrada (entorno del solape Londres-NY)
    "n_horas_eu": (1, 6, "int"),          # nº de barras hacia atrás que definen el "tramo europeo previo"
    "umbral_ret": (0.1, 2.0, "float"),    # umbral de magnitud del retorno negativo, en múltiplos de ATR
    "hold_bars": (1, 8, "int"),           # barras que se mantiene la posición como máximo
    "k_atr": (0.5, 4.0, "float"),         # stop de salida, en múltiplos de ATR desde el precio de entrada
}


def _atr(df):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(ATR_PERIOD, min_periods=ATR_PERIOD).mean()
    return atr


def indicators(df, hora_entrada, n_horas_eu, umbral_ret, hold_bars, k_atr):
    n_horas_eu = int(round(n_horas_eu))

    close = df["close"]
    atr = _atr(df)
    # Retorno acumulado del tramo europeo previo: desde la barra cerrada
    # n_horas_eu horas atrás hasta la barra actual cerrada. Solo usa datos
    # pasados (shift positivo).
    ret_eu = close - close.shift(n_horas_eu)
    umbral_abs = umbral_ret * atr
    magnitud = ret_eu.abs() - umbral_abs

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ret_eu"] = ret_eu
    out["umbral_abs"] = umbral_abs
    out["magnitud_exceso"] = magnitud
    return out


def generate_signals(df, hora_entrada, n_horas_eu, umbral_ret, hold_bars, k_atr):
    hora_entrada = int(round(hora_entrada))
    n_horas_eu = int(round(n_horas_eu))
    hold_bars = int(round(hold_bars))

    ind = indicators(df, hora_entrada, n_horas_eu, umbral_ret, hold_bars, k_atr)
    atr = ind["atr"].to_numpy()
    ret_eu = ind["ret_eu"].to_numpy()
    umbral_abs = ind["umbral_abs"].to_numpy()

    close = df["close"].to_numpy()
    hours = df.index.hour.to_numpy()

    valid = ~(np.isnan(atr) | np.isnan(ret_eu) | np.isnan(umbral_abs))
    condicion_hora = hours == hora_entrada
    condicion_debil = (ret_eu < 0) & (np.abs(ret_eu) > umbral_abs)
    signal_ok = condicion_hora & condicion_debil & valid

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    entry_price = np.nan
    bars_in_pos = 0

    for i in range(n):
        if in_position:
            bars_in_pos += 1
            stop_hit = (not np.isnan(atr[i])) and (
                close[i] < entry_price - k_atr * atr[i]
            )
            hold_done = bars_in_pos >= hold_bars
            forced_close = hours[i] >= HORA_CIERRE_FORZADO

            if stop_hit or hold_done or forced_close:
                exits[i] = True
                in_position = False
                entry_price = np.nan
                bars_in_pos = 0
        else:
            if signal_ok[i] and hours[i] < HORA_CIERRE_FORZADO:
                entries[i] = True
                in_position = True
                entry_price = close[i]
                bars_in_pos = 0

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits