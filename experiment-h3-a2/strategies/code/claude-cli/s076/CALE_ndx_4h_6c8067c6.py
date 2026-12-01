import pandas as pd
import numpy as np
import math

PARAM_SPACE = {
    "ret_umbral": (0.005, 0.05, "float"),   # umbral de retorno semanal negativo (0.5% - 5%)
    "n": (5, 30, "int"),                    # periodo de la SMA de referencia de "semana débil"
    "max_hold": (5, 25, "int"),             # barras máximas de espera si el lunes es festivo
}


def _calendar_flags(df):
    """
    Construye, de forma estrictamente causal, las marcas de:
      - última barra 4h del jueves (fin de sesión del día)
      - primera barra 4h del lunes (inicio de sesión del día)

    No se compara nunca con filas futuras. Para detectar "fin del día" se usa
    un máximo EXPANDIDO (expanding) de la hora del día: en un grid horario fijo
    (p.ej. 00,04,08,12,16,20) ese máximo converge, tras el primer día completo
    observado, exactamente a la hora de cierre de sesión, y por construcción
    solo usa la barra actual y barras anteriores. Para detectar "inicio del
    día" se compara la hora actual con la hora de la barra ANTERIOR
    (shift(1), nunca shift(-1)).
    """
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)   # lunes=0 ... domingo=6
    hour = pd.Series(idx.hour, index=idx)

    running_max_hour = hour.expanding().max()          # solo pasado+actual
    is_day_last_bar = hour >= running_max_hour

    is_day_first_bar = hour < hour.shift(1)             # solo barra anterior
    is_day_first_bar = is_day_first_bar.fillna(False)

    # Descarta el artefacto de calentamiento: durante el primerísimo día de la
    # serie, el máximo expandido crece en cada barra y marcaría erróneamente
    # todas las barras como "última del día". Se exige haber visto ya al
    # menos un cambio real de día (información estrictamente pasada).
    seen_new_day = (is_day_first_bar.cumsum() >= 1)

    thursday_last_bar = (dow == 3) & is_day_last_bar & seen_new_day
    monday_first_bar = (dow == 0) & is_day_first_bar

    return thursday_last_bar, monday_first_bar


def indicators(df, ret_umbral, n, max_hold):
    close = df["close"]
    idx = df.index

    thursday_last_bar, monday_first_bar = _calendar_flags(df)

    # Retorno acumulado de la semana ISO en curso, hasta la barra actual.
    # transform('first') sobre un DataFrame ordenado cronológicamente siempre
    # devuelve el valor de la primera fila del grupo, cuya posición es <= a
    # la de cualquier otra fila del mismo grupo: nunca usa una fila futura.
    iso = idx.isocalendar()
    week_id = pd.Series(
        iso["year"].astype(int).values * 100 + iso["week"].astype(int).values,
        index=idx,
    )
    week_open = close.groupby(week_id).transform("first")
    week_ret = close / week_open - 1.0

    sma_n = close.rolling(n, min_periods=n).mean()
    dist_to_sma = close / sma_n - 1.0

    out = pd.DataFrame(index=df.index)
    out["week_ret"] = week_ret
    out["sma_n"] = sma_n
    out["dist_to_sma"] = dist_to_sma
    out["thursday_last_bar"] = thursday_last_bar.astype(float)
    out["monday_first_bar"] = monday_first_bar.astype(float)
    return out


def generate_signals(df, ret_umbral, n, max_hold):
    ind = indicators(df, ret_umbral, n, max_hold)
    close = df["close"]

    weak_week = ind["week_ret"] < -ret_umbral
    below_sma = close < ind["sma_n"]
    thursday_last_bar = ind["thursday_last_bar"] > 0.5
    monday_first_bar = ind["monday_first_bar"] > 0.5

    entries = (thursday_last_bar & weak_week & below_sma).fillna(False)

    # Salida forzosa tras max_hold barras desde la última entrada (por si el
    # lunes es festivo y no hay barra de "primer lunes"). Se calcula
    # propagando hacia adelante (ffill, causal) la posición de la última
    # entrada observada: solo usa información pasada/actual.
    n_bars = len(df)
    positions = np.arange(n_bars)
    entry_positions = np.where(entries.values, positions, np.nan)
    last_entry_pos = pd.Series(entry_positions, index=df.index).ffill().values

    has_entry = ~np.isnan(last_entry_pos)
    bars_since_entry = positions - last_entry_pos
    forced_exit = has_entry & (bars_since_entry == max_hold)

    exits = monday_first_bar.values | forced_exit
    exits = pd.Series(exits, index=df.index).fillna(False)

    return entries.astype(bool), exits.astype(bool)