import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dias": (2, 4, "int"),
    "k_sig": (0.3, 1.2, "float"),
}


def _session_return(df):
    # Barras cada 4h: 00,04,08,12,16,20. f_d definido al cierre de la barra 20:00
    # como close(20:00) / close(12:00) - 1. Se expresa como serie alineada con df,
    # con valor solo en las barras de las 20:00 (hora == 20), NaN en el resto.
    hour = df.index.hour
    close = df["close"]
    close_12 = close.where(hour == 12).ffill()
    f = close / close_12 - 1.0
    f = f.where(hour == 20)
    return f


def indicators(df, n_dias, k_sig):
    n_dias = int(round(n_dias))
    hour = df.index.hour

    f = _session_return(df)

    # Serie compacta solo con los valores en barras 20:00 (una por jornada),
    # usada para calcular la suma de n_dias jornadas sin usar informacion futura.
    f_on_20 = f.where(hour == 20)

    # Suma de las ultimas n_dias observaciones de f_on_20 (ignorando NaN intermedios
    # de las demas horas, ya que f_on_20 es NaN fuera de las barras 20:00).
    # Usamos rolling sobre la serie completa pero contando solo valores validos:
    f_filled = f_on_20.copy()
    valid_mask = f_filled.notna()

    # Para computar la suma rolling de n_dias "jornadas" necesitamos operar
    # sobre la subserie de barras 20:00 y luego reexpandir al indice original.
    sub = f_filled[valid_mask]
    S_sub = sub.rolling(window=n_dias, min_periods=n_dias).sum()

    # Desviacion tipica de esa misma suma de n_dias jornadas sobre las 120
    # jornadas anteriores (constante, no incluye la jornada actual para evitar
    # fuga, se usa shift(1) sobre la subserie de sumas).
    sS_sub = S_sub.shift(1).rolling(window=120, min_periods=120).std()

    # Reexpandimos a indice completo de df (NaN fuera de las barras 20:00).
    S = pd.Series(np.nan, index=df.index)
    sS = pd.Series(np.nan, index=df.index)
    S.loc[S_sub.index] = S_sub.values
    sS.loc[sS_sub.index] = sS_sub.values

    out = pd.DataFrame(index=df.index)
    out["f_session"] = f
    out["S"] = S
    out["sS"] = sS
    out["hour"] = hour
    return out


def generate_signals(df, n_dias, k_sig):
    n_dias = int(round(n_dias))
    ind = indicators(df, n_dias, k_sig)

    hour = ind["hour"]
    S = ind["S"]
    sS = ind["sS"]

    is_20 = (hour == 20)

    cond_entry = is_20 & (S > k_sig * sS) & (sS > 0)
    entries = cond_entry.fillna(False)

    n = len(df)
    bars_ahead = 6 * n_dias  # cada jornada son 6 barras de 4h

    entry_idx = np.flatnonzero(entries.to_numpy())
    exits = pd.Series(False, index=df.index)

    for i in entry_idx:
        target = i + bars_ahead
        if target < n:
            exits.iloc[target] = True
        else:
            # No existe la barra objetivo (fin de datos); no se puede cerrar
            # dentro del rango disponible, se omite (no se inventa salida futura).
            continue

    # Si hay salidas que caen en la misma barra que una entrada futura o se
    # solapan, se dejan tal cual: el motor de backtest gestiona la posicion
    # unica abierta a la vez (sin posicion abierta es condicion de entrada).

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits