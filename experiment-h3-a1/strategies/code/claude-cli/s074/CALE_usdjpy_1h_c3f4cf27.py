import pandas as pd
import numpy as np

PARAM_SPACE = {
    "dia_entrada": (2, 3, "int"),      # 2 = miércoles, 3 = jueves (dayofweek)
    "hora_entrada": (10, 20, "int"),   # hora de la barra de entrada (0-23)
    "hold_bars": (12, 36, "int"),      # barras hasta la salida (~1 día operativo)
}


def indicators(df, dia_entrada, hora_entrada, hold_bars):
    idx = df.index
    dow = pd.Series(idx.dayofweek, index=idx)
    hour = pd.Series(idx.hour, index=idx)

    es_dia = (dow == dia_entrada).astype(int)
    es_hora = (hour == hora_entrada).astype(int)
    marca_entrada = (es_dia & es_hora).astype(int)

    # Contador continuo de barras transcurridas desde la última marca de entrada
    barras_desde_entrada = pd.Series(np.nan, index=idx)
    contador = np.nan
    valores = np.empty(len(idx))
    for i in range(len(idx)):
        if marca_entrada.iloc[i] == 1:
            contador = 0.0
        elif not np.isnan(contador):
            contador += 1.0
        valores[i] = contador if not np.isnan(contador) else np.nan
    barras_desde_entrada = pd.Series(valores, index=idx)

    out = pd.DataFrame(
        {
            "dow": dow.astype(float),
            "hour": hour.astype(float),
            "marca_entrada": marca_entrada.astype(float),
            "barras_desde_entrada": barras_desde_entrada,
            "hold_bars_objetivo": float(hold_bars),
        },
        index=idx,
    )
    return out


def generate_signals(df, dia_entrada, hora_entrada, hold_bars):
    idx = df.index
    dow = idx.dayofweek
    hour = idx.hour

    entries = pd.Series((dow == dia_entrada) & (hour == hora_entrada), index=idx)

    # Salida: hold_bars barras después de cada entrada, calculado por posición
    n = len(idx)
    exits = np.zeros(n, dtype=bool)
    entry_positions = np.flatnonzero(entries.to_numpy())
    for pos in entry_positions:
        exit_pos = pos + hold_bars
        if exit_pos < n:
            exits[exit_pos] = True

    exits = pd.Series(exits, index=idx)

    return entries, exits