import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (18, 23, "int"),
    "ma_larga": (50, 250, "int"),
    "hold_bars": (1, 6, "int"),
    "min_n": (3, 20, "int"),
}


def indicators(df, hora_entrada, ma_larga, hold_bars, min_n):
    close = df["close"]

    sma_larga = close.rolling(ma_larga).mean()

    # Hora de cada barra (asume index datetime en UTC)
    hora = pd.Series(df.index.hour, index=df.index)

    # Filtro de tendencia: cierre de la barra anterior por encima de su media
    tendencia_alcista = (close.shift(1) > sma_larga.shift(1)).astype(float)

    # Mínimo de las min_n barras previas (sin incluir la actual)
    min_previo = close.shift(1).rolling(min_n).min()

    ventana_rollover = (hora == hora_entrada).astype(float)

    out = pd.DataFrame(index=df.index)
    out["sma_larga"] = sma_larga
    out["hora"] = hora.astype(float)
    out["tendencia_alcista"] = tendencia_alcista
    out["min_previo"] = min_previo
    out["ventana_rollover"] = ventana_rollover
    return out


def generate_signals(df, hora_entrada, ma_larga, hold_bars, min_n):
    ind = indicators(df, hora_entrada, ma_larga, hold_bars, min_n)
    close = df["close"]

    entries = (ind["ventana_rollover"] == 1) & (ind["tendencia_alcista"] == 1)
    entries = entries.fillna(False)

    n = len(df)
    idx = df.index
    exits = pd.Series(False, index=idx)

    entry_positions = np.flatnonzero(entries.to_numpy())
    min_previo_arr = ind["min_previo"].to_numpy()
    close_arr = close.to_numpy()

    for pos in entry_positions:
        # Salida por tiempo tras hold_bars barras
        time_exit_pos = pos + hold_bars
        if time_exit_pos < n:
            exits.iloc[time_exit_pos] = True

        # Salida anticipada: cierre cae por debajo del mínimo de las min_n
        # barras previas a la entrada (nivel fijo, calculado en la entrada)
        umbral_salida = min_previo_arr[pos]
        if not np.isnan(umbral_salida):
            limite = min(time_exit_pos, n - 1) if time_exit_pos < n else n - 1
            for j in range(pos + 1, limite + 1):
                if close_arr[j] < umbral_salida:
                    exits.iloc[j] = True
                    break

    entries = entries & ~exits

    return entries, exits