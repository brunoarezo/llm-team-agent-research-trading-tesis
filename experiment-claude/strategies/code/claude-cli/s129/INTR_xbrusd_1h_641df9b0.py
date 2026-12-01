import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (6, 20, "int"),
    "lookback_horas": (1, 6, "int"),
    "hold_horas": (1, 10, "int"),
}


def indicators(df, hora_entrada, lookback_horas, hold_horas):
    """
    Valores continuos intermedios, todos calculados exclusivamente con
    información ya cerrada (shift(1) hacia atrás, sin mirar la barra actual
    salvo su propia hora del índice, que es un dato conocido de antemano).

    - hour: hora UTC de cada barra (del índice).
    - block_return: retorno del bloque de 'lookback_horas' horas
      inmediatamente anterior a la barra actual, usando solo cierres ya
      cerrados (close.shift(1) frente a close.shift(1+lookback_horas)).
    - block_high: máximo de 'high' dentro de ese mismo bloque previo ya
      cerrado (high.shift(1).rolling(lookback_horas).max()).
    """
    hour = pd.Series(df.index.hour, index=df.index)

    prev_close = df["close"].shift(1)
    block_start_close = df["close"].shift(1 + lookback_horas)
    block_return = (prev_close - block_start_close) / block_start_close

    block_high = df["high"].shift(1).rolling(window=lookback_horas).max()

    out = pd.DataFrame(
        {
            "hour": hour,
            "block_return": block_return,
            "block_high": block_high,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, lookback_horas, hold_horas):
    ind = indicators(df, hora_entrada, lookback_horas, hold_horas)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    # Condición de entrada: barra cuya hora UTC coincide con hora_entrada y
    # cuyo bloque previo (ya cerrado) tuvo retorno negativo.
    entry_mask = (ind["hour"] == hora_entrada) & (ind["block_return"] < 0)
    entry_mask = entry_mask.fillna(False)

    entry_positions = np.flatnonzero(entry_mask.values)
    close_arr = df["close"].values
    high_arr = df["high"].values
    target_arr = ind["block_high"].values

    last_exit_pos = -1  # evita solapar salidas si dos entradas cayeran muy cerca
    for pos in entry_positions:
        if pos <= last_exit_pos:
            # ya hay una posición abierta por una entrada anterior sin cerrar
            continue
        target = target_arr[pos]
        if np.isnan(target):
            continue

        entries.iloc[pos] = True

        max_exit_pos = min(pos + hold_horas, n - 1)
        exit_pos = max_exit_pos
        found = False
        # Busca la primera barra posterior a la entrada, dentro del horizonte
        # de hold_horas, en la que el precio (high) supera el máximo del
        # bloque previo (objetivo alcanzado). Solo usa datos de barras que ya
        # se están evaluando en su propio cierre, nunca futuras a esa barra.
        for j in range(pos + 1, max_exit_pos + 1):
            if high_arr[j] >= target:
                exit_pos = j
                found = True
                break
        if not found:
            exit_pos = max_exit_pos

        exits.iloc[exit_pos] = True
        last_exit_pos = exit_pos

    return entries, exits