import pandas as pd
import numpy as np

PARAM_SPACE = {
    "j": (3, 7, "int"),          # barras bajistas consecutivas mínimas para activar la señal
    "c": (0.5, 3.0, "float"),    # múltiplo de ATR(50) exigido al recorrido de la secuencia
    "bb_period": (20, 60, "int"),   # periodo de la media/banda de Bollinger
    "bb_mult": (1.5, 3.0, "float"), # desviaciones estándar de la banda de Bollinger
    "h": (5, 20, "int"),         # barras máximas en posición (salida por tiempo)
}


def indicators(df, j, c, bb_period, bb_mult, h):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # Racha de barras bajistas consecutivas (close < close previo), terminada en la barra actual.
    down = close < prev_close
    grp = (~down).cumsum()
    streak = down.groupby(grp).cumcount() + 1
    streak = streak.where(down, 0).astype(float)

    # Recorrido acumulado de la secuencia: caída de precio a lo largo de las últimas j barras.
    seq_displacement = close.shift(j) - close

    # ATR(50) usando rango verdadero clásico, sin mirar al futuro.
    tr1 = high - low
    tr2 = (high - prev_close).abs()
    tr3 = (low - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr50 = tr.rolling(50, min_periods=50).mean()

    # Banda de Bollinger sobre el cierre.
    bb_mid = close.rolling(bb_period, min_periods=bb_period).mean()
    bb_std = close.rolling(bb_period, min_periods=bb_period).std()
    bb_upper = bb_mid + bb_mult * bb_std
    bb_lower = bb_mid - bb_mult * bb_std

    dist_to_lower = close - bb_lower

    out = pd.DataFrame(index=df.index)
    out["streak"] = streak
    out["seq_displacement"] = seq_displacement
    out["atr50"] = atr50
    out["bb_mid"] = bb_mid
    out["bb_upper"] = bb_upper
    out["bb_lower"] = bb_lower
    out["dist_to_lower"] = dist_to_lower
    return out


def generate_signals(df, j, c, bb_period, bb_mult, h):
    ind = indicators(df, j, c, bb_period, bb_mult, h)
    close = df["close"]
    low = df["low"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    streak = ind["streak"].to_numpy()
    seq_disp = ind["seq_displacement"].to_numpy()
    atr = ind["atr50"].to_numpy()
    bb_mid = ind["bb_mid"].to_numpy()
    bb_lower = ind["bb_lower"].to_numpy()
    close_arr = close.to_numpy()
    low_arr = low.to_numpy()

    stop_mult = 1.0
    warmup = max(j, bb_period, 50)

    in_position = False
    entry_i = -1
    entry_atr = np.nan
    seq_low = np.nan

    for i in range(n):
        if not in_position:
            if i < warmup:
                continue
            if np.isnan(atr[i]) or np.isnan(bb_lower[i]):
                continue
            cond_streak = streak[i] >= j
            cond_disp = seq_disp[i] >= c * atr[i]
            cond_bb = close_arr[i] < bb_lower[i]
            if cond_streak and cond_disp and cond_bb:
                entries.iloc[i] = True
                in_position = True
                entry_i = i
                entry_atr = atr[i]
                start = max(0, i - j + 1)
                seq_low = low_arr[start : i + 1].min()
        else:
            bars_held = i - entry_i
            exit_cond = False

            if not np.isnan(bb_mid[i]) and close_arr[i] > bb_mid[i]:
                exit_cond = True

            if bars_held >= h:
                exit_cond = True

            if not np.isnan(entry_atr) and close_arr[i] < (seq_low - stop_mult * entry_atr):
                exit_cond = True

            if exit_cond:
                exits.iloc[i] = True
                in_position = False
                entry_i = -1
                entry_atr = np.nan
                seq_low = np.nan

    return entries, exits