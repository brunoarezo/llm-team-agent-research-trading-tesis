import pandas as pd
import numpy as np

PARAM_SPACE = {
    "shock_max": (-0.03, -0.003, "float"),
    "rango_mult": (1.0, 3.0, "float"),
    "atr_n": (5, 30, "int"),
    "hold_max": (3, 12, "int"),
}


def _true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def indicators(df, shock_max, rango_mult, atr_n, hold_max):
    close = df["close"]
    bar_return = close.pct_change()
    tr = _true_range(df)
    atr = tr.rolling(window=atr_n, min_periods=atr_n).mean().shift(1)
    tr_over_atr = tr / atr

    out = pd.DataFrame(index=df.index)
    out["bar_return"] = bar_return
    out["true_range"] = tr
    out["atr"] = atr
    out["tr_over_atr"] = tr_over_atr
    out["shock_ok"] = bar_return > shock_max
    out["vol_ok"] = tr_over_atr <= rango_mult
    out["setup"] = out["shock_ok"] & out["vol_ok"]
    return out


def generate_signals(df, shock_max, rango_mult, atr_n, hold_max):
    ind = indicators(df, shock_max, rango_mult, atr_n, hold_max)
    setup = ind["setup"].fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            if bars_held >= hold_max:
                exits.iloc[i] = True
                in_position = False
                bars_held = 0
                continue

        # La señal de entrada se decide con la barra ANTERIOR ya cerrada
        # (setup evaluado en i-1) y se ejecuta/cierra en la barra i,
        # que representa la primera barra de la sesión siguiente.
        if not in_position and i > 0 and setup.iloc[i - 1]:
            entries.iloc[i] = True
            in_position = True
            bars_held = 0
            # Salida forzosa al cierre de esta misma barra si hold_max
            # se define como 1 no tendría sentido operativo; se gestiona
            # normalmente cerrando en la barra siguiente salvo festivo.
            if hold_max <= 1:
                exits.iloc[i] = True
                in_position = False

    # Si se abrió posición y nunca se disparó la salida por hold_max,
    # se cierra en la siguiente barra disponible tras la entrada
    # (captura del hueco + primer tramo), salvo que ya se cerrara arriba.
    pos_idx = np.where(entries.values)[0]
    for idx in pos_idx:
        if idx + 1 < n and not exits.iloc[idx]:
            # buscar el primer cierre pendiente entre idx+1 y idx+hold_max
            target = min(idx + 1, n - 1)
            if not exits.iloc[idx + 1:idx + 1 + hold_max].any():
                exits.iloc[target] = True

    return entries, exits