import pandas as pd
import numpy as np

PARAM_SPACE = {
    "ventana_pre": (2, 6, "int"),
    "umbral_atr": (0.2, 1.5, "float"),
    "hold_bars": (1, 6, "int"),
    "atr_len": (10, 150, "int"),
}


def _atr(df, atr_len):
    prev_close = df["close"].shift(1)
    tr1 = df["high"] - df["low"]
    tr2 = (df["high"] - prev_close).abs()
    tr3 = (df["low"] - prev_close).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    atr = tr.rolling(atr_len, min_periods=atr_len).mean()
    return atr


def indicators(df, ventana_pre, umbral_atr, hold_bars, atr_len):
    close = df["close"]
    atr = _atr(df, atr_len)

    # Movimiento de precio (en nivel) durante la ventana previa al fix,
    # medido hasta el cierre de la barra actual (incluido).
    price_move = close - close.shift(ventana_pre)

    # Umbral en nivel de precio equivalente a umbral_atr * ATR
    threshold_level = umbral_atr * atr

    # Marca de la barra que cierra a las 16:00 hora de Londres (fin de la
    # ventana del fix) y de la barra que cierra a las 20:00 (cierre forzoso).
    is_fix_bar = (df.index.hour == 16).astype(int)
    is_forced_close_bar = (df.index.hour == 20).astype(int)

    # Nivel de referencia pre-fix: cierre de la barra anterior al inicio de
    # la ventana (lo que debería "devolverse" el precio).
    pre_fix_level = close.shift(ventana_pre)

    out = pd.DataFrame(
        {
            "atr": atr,
            "price_move": price_move,
            "threshold_level": threshold_level,
            "is_fix_bar": is_fix_bar,
            "is_forced_close_bar": is_forced_close_bar,
            "pre_fix_level": pre_fix_level,
        },
        index=df.index,
    )
    return out


def generate_signals(df, ventana_pre, umbral_atr, hold_bars, atr_len):
    ind = indicators(df, ventana_pre, umbral_atr, hold_bars, atr_len)

    close = df["close"]
    n = len(df)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    price_move = ind["price_move"].to_numpy()
    threshold_level = ind["threshold_level"].to_numpy()
    is_fix_bar = ind["is_fix_bar"].to_numpy()
    is_forced_close_bar = ind["is_forced_close_bar"].to_numpy()
    pre_fix_level = ind["pre_fix_level"].to_numpy()
    close_vals = close.to_numpy()

    in_position = False
    bars_in_trade = 0
    recovery_level = np.nan

    for i in range(n):
        if not in_position:
            # Solo se evalúa entrada en la barra de cierre del fix (16:00),
            # usando únicamente información hasta la barra actual.
            if (
                is_fix_bar[i] == 1
                and not np.isnan(price_move[i])
                and not np.isnan(threshold_level[i])
                and price_move[i] < 0
                and abs(price_move[i]) > threshold_level[i]
            ):
                entries.iloc[i] = True
                in_position = True
                bars_in_trade = 0
                recovery_level = pre_fix_level[i]
        else:
            bars_in_trade += 1
            recovered = (not np.isnan(recovery_level)) and (
                close_vals[i] >= recovery_level
            )
            held_enough = bars_in_trade >= hold_bars
            forced_close = is_forced_close_bar[i] == 1

            if recovered or held_enough or forced_close:
                exits.iloc[i] = True
                in_position = False
                bars_in_trade = 0
                recovery_level = np.nan

    return entries, exits