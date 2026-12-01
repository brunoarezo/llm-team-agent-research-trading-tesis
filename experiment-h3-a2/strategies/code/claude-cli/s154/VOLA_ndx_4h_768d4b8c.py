import numpy as np
import pandas as pd

# ============================================================================
# Ruptura de volatilidad con continuacion en NDX 4h tras compresion de rango
# ----------------------------------------------------------------------------
# Tesis: tras un periodo de compresion de rango (ATR corto/ATR largo bajo),
# una ruptura del canal Donchian coincide con el cambio de cobertura de
# gamma de los creadores de mercado de opciones (de larga/amortiguadora a
# corta/persecutoria), lo que fuerza continuacion direccional. Se sale
# cuando el rango vuelve a comprimirse por el lado bajo (stop Donchian
# corto), cuando la expansion de volatilidad ya se consumio (vol_ratio
# vuelve a subir por encima de un umbral fijo de referencia), o tras un
# numero maximo de barras en posicion.
# ============================================================================

PARAM_SPACE = {
    "n_atr_corto": (5, 20, "int"),        # ventana ATR corto (compresion/expansion)
    "n_atr_largo": (20, 80, "int"),       # ventana ATR largo (referencia de volatilidad)
    "ratio_compresion": (0.35, 0.85, "float"),  # umbral ATR_corto/ATR_largo para exigir compresion
    "n_donchian": (10, 60, "int"),        # ventana del canal de ruptura (entrada) y su mitad (salida)
    "hold_max": (10, 80, "int"),          # barras maximas en posicion
}


def _true_range(df):
    high = df["high"]
    low = df["low"]
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr


def indicators(df, n_atr_corto, n_atr_largo, ratio_compresion, n_donchian, hold_max):
    high = df["high"]
    low = df["low"]
    close = df["close"]

    tr = _true_range(df)
    atr_corto = tr.rolling(n_atr_corto).mean()
    atr_largo = tr.rolling(n_atr_largo).mean()
    vol_ratio = atr_corto / atr_largo

    n_exit = max(1, n_donchian // 2)

    # Niveles de ruptura calculados SOLO con barras previas a la actual
    # (shift(1) antes del rolling) para no incluir la barra en curso.
    donchian_high_prev = high.shift(1).rolling(n_donchian).max()
    donchian_low_prev = low.shift(1).rolling(n_exit).min()

    # Estado de compresion evaluado con la barra ya cerrada anterior,
    # de modo que la ruptura de la barra actual se juzga sobre un
    # contexto de volatilidad ya conocido de antemano.
    vol_ratio_prev = vol_ratio.shift(1)

    out = pd.DataFrame(
        {
            "atr_corto": atr_corto,
            "atr_largo": atr_largo,
            "vol_ratio": vol_ratio,
            "vol_ratio_prev": vol_ratio_prev,
            "donchian_high_prev": donchian_high_prev,
            "donchian_low_prev": donchian_low_prev,
            "close": close,
        },
        index=df.index,
    )
    return out


def generate_signals(df, n_atr_corto, n_atr_largo, ratio_compresion, n_donchian, hold_max):
    ind = indicators(df, n_atr_corto, n_atr_largo, ratio_compresion, n_donchian, hold_max)

    close = df["close"]

    compresion_previa = ind["vol_ratio_prev"] < ratio_compresion
    ruptura_alcista = close > ind["donchian_high_prev"]
    entry_raw = (compresion_previa & ruptura_alcista).fillna(False).to_numpy()

    stop_donchian = (close < ind["donchian_low_prev"]).fillna(False).to_numpy()
    expansion_consumida = (ind["vol_ratio"] > 1.5).fillna(False).to_numpy()

    n = len(df)
    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_held = 0

    for i in range(n):
        if not in_position:
            if entry_raw[i]:
                entries[i] = True
                in_position = True
                bars_held = 0
        else:
            bars_held += 1
            if stop_donchian[i] or expansion_consumida[i] or bars_held >= hold_max:
                exits[i] = True
                in_position = False

    entries = pd.Series(entries, index=df.index, name="entries")
    exits = pd.Series(exits, index=df.index, name="exits")
    return entries, exits