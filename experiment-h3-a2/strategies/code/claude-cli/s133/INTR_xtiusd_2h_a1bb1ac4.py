import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Patrón de hora del día en XTIUSD 2h: compra de la ventana de arranque
# europeo antes de la apertura física americana.
#
# Tesis: refinerías europeas y gestores de inventario físico cubren su
# posición de barril durante la mañana europea, antes de que abra el mercado
# físico americano. Eso genera flujo de compra recurrente en un tramo horario
# fijo (no una "prima horaria" genérica). Se filtra si el tramo asiático
# previo ya se desplomó (no se compra encima de una caída fuerte).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "hora_entrada": (2, 14, "int"),      # hora del servidor donde arranca la ventana de entrada
    "ventana_barras": (1, 4, "int"),     # ancho de la ventana de entrada, en barras de 2h
    "asia_lb": (1, 6, "int"),            # barras previas (tramo asiático) usadas para medir el desplome
    "umbral_asia": (0.5, 3.0, "float"),  # umbral de caída asiática permitida, en múltiplos de ATR%
    "hold_bars": (1, 6, "int"),          # barras que se mantiene la posición tras la entrada
}

_ATR_N = 14  # periodo fijo de ATR (constante interna, no es parámetro libre)


def indicators(df, hora_entrada, ventana_barras, asia_lb, umbral_asia, hold_bars):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    prev_close = close.shift(1)

    # --- Volatilidad (ATR), conocida al abrir la barra actual -------------
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr_raw = tr.rolling(_ATR_N, min_periods=_ATR_N).mean()
    # shift(1): al abrirse la barra t solo conocemos el ATR calculado con
    # barras cerradas hasta t-1.
    atr = atr_raw.shift(1)
    atr_pct = atr / close.shift(1)

    # --- Retorno del tramo asiático previo, ya cerrado ---------------------
    log_ret = np.log(close / close.shift(1))
    asia_ret_raw = log_ret.rolling(asia_lb, min_periods=asia_lb).sum()
    # shift(1): al abrirse la barra t, el tramo asiático relevante es el que
    # terminó en el cierre de t-1.
    asia_ret = asia_ret_raw.shift(1)
    asia_ret_atr = asia_ret / atr_pct.replace(0, np.nan)

    # --- Calendario (conocido de antemano, no hay look-ahead) --------------
    hour = pd.Series(df.index.hour, index=df.index)
    is_weekday = pd.Series((df.index.weekday < 5).astype(int), index=df.index)
    window_span_hours = ventana_barras * 2
    in_window = pd.Series(
        (((df.index.hour - hora_entrada) % 24) < window_span_hours).astype(int),
        index=df.index,
    )

    out = pd.DataFrame(
        {
            "atr": atr,
            "atr_pct": atr_pct,
            "asia_ret": asia_ret,
            "asia_ret_atr": asia_ret_atr,
            "hour": hour,
            "is_weekday": is_weekday,
            "in_window": in_window,
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, ventana_barras, asia_lb, umbral_asia, hold_bars):
    ind = indicators(df, hora_entrada, ventana_barras, asia_lb, umbral_asia, hold_bars)

    valid = ind["asia_ret_atr"].notna()
    asia_ok = valid & (ind["asia_ret_atr"] > -umbral_asia)
    candidate = (
        ind["in_window"].astype(bool)
        & ind["is_weekday"].astype(bool)
        & asia_ok
    ).fillna(False).to_numpy()

    close = df["close"].to_numpy()
    low = df["low"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_position = False
    bars_since_entry = 0
    entry_low = np.nan

    for i in range(n):
        if in_position:
            bars_since_entry += 1
            # Stop estructural: el cierre perfora el mínimo de la barra de entrada
            if close[i] < entry_low:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                entry_low = np.nan
                continue
            # Salida por tiempo: se cumplen hold_bars barras desde la entrada
            if bars_since_entry >= hold_bars:
                exits[i] = True
                in_position = False
                bars_since_entry = 0
                entry_low = np.nan
                continue
        else:
            if candidate[i]:
                entries[i] = True
                in_position = True
                bars_since_entry = 0
                entry_low = low[i]

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits