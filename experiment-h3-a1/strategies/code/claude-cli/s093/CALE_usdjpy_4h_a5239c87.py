import pandas as pd
import numpy as np

PARAM_SPACE = {
    "umbral_ret": (-0.0040, -0.0003, "float"),
    "ma_n": (10, 60, "int"),
    "hold_bars": (4, 12, "int"),
    "tp_atr": (0.5, 4.0, "float"),
    "atr_n": (5, 30, "int"),
}


def indicators(df, umbral_ret, ma_n, hold_bars, tp_atr, atr_n):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    # Día de la semana de CADA barra: es un dato conocido desde el instante
    # en que la barra se abre (proviene de su propio timestamp), no requiere
    # esperar a que la barra cierre ni mirar barras futuras.
    weekday = pd.Series(df.index.weekday, index=df.index)
    prev_weekday = weekday.shift(1)  # shift positivo = dato del pasado

    # thu_end_marker[t] es True cuando la barra t es la PRIMERA barra del
    # viernes (weekday[t]==4) y la barra anterior (t-1) fue jueves. En ese
    # instante t ya sabemos, retrospectivamente, que t-1 fue el cierre del
    # jueves: es información pasada, no futura.
    thu_end_marker = (weekday == 4) & (prev_weekday == 3)

    # fri_end_marker[t] es True cuando la barra t ya no es viernes
    # (weekday[t]!=4) y la anterior sí lo era: t-1 fue el cierre del viernes.
    # Se dispara en la primera barra de la semana siguiente.
    fri_end_marker = (weekday != 4) & (prev_weekday == 4)

    # close.shift(1) en la barra t es el cierre de t-1: siempre pasado.
    # .where(marker) deja el valor solo donde ocurre la marca, y .ffill()
    # propaga ese valor ya conocido hacia las barras futuras (nunca hacia
    # atrás), así queda disponible de forma continua sin usar nada del futuro.
    thu_last_close = close.shift(1).where(thu_end_marker).ffill()
    fri_last_close = close.shift(1).where(fri_end_marker).ffill()

    fri_return = (fri_last_close - thu_last_close) / thu_last_close

    # Media móvil "hasta el cierre del viernes": rolling().mean() en t usa
    # datos [t-ma_n+1, t]; el shift(1) posterior hace que en la posición t
    # obtengamos la media que terminó en t-1, es decir, sin incluir el
    # cierre de la barra actual. Evaluada en fri_end_marker (lunes) coincide
    # exactamente con "la media móvil hasta el cierre del viernes".
    ma_fri = close.rolling(ma_n, min_periods=ma_n).mean().shift(1)

    # True Range clásico y ATR, ambos desplazados un periodo (shift(1)) para
    # que, evaluados en la barra de entrada, reflejen únicamente rango de
    # barras ya cerradas antes de esa entrada (nunca la barra en curso).
    tr = pd.concat(
        [
            (high - low),
            (high - close.shift(1)).abs(),
            (low - close.shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.rolling(atr_n, min_periods=atr_n).mean().shift(1)

    out = pd.DataFrame(index=df.index)
    out["weekday"] = weekday
    out["fri_end_marker"] = fri_end_marker.astype(float)
    out["thu_last_close"] = thu_last_close
    out["fri_last_close"] = fri_last_close
    out["fri_return"] = fri_return
    out["ma_fri"] = ma_fri
    out["atr"] = atr
    return out


def generate_signals(df, umbral_ret, ma_n, hold_bars, tp_atr, atr_n):
    ind = indicators(df, umbral_ret, ma_n, hold_bars, tp_atr, atr_n)

    open_ = df["open"]
    high = df["high"]
    n = len(df)

    fri_end_marker = ind["fri_end_marker"].astype(bool)
    fri_return = ind["fri_return"]
    fri_last_close = ind["fri_last_close"]
    ma_fri = ind["ma_fri"]
    atr = ind["atr"]

    weak_friday = fri_return < umbral_ret
    below_ma = fri_last_close < ma_fri

    # Toda la condición de entrada se evalúa en la barra t usando solo
    # valores construidos a partir de cierres <= t-1 (ver indicators):
    # ningún término mira hacia adelante.
    entry_condition = fri_end_marker & weak_friday & below_ma & atr.notna()

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    entry_positions = np.flatnonzero(entry_condition.to_numpy())

    for pos in entry_positions:
        entries.iloc[pos] = True
        entry_price = open_.iloc[pos]
        entry_atr = atr.iloc[pos]

        target = entry_price + tp_atr * entry_atr
        max_pos = min(pos + hold_bars, n - 1)

        # La salida SÍ puede depender de barras posteriores a la entrada:
        # eso es inherente a cualquier stop/target y no es "usar datos
        # futuros" en la barra de entrada (esa decisión ya quedó fijada
        # arriba usando solo información pasada). Aquí simplemente se
        # recorre hacia adelante, barra a barra, tal como ocurriría en vivo.
        exit_pos = max_pos
        for j in range(pos + 1, max_pos + 1):
            if high.iloc[j] >= target:
                exit_pos = j
                break

        exits.iloc[exit_pos] = True

    return entries, exits