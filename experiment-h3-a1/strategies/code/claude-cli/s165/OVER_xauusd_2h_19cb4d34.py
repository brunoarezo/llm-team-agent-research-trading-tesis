import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (14, 22, "int"),     # hora UTC (umbral) usada para localizar la barra de cierre europeo/COMEX de cada día
    "n_filtro": (2, 6, "int"),           # nº de barras de 2h sobre las que se mide el impulso previo
    "umbral_impulso": (0.5, 3.0, "float"),  # múltiplo del ATR(20) que define un impulso "vertical"
    "hold_bars": (2, 8, "int"),          # nº de barras de 2h que se mantiene la posición nocturna
}


def _atr20(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(window=20, min_periods=20).mean()


def _daily_entry_mask(df, hora_entrada):
    # Selecciona, dentro de cada día, la primera barra cuya hora (UTC) sea
    # >= hora_entrada. Esto evita que el filtro de hora quede "vacío" si la
    # rejilla de barras no cae exactamente en el valor exacto pedido, y hace
    # que mover hora_entrada dentro de todo el rango cambie de forma continua
    # qué barra se usa cada día (14h -> primera barra tras las 14, ...,
    # 22h -> primera barra tras las 22), sin zonas muertas.
    idx = df.index
    day = pd.Series(idx.date, index=idx)
    hour_ge = pd.Series(idx.hour >= hora_entrada, index=idx)
    cum_in_day = hour_ge.groupby(day).cumsum()
    return hour_ge & (cum_in_day == 1)


def indicators(df, hora_entrada, n_filtro, umbral_impulso, hold_bars):
    atr20 = _atr20(df)
    return_n = df["close"].diff(n_filtro)
    impulso_ratio = return_n.abs() / atr20

    out = pd.DataFrame(index=df.index)
    out["hour"] = df.index.hour.astype(float)
    out["atr20"] = atr20
    out["return_n"] = return_n
    out["impulso_ratio"] = impulso_ratio
    out["umbral_impulso"] = float(umbral_impulso)
    out["is_daily_entry_bar"] = _daily_entry_mask(df, hora_entrada).astype(float)
    return out


def generate_signals(df, hora_entrada, n_filtro, umbral_impulso, hold_bars):
    atr20 = _atr20(df)
    return_n = df["close"].diff(n_filtro)

    entry_bar = _daily_entry_mask(df, hora_entrada)

    # Filtro de impulso: no comprar si el movimiento de las últimas n_filtro
    # barras ya superó umbral_impulso veces el ATR(20). Con ATR sin dato
    # (arranque de la serie) el filtro no valida y no se entra.
    impulso_ok = (return_n.abs() <= (umbral_impulso * atr20)).fillna(False)

    entries = (entry_bar & impulso_ok).fillna(False)

    # Salida incondicional por tiempo: hold_bars barras después de la entrada.
    # shift(hold_bars) solo usa información ya conocida (entradas pasadas),
    # nunca datos futuros.
    exits = entries.shift(hold_bars, fill_value=False)

    entries = entries.astype(bool)
    exits = exits.astype(bool)

    return entries, exits