import pandas as pd
import numpy as np

PARAM_SPACE = {
    "hora_entrada": (4, 14, "int"),      # hora UTC/local de la barra de entrada
    "ma_dias": (5, 30, "int"),           # dias para la media movil del cierre diario
    "rango_max": (1.0, 3.0, "float"),    # multiplicador maximo sobre el rango medio de 20 sesiones
    "hold_bars": (12, 30, "int"),        # barras (horas) que se mantiene la posicion
    "dia_centro": (1, 3, "int"),         # 1=Mar/Mie, 2=Mie/Jue, 3=Jue/Vie (dayofweek: Lun=0)
}


def _daily_context(df, ma_dias):
    """Construye, a partir de barras de 1h, series diarias desplazadas (solo
    informacion ya cerrada) y las proyecta de vuelta sobre el indice horario."""
    daily = df.resample("1D").agg(
        open=("open", "first"),
        high=("high", "max"),
        low=("low", "min"),
        close=("close", "last"),
    )
    daily = daily.dropna(subset=["close"])

    # Todo lo que sigue esta "shifteado" un dia: en el dia D solo puede verse
    # informacion de dias <= D-1.
    prev_close = daily["close"].shift(1)
    prev_range = (daily["high"] - daily["low"]).shift(1)
    ma_prev_close = prev_close.rolling(ma_dias, min_periods=ma_dias).mean()
    avg_range_20 = prev_range.rolling(20, min_periods=20).mean()

    out = pd.DataFrame(
        {
            "prev_close": prev_close,
            "ma_prev_close": ma_prev_close,
            "prev_range": prev_range,
            "avg_range_20": avg_range_20,
        },
        index=daily.index,
    )

    # Proyectar al indice horario: cada barra del dia D recibe los valores
    # calculados con informacion de D-1 hacia atras (sin mirar el futuro).
    out_h = out.reindex(df.index, method="ffill")
    return out_h


def indicators(df, hora_entrada, ma_dias, rango_max, hold_bars, dia_centro):
    ctx = _daily_context(df, ma_dias)

    low3 = df["low"].shift(1).rolling(3, min_periods=3).min()

    dow = pd.Series(df.index.dayofweek, index=df.index)
    hour = pd.Series(df.index.hour, index=df.index)

    dias_entrada = {dia_centro, dia_centro + 1}  # dos dias consecutivos de mitad de semana

    cond_dia = dow.isin(dias_entrada)
    cond_hora = hour == hora_entrada
    cond_debilidad = ctx["prev_close"] < ctx["ma_prev_close"]
    cond_rango = ctx["prev_range"] <= rango_max * ctx["avg_range_20"]

    entry_cond = cond_dia & cond_hora & cond_debilidad & cond_rango

    out = pd.DataFrame(
        {
            "dayofweek": dow,
            "hour": hour,
            "prev_close": ctx["prev_close"],
            "ma_prev_close": ctx["ma_prev_close"],
            "prev_range": ctx["prev_range"],
            "avg_range_20": ctx["avg_range_20"],
            "low3": low3,
            "entry_cond": entry_cond.astype(float),
        },
        index=df.index,
    )
    return out


def generate_signals(df, hora_entrada, ma_dias, rango_max, hold_bars, dia_centro):
    ind = indicators(df, hora_entrada, ma_dias, rango_max, hold_bars, dia_centro)

    entry_cond = ind["entry_cond"].astype(bool).fillna(False).to_numpy()
    low3 = ind["low3"].to_numpy()
    close = df["close"].to_numpy()
    n = len(df)

    entries = np.zeros(n, dtype=bool)
    exits = np.zeros(n, dtype=bool)

    in_pos = False
    entry_idx = -1
    stop_level = np.nan

    for i in range(n):
        if not in_pos:
            if entry_cond[i] and not np.isnan(low3[i]):
                entries[i] = True
                in_pos = True
                entry_idx = i
                stop_level = low3[i]
            continue

        bars_held = i - entry_idx
        hit_stop = close[i] < stop_level
        hit_time = bars_held >= hold_bars

        if hit_stop or hit_time:
            exits[i] = True
            in_pos = False
            entry_idx = -1
            stop_level = np.nan

    entries = pd.Series(entries, index=df.index)
    exits = pd.Series(exits, index=df.index)
    return entries, exits