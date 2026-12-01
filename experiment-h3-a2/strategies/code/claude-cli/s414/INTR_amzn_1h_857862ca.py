import numpy as np
import pandas as pd

PARAM_SPACE = {
    "umbral_gap": (0.1, 1.0, "float"),
    "vent_rango": (10, 80, "int"),
    "umbral_vol": (0.5, 2.5, "float"),
    "hold_bars": (1, 6, "int"),
}


def indicators(df, umbral_gap, vent_rango, umbral_vol, hold_bars):
    # Agrupador por día de sesión (fecha calendario de cada barra 1h)
    dates = pd.Series(df.index.date, index=df.index)
    grp = df.groupby(dates)

    # Posición de la barra dentro del día (0 = primera barra de la sesión)
    bar_num = grp.cumcount()

    # Agregados a nivel diario, construidos solo con info ya cerrada
    daily = pd.DataFrame({
        "open": grp["open"].first(),
        "high": grp["high"].max(),
        "low": grp["low"].min(),
        "close": grp["close"].last(),
        "first_bar_close": grp["close"].first(),
        "first_bar_vol": grp["volume"].first(),
    })

    daily["range"] = daily["high"] - daily["low"]
    daily["prev_close"] = daily["close"].shift(1)

    min_p = max(5, vent_rango // 2)
    # Rango medio diario de los vent_rango días PREVIOS (shift(1) excluye el día actual)
    daily["avg_range"] = daily["range"].shift(1).rolling(vent_rango, min_periods=min_p).mean()
    # Mediana de volumen de primera barra en los vent_rango días PREVIOS
    daily["med_vol"] = daily["first_bar_vol"].shift(1).rolling(vent_rango, min_periods=min_p).median()

    # Tamaño del hueco bajista de apertura (positivo si abrió por debajo del cierre previo)
    daily["gap_down_size"] = daily["prev_close"] - daily["open"]
    daily["gap_ratio"] = daily["gap_down_size"] / daily["avg_range"]
    # Ratio de volumen de la primera barra vs su mediana histórica
    daily["vol_ratio"] = daily["first_bar_vol"] / daily["med_vol"]
    # Cuánto se recuperó/amplió el hueco durante la primera barra (>=0 => no amplió)
    daily["first_bar_hold"] = daily["first_bar_close"] - daily["open"]

    # Se propagan los valores diarios a todas las barras intradía de ese día (sin look-ahead:
    # son valores fijados por la propia primera barra del día, ya cerrada en ese instante)
    out = pd.DataFrame(index=df.index)
    out["gap_ratio"] = dates.map(daily["gap_ratio"]).values
    out["vol_ratio"] = dates.map(daily["vol_ratio"]).values
    out["first_bar_hold"] = dates.map(daily["first_bar_hold"]).values
    out["bar_num"] = bar_num.values
    return out


def generate_signals(df, umbral_gap, vent_rango, umbral_vol, hold_bars):
    ind = indicators(df, umbral_gap, vent_rango, umbral_vol, hold_bars)
    dates = pd.Series(df.index.date, index=df.index)
    n_bars_day = df.groupby(dates)["close"].transform("count")

    is_first_bar = ind["bar_num"] == 0
    cond_a = ind["gap_ratio"] > umbral_gap          # hueco bajista relevante vs rango medio
    cond_b = ind["first_bar_hold"] >= 0              # la primera hora no amplió el hueco
    cond_c = ind["vol_ratio"] > umbral_vol           # volumen de absorción elevado

    valid = ind["gap_ratio"].notna() & ind["vol_ratio"].notna()
    entry_signal = (is_first_bar & cond_a & cond_b & cond_c & valid).fillna(False)

    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)
    entries[entry_signal] = True

    n = len(df)
    bar_num_arr = ind["bar_num"].to_numpy()
    n_bars_arr = n_bars_day.to_numpy()
    entry_positions = np.where(entries.to_numpy())[0]

    for pos in entry_positions:
        # barras restantes en la sesión desde la barra de entrada (la primera, bar_num=0)
        last_offset = int(n_bars_arr[pos] - 1 - bar_num_arr[pos])
        exit_offset = min(int(hold_bars), last_offset)
        exit_pos = pos + exit_offset
        if exit_pos < n:
            exits.iloc[exit_pos] = True

    return entries, exits