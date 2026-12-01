import pandas as pd
import numpy as np

PARAM_SPACE = {
    "n_dias": (5, 40, "int"),
    "umbral_act": (1.2, 5.0, "float"),
    "k_sigma": (1.0, 4.0, "float"),
    "hold_max": (4, 40, "int"),
    "f_stop": (0.1, 1.0, "float"),
}

# Ventana fija (no libre) de barras para estimar la volatilidad de retornos.
# No es un parámetro optimizable: es un detalle de implementación del filtro (b).
_N_VOL = 20


def indicators(df, n_dias, umbral_act, k_sigma, hold_max, f_stop):
    close = df["close"]
    high = df["high"]
    low = df["low"]
    volume = df["volume"]

    # --- actividad de tics normalizada por hora del día ---
    # Para cada barra, comparamos su volumen con la mediana histórica del
    # volumen en esa MISMA hora del día durante las n_dias sesiones previas.
    # shift(1) antes del rolling asegura que la propia barra actual nunca
    # entra en su propia línea base (sin fuga de información futura).
    time_key = df.index.time
    vol_df = pd.DataFrame({"vol": volume.values, "tk": time_key}, index=df.index)
    min_periods_vol = max(3, n_dias // 3)
    baseline_vol = vol_df.groupby("tk")["vol"].transform(
        lambda s: s.shift(1).rolling(window=n_dias, min_periods=min_periods_vol).median()
    )
    baseline_vol = baseline_vol.replace(0, np.nan)
    act = volume / baseline_vol

    # --- retorno de la barra (cierre vs cierre anterior) y su magnitud típica ---
    ret = close.pct_change()
    min_periods_sigma = max(5, _N_VOL // 2)
    # sigma se calcula excluyendo la barra actual (shift(1) antes del rolling)
    # para que el umbral de "movimiento extremo" no dependa de la propia barra
    # que estamos evaluando.
    sigma = ret.shift(1).rolling(window=_N_VOL, min_periods=min_periods_sigma).std()

    # --- posición del cierre dentro del rango high-low de la propia barra ---
    rng = (high - low).replace(0, np.nan)
    pos_in_range = (close - low) / rng

    out = pd.DataFrame(index=df.index)
    out["act"] = act
    out["ret"] = ret
    out["sigma"] = sigma
    out["pos_in_range"] = pos_in_range
    out["umbral_dinamico"] = k_sigma * sigma
    return out


def generate_signals(df, n_dias, umbral_act, k_sigma, hold_max, f_stop):
    ind = indicators(df, n_dias, umbral_act, k_sigma, hold_max, f_stop)

    act = ind["act"]
    ret = ind["ret"]
    sigma = ind["sigma"]
    pos_in_range = ind["pos_in_range"]

    # (a) pico de actividad de tics respecto al patrón horario habitual
    cond_a = act > umbral_act
    # (b) retorno de la barra negativo y de magnitud extrema (vs volatilidad reciente,
    #     estimada SIN la propia barra para no contaminar el umbral)
    cond_b = (ret < 0) & (ret.abs() > (k_sigma * sigma))
    # (c) el cierre de la propia barra ya recuperó: quedó en el tercio superior
    #     de su rango high-low (no hay dependencia con el retorno barra-a-barra,
    #     por lo que (b) y (c) pueden coexistir sin contradicción)
    cond_c = pos_in_range >= (2.0 / 3.0)

    entry_signal = (cond_a & cond_b & cond_c).fillna(False)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    high = df["high"].to_numpy()
    low = df["low"].to_numpy()
    close = df["close"].to_numpy()
    entry_sig_arr = entry_signal.to_numpy()

    in_position = False
    entry_high = np.nan
    stop_level = np.nan
    bars_held = 0

    for i in range(n):
        if in_position:
            bars_held += 1
            exit_now = (
                close[i] > entry_high
                or close[i] < stop_level
                or bars_held >= hold_max
            )
            if exit_now:
                exits.iloc[i] = True
                in_position = False
        else:
            if entry_sig_arr[i]:
                entries.iloc[i] = True
                in_position = True
                bars_held = 0
                entry_high = high[i]
                entry_low = low[i]
                entry_range = entry_high - entry_low
                stop_level = entry_low - f_stop * entry_range

    return entries, exits