import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Reversión del spread ndx / sp500 medida sobre el RATIO DE CIERRES DIARIOS
# (construidos a partir de barras 4h), no sobre un z-score intradía.
#
# df_a = ndx, df_b = sp500
#
#   ratio_t   = log(cierre_diario_ndx_t) - log(cierre_diario_sp500_t)
#   z_t       = (ratio_t - media_movil(n_anchor)) / desv_movil(n_vol)
#
# El z-score calculado con el cierre del día D solo puede usarse a partir de
# la PRIMERA barra 4h del día D+1 (nunca antes: eso sería lookahead, porque
# el cierre de D no se conoce hasta que termina la última barra de D).
# ---------------------------------------------------------------------------

PARAM_SPACE = {
    "n_anchor": (15, 120, "int"),    # ventana (en días) de la media del ratio
    "n_vol": (10, 90, "int"),        # ventana (en días) de la desviación del ratio
    "z_entry": (1.0, 3.0, "float"),  # umbral de entrada en desviaciones
    "z_exit": (0.0, 1.5, "float"),   # banda de salida en desviaciones
    "hold_max": (5, 60, "int"),      # máximo de días naturales en posición
}


def _daily_close_from_4h(df):
    """Cierre de fin de día construido causalmente a partir de barras 4h."""
    day = df.index.normalize()
    return df["close"].groupby(day).last()


def indicators(df_a, df_b, n_anchor, n_vol, z_entry, z_exit, hold_max):
    idx = df_a.index
    day = idx.normalize()

    daily_a = _daily_close_from_4h(df_a)
    daily_b = _daily_close_from_4h(df_b)

    daily = pd.concat({"a": daily_a, "b": daily_b}, axis=1).dropna()

    ratio = np.log(daily["a"]) - np.log(daily["b"])
    mean_d = ratio.rolling(window=n_anchor, min_periods=n_anchor).mean()
    std_d = ratio.rolling(window=n_vol, min_periods=n_vol).std()
    std_d = std_d.replace(0.0, np.nan)
    z_d = (ratio - mean_d) / std_d

    # El valor calculado con el cierre del día D solo está disponible desde
    # el día siguiente (D+1): se desplaza la serie DIARIA un paso, nunca la
    # serie 4h con shift(-n).
    ratio_avail = ratio.shift(1)
    mean_avail = mean_d.shift(1)
    std_avail = std_d.shift(1)
    z_avail = z_d.shift(1)

    # Se proyecta el valor diario disponible sobre cada barra 4h de ese día
    # (permanece constante durante todo el día, tal como se conoció).
    ratio_4h = ratio_avail.reindex(day).to_numpy()
    mean_4h = mean_avail.reindex(day).to_numpy()
    std_4h = std_avail.reindex(day).to_numpy()
    z_4h = z_avail.reindex(day).to_numpy()

    day_series = pd.Series(day, index=idx)
    first_bar_of_day = day_series.ne(day_series.shift(1))
    first_bar_of_day.iloc[0] = True

    out = pd.DataFrame(
        {
            "ratio": ratio_4h,
            "media": mean_4h,
            "desviacion": std_4h,
            "z_score": z_4h,
            "primera_barra_dia": first_bar_of_day.to_numpy(),
        },
        index=idx,
    )
    return out


def generate_signals(df_a, df_b, n_anchor, n_vol, z_entry, z_exit, hold_max):
    ind = indicators(df_a, df_b, n_anchor, n_vol, z_entry, z_exit, hold_max)

    idx = df_a.index
    n = len(idx)

    entries_long = pd.Series(False, index=idx)
    exits_long = pd.Series(False, index=idx)
    entries_short = pd.Series(False, index=idx)
    exits_short = pd.Series(False, index=idx)

    z_vals = ind["z_score"].to_numpy()
    first_bar = ind["primera_barra_dia"].to_numpy()

    position = 0  # 0 = plano, 1 = largo spread (largo ndx / corto sp500), -1 = corto spread
    days_held = 0

    for i in range(n):
        # La señal solo se evalúa en la primera barra del día siguiente al
        # cierre que la materializó: el resto de barras del día se ignoran.
        if not first_bar[i]:
            continue

        zi = z_vals[i]
        if np.isnan(zi):
            continue

        if position == 0:
            if zi <= -z_entry:
                entries_long.iloc[i] = True
                position = 1
                days_held = 0
            elif zi >= z_entry:
                entries_short.iloc[i] = True
                position = -1
                days_held = 0
        else:
            days_held += 1
            if position == 1:
                if zi >= -z_exit or days_held >= hold_max:
                    exits_long.iloc[i] = True
                    position = 0
                    days_held = 0
            elif position == -1:
                if zi <= z_exit or days_held >= hold_max:
                    exits_short.iloc[i] = True
                    position = 0
                    days_held = 0

    return entries_long, exits_long, entries_short, exits_short