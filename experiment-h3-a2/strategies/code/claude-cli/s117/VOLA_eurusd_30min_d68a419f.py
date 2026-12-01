import pandas as pd
import numpy as np

# --- Constantes fijas (no son parámetros libres: no se optimizan) ---
ATR_N = 14            # ventana del ATR en barras de 30min (~7 horas)
HOLGURA_ATR = 0.3      # margen del filtro de tendencia, en unidades de ATR
HOLD_MAX_BARS = 16     # techo de barras en posición (~8h), evita cruzar a la sesión asiática

PARAM_SPACE = {
    "ventana_previa": (4, 20, "int"),     # barras de 30min antes del fixing para medir el desplazamiento
    "umbral_atr": (0.3, 2.5, "float"),    # desplazamiento mínimo (en ATR) para considerar venta forzada
    "tendencia_n": (10, 60, "int"),       # periodo de la media móvil de tendencia
    "objetivo_frac": (0.2, 1.0, "float"), # fracción del desplazamiento que debe recuperarse para salir
    "stop_atr": (0.3, 2.5, "float"),      # distancia del stop, en ATR, bajo el mínimo de la barra del fixing
}


def _atr(high, low, close, n):
    prev_close = close.shift(1)
    tr = pd.concat(
        [
            (high - low),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(n, min_periods=n).mean()


def _fixing_mask(index):
    # Barra que cierra en el fixing de Londres (15:00 UTC en horario de verano,
    # 16:00 UTC en horario de invierno). Se cubren ambas convenciones de etiquetado
    # de barra (inicio o cierre) para no depender de cómo esté indexado el dataset:
    #   - si la barra está etiquetada por su inicio, la que cierra a las 15:00/16:00
    #     empieza a las 14:30/15:30.
    #   - si está etiquetada por su cierre, es directamente 15:00/16:00.
    hour = index.hour
    minute = index.minute
    return (
        ((hour == 14) & (minute == 30))
        | ((hour == 15) & (minute == 0))
        | ((hour == 15) & (minute == 30))
        | ((hour == 16) & (minute == 0))
    )


def indicators(df, ventana_previa, umbral_atr, tendencia_n, objetivo_frac, stop_atr):
    close = df["close"]
    high = df["high"]
    low = df["low"]

    atr = _atr(high, low, close, ATR_N)
    atr_safe = atr.replace(0, np.nan)

    ma = close.rolling(tendencia_n, min_periods=tendencia_n).mean()

    # Desplazamiento del fixing, normalizado por ATR. Solo tiene sentido de
    # interpretación en la barra del fixing, pero se calcula de forma continua
    # para poder auditar que no usa información futura.
    desp = close - close.shift(ventana_previa)
    desp_atr = desp / atr_safe

    trend_margin = (close - ma) / atr_safe

    is_fixing = _fixing_mask(df.index).astype(int)

    out = pd.DataFrame(index=df.index)
    out["atr"] = atr
    out["ma"] = ma
    out["desp_atr"] = desp_atr
    out["trend_margin"] = trend_margin
    out["is_fixing"] = is_fixing
    # umbral_atr, objetivo_frac y stop_atr no transforman ninguna serie adicional
    # aquí (son umbrales aplicados en generate_signals), pero se declaran para
    # cumplir el contrato de firma compartida.
    return out


def generate_signals(df, ventana_previa, umbral_atr, tendencia_n, objetivo_frac, stop_atr):
    ind = indicators(df, ventana_previa, umbral_atr, tendencia_n, objetivo_frac, stop_atr)

    close_vals = df["close"].values
    low_vals = df["low"].values
    atr_vals = ind["atr"].values
    desp_vals = ind["desp_atr"].values
    trend_vals = ind["trend_margin"].values
    fixing_vals = ind["is_fixing"].values.astype(bool)

    n = len(df)
    entries = pd.Series(False, index=df.index)
    exits = pd.Series(False, index=df.index)

    in_position = False
    entry_close = entry_low = entry_atr = entry_desp_abs = 0.0
    bars_held = 0

    for i in range(1, n):
        if not in_position:
            prev = i - 1
            if (
                fixing_vals[prev]
                and not np.isnan(desp_vals[prev])
                and not np.isnan(atr_vals[prev])
                and not np.isnan(trend_vals[prev])
            ):
                # Venta forzada suficientemente grande y no dentro de una
                # tendencia bajista establecida (con holgura fija de contexto).
                if desp_vals[prev] < -umbral_atr and trend_vals[prev] > -HOLGURA_ATR:
                    entries.iloc[i] = True
                    in_position = True
                    entry_close = close_vals[prev]
                    entry_low = low_vals[prev]
                    entry_atr = atr_vals[prev]
                    entry_desp_abs = -desp_vals[prev] * entry_atr
                    bars_held = 0
        else:
            bars_held += 1
            target_price = entry_close + objetivo_frac * entry_desp_abs
            stop_price = entry_low - stop_atr * entry_atr
            c = close_vals[i]

            if c > target_price or c < stop_price or bars_held >= HOLD_MAX_BARS:
                exits.iloc[i] = True
                in_position = False

    return entries, exits