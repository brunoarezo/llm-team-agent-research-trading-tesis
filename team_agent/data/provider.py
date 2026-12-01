"""Entrega el tramo dentro/fuera de muestra del instrumento que pida cada idea.

POR QUÉ EXISTE
    `run_session` recibía **un** split y todas las ideas de la sesión se
    backtesteaban sobre él, dijeran lo que dijeran. Una tesis sobre futuros del
    VIX y otra sobre la curva 2s10s se midieron sobre oro y produjeron Sharpe de
    1,35 y 1,13 que no describían nada (decisions/0036).

    Ahora cada idea declara sus instrumentos y el runner le da los datos que le
    corresponden.

LA CACHÉ NO ES UNA OPTIMIZACIÓN
    Con las ideas en paralelo, varias pueden pedir el mismo instrumento a la
    vez. Sin caché se leería el parquet y se recortaría el split varias veces
    —cientos de MB por instrumento— y, peor, dos ideas del mismo instrumento
    podrían acabar con objetos distintos. La caché garantiza que **el mismo
    instrumento y timeframe devuelven siempre exactamente el mismo split**, que
    es condición para que los resultados no dependan del orden de ejecución.
"""

from __future__ import annotations

import threading

from team_agent.backtesting.walk_forward import Split, split_is_oos
from team_agent.config import splits_congelados as congelados
from team_agent.config.mercado_disponible import TIMEFRAMES, instrumentos_validos
from team_agent.config.settings import DATA_SOURCE, EMBARGO_FRACTION, FECHA_FINAL_LABORATORIO
from team_agent.config.universe import IS_FRACTION
from team_agent.data.market_data import load


class SplitProvider:
    """Carga y parte los datos de un instrumento, una sola vez por combinación."""

    def __init__(self, source: str = DATA_SOURCE, ruta_congelados: Path = congelados.RUTA_POR_DEFECTO):
        self.source = source
        self._ruta_congelados = ruta_congelados
        self._cache: dict[tuple[str, str], Split] = {}
        self._lock = threading.Lock()

    def get(self, symbol: str, timeframe: str) -> Split:
        symbol = symbol.lower()
        if symbol not in instrumentos_validos():
            raise KeyError(
                f"{symbol!r} no está en el universo. Disponibles: "
                f"{sorted(instrumentos_validos())}"
            )
        if timeframe not in TIMEFRAMES:
            raise KeyError(
                f"Timeframe {timeframe!r} no admitido. Usar {list(TIMEFRAMES)}."
            )

        clave = (symbol, timeframe)
        # Doble comprobación: la lectura del parquet dura segundos y no conviene
        # tener el candado tomado mientras tanto, pero sí hay que asegurarse de
        # que dos hilos no la hagan a la vez para la misma combinación.
        with self._lock:
            if clave in self._cache:
                return self._cache[clave]

        df = load(symbol, timeframe, source=self.source)
        split = self._partir_congelado(symbol, timeframe, df)

        with self._lock:
            return self._cache.setdefault(clave, split)

    def _partir_congelado(self, symbol: str, timeframe: str, df) -> Split:
        """Si este instrumento ya se partió antes, recorta al mismo prefijo y parte de nuevo: la
        aritmética sobre el mismo `len` da el mismo Split, aunque `df` haya crecido desde entonces
        (riesgo R1: `splits_congelados`). La primera vez, parte con lo disponible hasta
        `FECHA_FINAL_LABORATORIO` y lo congela (decisions/0185)."""
        hasta = congelados.hasta_congelado(symbol, timeframe, self.source, self._ruta_congelados)
        if hasta is None:
            df = df.loc[:FECHA_FINAL_LABORATORIO]
            split = split_is_oos(df, IS_FRACTION, int(len(df) * EMBARGO_FRACTION))
            congelados.congelar(symbol, timeframe, self.source, split, self._ruta_congelados)
            return split
        recorte = df.loc[:hasta]
        if recorte.empty or recorte.index[-1] != hasta:
            raise ValueError(
                f"{symbol} {timeframe}: la barra congelada {hasta} ya no está donde estaba. "
                "El proveedor revisó el histórico; esto no se puede resolver anexando datos.")
        return split_is_oos(recorte, IS_FRACTION, int(len(recorte) * EMBARGO_FRACTION))

    def cargados(self) -> list[tuple[str, str]]:
        with self._lock:
            return sorted(self._cache)


def instrumento_de(idea, provider: SplitProvider) -> tuple[str, str]:
    """El instrumento y timeframe sobre los que se evaluará esta idea.

    Se toma **el primero** que declara la idea. Evaluarla sobre todos sus
    instrumentos multiplicaría los backtests y, sobre todo, sería una forma de
    sesgo de selección: probar la misma idea en diez activos y quedarse con
    donde mejor salga es exactamente lo que el Deflated Sharpe penaliza
    (decisions/0018). Si la idea merece probarse en otro activo, que la proponga
    otra vez el Researcher y cuente como otra idea.
    """
    return idea.instruments[0].lower(), idea.timeframe


def es_par(idea) -> bool:
    """Si la idea declara dos o más instrumentos, se evalúa como par."""
    return len(idea.instruments) >= 2


def par_de(idea, provider: SplitProvider):
    """Los dos instrumentos de un par y sus datos **alineados**.

    Se toman los dos primeros declarados. Igual que con un instrumento suelto,
    no se busca entre los declarados el que mejor funcione: eso sería sesgo de
    selección, y con 35 instrumentos hay 595 pares posibles (decisions/0043; eran 171 con 19:
    la búsqueda de pares creció 3,5×).

    ALINEAR NO ES OPCIONAL
        Dos instrumentos tienen sesiones distintas y no comparten todas las
        barras — entre el 91% y el 100% según el par, medido sobre los 19
        instrumentos del núcleo. Entre clases con calendarios distintos
        (acción×crypto, ≈27%) o con fechas de inicio distintas el solape es
        mucho menor. Sin intersectar los
        índices, una serie tendría barras que la otra no, y el spread quedaría
        calculado contra el precio de otro momento.

        Se intersecta **dentro de cada tramo por separado**, no sobre el
        histórico entero: hacerlo antes de partir dejaría que la disponibilidad
        de barras del tramo de evaluación decidiera qué barras ve el de ajuste.
    """
    a, b = (s.lower() for s in idea.instruments[:2])
    tf = idea.timeframe
    sa, sb = provider.get(a, tf), provider.get(b, tf)

    def _alinea(x, y):
        comun = x.index.intersection(y.index)
        return x.loc[comun], y.loc[comun]

    dentro_a, dentro_b = _alinea(sa.in_sample, sb.in_sample)
    fuera_a, fuera_b = _alinea(sa.out_of_sample, sb.out_of_sample)
    return (a, b, tf), (dentro_a, dentro_b), (fuera_a, fuera_b)
