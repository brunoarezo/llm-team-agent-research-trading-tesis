"""[8] Portfolio Creator — HRP sobre las estrategias aprobadas.

Fuente: bibliografía/diagrama-y-especificaciones-team-agent.md, sección 4.[8].

NO ES UN ROL DE MODELO
    Como el Optimizer, es determinista: mismas estrategias, mismos pesos, en
    los cuatro equipos. Lo que la tesis compara es qué estrategias produce cada
    equipo, no cómo las pondera — si el reparto variara por modelo, la
    diferencia medida mezclaría generación con asignación.

POR QUÉ ESTÁ IMPLEMENTADO AQUÍ Y NO SE USA PyPortfolioOpt
    Era la intención, para no reimplementar matemática ya probada. Pero
    `HRPOpt` de PyPortfolioOpt 1.6 usa `scipy.cluster.hierarchy._LINKAGE_METHODS`,
    un atributo privado que scipy ya no expone, y revienta con la versión que
    el resto del proyecto necesita.

    El algoritmo son cuarenta líneas y está publicado. Reimplementarlo cuesta
    menos que atar todo el proyecto a una versión vieja de scipy, y deja el
    reparto auditable sin salir del repo.

POR QUÉ HRP Y NO MARKOWITZ
    La optimización media-varianza necesita invertir la matriz de covarianzas,
    y con pocas estrategias y series cortas esa inversión es inestable: cambios
    minúsculos en la correlación estimada mueven los pesos de cero a todo.

    Hierarchical Risk Parity (López de Prado, 2016) agrupa las estrategias por
    correlación en un dendrograma y reparte el riesgo por ramas, sin invertir
    nada. Es lo que corresponde aquí: con once estrategias donde tres son NDX
    2h y tres son oro, la estructura de grupos es justamente lo que hay que
    respetar.

HRP REPARTE POR VARIANZA, Y AQUÍ POCA VARIANZA SIGNIFICA "CASI NUNCA OPERA"
    HRP está pensado para activos que están siempre invertidos, donde menos
    varianza es menos riesgo. Aplicado a estrategias con exposiciones muy
    distintas, mide otra cosa: una que está en mercado el 2% del tiempo tiene
    varianza mínima **por estar en caja**, no por ser más segura.

    Medido sobre las once aprobadas, el reparto crudo daba:

        peso vs volatilidad      -0,99
        peso vs tiempo en mercado -0,64
        peso vs Sharpe           -0,05      <- ninguna relación con la calidad

    El 51% se lo llevaba la que opera el 2% del tiempo. Por eso cada serie se
    escala a una **volatilidad objetivo** antes de repartir: así HRP asigna por
    estructura de correlación, que es lo que sabe hacer, y no por quién opera
    menos (decisions/0069).

    Lo que esto implica y hay que declarar: escalar una estrategia poco activa
    hasta la volatilidad mediana equivale a apalancarla —hasta unas 4 veces en
    el caso extremo—. Los pesos describen **cómo repartir el presupuesto de
    riesgo**; si ese apalancamiento se toma o no, y a qué coste de financiación,
    es una decisión de ejecución que este backtest no modela.

LA MATRIZ DE RETORNOS ES DONDE ESTO SE ROMPE EN SILENCIO
    Cada estrategia opera en días distintos. Si se construye la matriz con un
    `dropna`, solo sobreviven las fechas en que **todas** operaron a la vez, y
    dos estrategias que nunca coinciden aparecen como no correlacionadas por no
    haberse cruzado nunca. El HRP las metería en ramas distintas y les daría
    peso alto a las dos.

    Por eso: calendario común = unión de todas las fechas observadas, y **los
    días sin operar valen 0.0**, que es lo que de verdad rindió la estrategia
    ese día — no un dato ausente.

QUÉ ENTRA EN EL REPARTO
    Todo el universo aprobado, activas y dormantes. Una estrategia dormante
    sigue siendo parte de lo que el equipo encontró; excluirla haría que el
    reparto dependiera de un estado operativo en vez de la evidencia.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

# Piso de observaciones para que una correlación signifique algo. Con menos, el
# dendrograma agrupa por ruido.
MIN_OBSERVACIONES = 30


@dataclass(frozen=True)
class PortfolioCreatorOutput:
    """El reparto y lo que rinde el conjunto."""

    pesos: dict[str, float]
    retornos: pd.Series
    sharpe: float
    max_drawdown: float
    correlacion_media: float
    n_estrategias: int
    # Estrategias dejadas fuera y por qué: sin ellas el reparto parecería
    # completo cuando no lo es.
    excluidas: dict[str, str] = field(default_factory=dict)
    # Cuánto se escaló cada estrategia para igualar volatilidades. Un valor
    # mayor que 1 es apalancamiento, y su coste no está modelado.
    escalas: dict[str, float] = field(default_factory=dict)

    @property
    def apalancamiento_maximo(self) -> float:
        return max(self.escalas.values(), default=1.0)

    @property
    def concentracion(self) -> float:
        """Índice de Herfindahl: 1/n si el reparto es plano, 1 si es una sola."""
        return float(sum(p * p for p in self.pesos.values())) if self.pesos else 0.0


def matriz_de_retornos(series: dict[str, pd.Series]) -> pd.DataFrame:
    """Alinea las series sobre el calendario común, con 0.0 donde no se operó.

    El 0.0 no es un relleno de conveniencia: es lo que rindió una estrategia el
    día que no tuvo posición. Tratarlo como ausente y descartar la fila borra
    justamente los días que distinguen a una estrategia de otra.
    """
    if not series:
        return pd.DataFrame()
    marco = pd.DataFrame(series)
    return marco.reindex(marco.index.union([])).fillna(0.0).sort_index()


def _orden_cuasidiagonal(enlace: np.ndarray, n: int) -> list[int]:
    """Ordena las hojas siguiendo el dendrograma.

    Deja juntas las estrategias que el agrupamiento considera parecidas, que es
    lo que permite después partir la lista en dos mitades con sentido.
    """
    from scipy.cluster.hierarchy import leaves_list

    return [int(i) for i in leaves_list(enlace)]


def _varianza_de_grupo(cov: np.ndarray, idx: list[int]) -> float:
    """Varianza del grupo si se repartiera por inverso de la varianza."""
    sub = cov[np.ix_(idx, idx)]
    inv = 1.0 / np.diag(sub)
    w = inv / inv.sum()
    return float(w @ sub @ w)


def _biseccion_recursiva(cov: np.ndarray, orden: list[int]) -> np.ndarray:
    """Reparte el riesgo bajando por el árbol, sin invertir la covarianza.

    En cada corte, el peso de cada mitad es inversamente proporcional a su
    varianza de grupo: la rama más volátil recibe menos.
    """
    pesos = np.ones(len(cov))
    grupos = [orden]
    while grupos:
        grupos = [g[i:j] for g in grupos
                  for i, j in ((0, len(g) // 2), (len(g) // 2, len(g)))
                  if len(g) > 1]
        for k in range(0, len(grupos), 2):
            izq, der = grupos[k], grupos[k + 1]
            v_izq, v_der = _varianza_de_grupo(cov, izq), _varianza_de_grupo(cov, der)
            alfa = 1.0 - v_izq / (v_izq + v_der) if (v_izq + v_der) > 0 else 0.5
            pesos[izq] *= alfa
            pesos[der] *= 1.0 - alfa
    return pesos


def hrp(marco: pd.DataFrame) -> dict[str, float]:
    """Hierarchical Risk Parity (López de Prado, 2016).

    Tres pasos: la correlación se vuelve una distancia, se agrupa en un
    dendrograma, y el riesgo se reparte bajando por él. En ningún momento se
    invierte la matriz de covarianzas, que es lo que hace inestable a
    Markowitz con series cortas.
    """
    from scipy.cluster.hierarchy import linkage
    from scipy.spatial.distance import squareform

    corr = marco.corr().to_numpy()
    corr = np.nan_to_num(corr, nan=0.0)
    np.fill_diagonal(corr, 1.0)
    # Distancia de correlación: 0 si se mueven igual, 1 si son opuestas.
    dist = np.sqrt(np.clip(0.5 * (1.0 - corr), 0.0, None))
    np.fill_diagonal(dist, 0.0)

    enlace = linkage(squareform(dist, checks=False), method="single")
    orden = _orden_cuasidiagonal(enlace, len(corr))
    pesos = _biseccion_recursiva(marco.cov().to_numpy(), orden)
    pesos = pesos / pesos.sum()
    return {col: float(p) for col, p in zip(marco.columns, pesos)}


def _metricas(retornos: pd.Series, periodos_por_ano: float) -> tuple[float, float]:
    sd = float(retornos.std())
    sharpe = (float(retornos.mean()) / sd * np.sqrt(periodos_por_ano)) if sd > 1e-12 else 0.0
    equity = (1 + retornos).cumprod()
    dd = float((equity / equity.cummax() - 1).min())
    return sharpe, dd


def escalar_a_volatilidad_comun(marco: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    """Lleva cada estrategia a la volatilidad mediana del grupo.

    Sin esto, HRP reparte por quién opera menos en vez de por estructura de
    correlación (decisions/0069). La mediana y no la media: una sola estrategia
    muy volátil arrastraría el objetivo y apalancaría a todas las demás.
    """
    vol = marco.std()
    objetivo = float(vol.median())
    escala = (objetivo / vol).replace([np.inf, -np.inf], 1.0).fillna(1.0)
    return marco * escala, {c: float(escala[c]) for c in marco.columns}


def run_portfolio_creator(
    series: dict[str, pd.Series],
    periodos_por_ano: float = 365 * 24,
    volatilidad_comun: bool = True,
) -> PortfolioCreatorOutput:
    """Reparte el capital entre las estrategias aprobadas con HRP.

    `series` son los retornos por barra de cada estrategia, ya en el tramo que
    se quiera analizar. Se excluyen las que no tengan suficientes
    observaciones o cuya varianza sea nula: no aportan correlación y romperían
    el dendrograma.
    """
    excluidas: dict[str, str] = {}
    usables: dict[str, pd.Series] = {}
    for sid, s in series.items():
        limpia = s.dropna()
        if len(limpia) < MIN_OBSERVACIONES:
            excluidas[sid] = f"solo {len(limpia)} observaciones, se piden {MIN_OBSERVACIONES}"
        elif float(limpia.std()) < 1e-12:
            excluidas[sid] = "retornos constantes: no aporta correlación"
        else:
            usables[sid] = limpia

    if not usables:
        return PortfolioCreatorOutput(
            pesos={}, retornos=pd.Series(dtype=float), sharpe=0.0, max_drawdown=0.0,
            correlacion_media=float("nan"), n_estrategias=0, excluidas=excluidas)

    marco = matriz_de_retornos(usables)

    escalas: dict[str, float] = {c: 1.0 for c in marco.columns}
    if volatilidad_comun and len(usables) > 1:
        marco, escalas = escalar_a_volatilidad_comun(marco)

    if len(usables) == 1:
        # HRP necesita al menos dos ramas que agrupar.
        sid = next(iter(usables))
        pesos = {sid: 1.0}
        cartera = marco[sid]
        corr = float("nan")
    else:
        pesos = hrp(marco)
        cartera = (marco * pd.Series(pesos)).sum(axis=1)
        c = marco.corr().to_numpy()
        corr = float(np.nanmean(c[np.triu_indices_from(c, k=1)]))

    sharpe, dd = _metricas(cartera, periodos_por_ano)
    return PortfolioCreatorOutput(
        pesos={k: float(v) for k, v in pesos.items()}, retornos=cartera,
        sharpe=sharpe, max_drawdown=dd, correlacion_media=corr,
        n_estrategias=len(usables), excluidas=excluidas, escalas=escalas)
