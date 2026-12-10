"""Elo, Poisson e xG logístico escritos do zero, só com a biblioteca padrão.

Cada modelo devolve probabilidades, e as métricas no fim do arquivo medem
o quanto essas probabilidades acertam: log loss, Brier e RPS.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date

# Resultado de uma partida do ponto de vista do mandante.
CASA, EMPATE, FORA = 0, 1, 2


@dataclass(frozen=True)
class Partida:
    data: date
    mandante: str
    visitante: str
    gols_m: int
    gols_v: int
    temporada: str = ""

    @property
    def resultado(self) -> int:
        if self.gols_m > self.gols_v:
            return CASA
        if self.gols_m == self.gols_v:
            return EMPATE
        return FORA


# --------------------------------------------------------------------------
# Elo
# --------------------------------------------------------------------------

@dataclass
class Elo:
    """Rating Elo com vantagem de mando e empate de taxa fixa.

    k: quanto um jogo mexe no rating.
    mando: pontos de Elo somados ao mandante no cálculo da expectativa.
    taxa_empate: probabilidade de empate usada para abrir a expectativa
        em três resultados (vitória, empate, derrota).
    """

    k: float = 20.0
    mando: float = 60.0
    inicial: float = 1500.0
    taxa_empate: float = 0.25
    ratings: dict = field(default_factory=dict)

    def rating(self, time: str) -> float:
        return self.ratings.setdefault(time, self.inicial)

    def expectativa(self, mandante: str, visitante: str) -> float:
        """Pontuação esperada do mandante (vitória = 1, empate = 0,5)."""
        dif = self.rating(mandante) + self.mando - self.rating(visitante)
        return 1.0 / (1.0 + 10 ** (-dif / 400.0))

    def probabilidades(self, mandante: str, visitante: str) -> tuple:
        """(casa, empate, fora) com média igual à expectativa Elo."""
        e = self.expectativa(mandante, visitante)
        d = self.taxa_empate
        casa = max(e - d / 2, 0.01)
        fora = max(1 - e - d / 2, 0.01)
        total = casa + d + fora
        return (casa / total, d / total, fora / total)

    def atualizar(self, p: Partida) -> None:
        e = self.expectativa(p.mandante, p.visitante)
        real = {CASA: 1.0, EMPATE: 0.5, FORA: 0.0}[p.resultado]
        delta = self.k * (real - e)
        self.ratings[p.mandante] = self.rating(p.mandante) + delta
        self.ratings[p.visitante] = self.rating(p.visitante) - delta

    def nova_temporada(self, times: set) -> None:
        """Times que entram na liga herdam a média de quem saiu.

        Sem isso, um time promovido começaria com 1500, a média da liga,
        o que superestima quem acabou de subir.
        """
        sairam = [t for t in self.ratings if t not in times]
        if not sairam:
            return
        media = sum(self.ratings[t] for t in sairam) / len(sairam)
        for t in sairam:
            del self.ratings[t]
        for t in times:
            if t not in self.ratings:
                self.ratings[t] = media


# --------------------------------------------------------------------------
# Poisson (modelo de Maher com peso no tempo, como em Dixon e Coles)
# --------------------------------------------------------------------------

def pmf_poisson(k: int, lam: float) -> float:
    return math.exp(-lam) * lam ** k / math.factorial(k)


@dataclass
class Poisson:
    """Gols de cada lado seguem Poisson independentes.

    gols do mandante  ~ Poisson(base * mando * ataque[m] * defesa[v])
    gols do visitante ~ Poisson(base * ataque[v] * defesa[m])

    defesa > 1 quer dizer que o time sofre mais gols que a média.
    xi é o decaimento por dia: um jogo de d dias atrás pesa exp(-xi * d).
    """

    xi: float = 0.0019
    max_gols: int = 10
    ataque: dict = field(default_factory=dict)
    defesa: dict = field(default_factory=dict)
    mando: float = 1.0
    base: float = 1.0

    def ajustar(self, partidas: list, referencia: date | None = None,
                prior: dict | None = None, peso_prior: float = 0.0,
                iteracoes: int = 500, tol: float = 1e-8) -> "Poisson":
        """Máxima verossimilhança por ponto fixo.

        Na solução, para cada parâmetro, a soma ponderada dos gols
        observados é igual à soma dos gols esperados. Cada passo resolve
        essa igualdade para um grupo de parâmetros com os outros fixos.

        prior: {time: (ataque, defesa)} usado como estimativa inicial.
        peso_prior: quantos jogos "imaginários" essa estimativa vale. Com 0
            o ajuste é a máxima verossimilhança pura; com 3, um time que
            jogou uma vez não sai com ataque zero só porque não marcou.
        """
        prior = prior or {}
        if referencia is None:
            referencia = max(p.data for p in partidas)
        jogos = [(p, math.exp(-self.xi * (referencia - p.data).days)) for p in partidas]
        times = sorted({p.mandante for p in partidas} | {p.visitante for p in partidas})
        a = {t: 1.0 for t in times}
        d = {t: 1.0 for t in times}
        h, g = 1.0, 1.0

        marcados = defaultdict(float)
        sofridos = defaultdict(float)
        gols_casa = total = 0.0
        for p, w in jogos:
            marcados[p.mandante] += w * p.gols_m
            marcados[p.visitante] += w * p.gols_v
            sofridos[p.mandante] += w * p.gols_v
            sofridos[p.visitante] += w * p.gols_m
            gols_casa += w * p.gols_m
            total += w * (p.gols_m + p.gols_v)

        for _ in range(iteracoes):
            antes = (dict(a), dict(d), h, g)

            den = defaultdict(float)
            for p, w in jogos:
                den[p.mandante] += w * g * h * d[p.visitante]
                den[p.visitante] += w * g * d[p.mandante]
            k = peso_prior * g
            a = {t: (marcados[t] + k * prior.get(t, (1.0, 1.0))[0]) / max(den[t] + k, 1e-12)
                 for t in times}
            media = sum(a.values()) / len(a)
            a = {t: v / media for t, v in a.items()}

            den = defaultdict(float)
            for p, w in jogos:
                den[p.visitante] += w * g * h * a[p.mandante]
                den[p.mandante] += w * g * a[p.visitante]
            d = {t: (sofridos[t] + k * prior.get(t, (1.0, 1.0))[1]) / max(den[t] + k, 1e-12)
                 for t in times}
            media = sum(d.values()) / len(d)
            d = {t: v / media for t, v in d.items()}

            esp_casa = sum(w * g * a[p.mandante] * d[p.visitante] for p, w in jogos)
            h = gols_casa / esp_casa
            esp_total = sum(w * (h * a[p.mandante] * d[p.visitante]
                                 + a[p.visitante] * d[p.mandante]) for p, w in jogos)
            g = total / esp_total

            mudanca = max(
                max(abs(a[t] - antes[0][t]) for t in times),
                max(abs(d[t] - antes[1][t]) for t in times),
                abs(h - antes[2]), abs(g - antes[3]),
            )
            if mudanca < tol:
                break

        self.ataque, self.defesa, self.mando, self.base = a, d, h, g
        return self

    def medias(self, mandante: str, visitante: str) -> tuple:
        """Gols esperados (mandante, visitante). Time sem histórico vale 1."""
        am, av = self.ataque.get(mandante, 1.0), self.ataque.get(visitante, 1.0)
        dm, dv = self.defesa.get(mandante, 1.0), self.defesa.get(visitante, 1.0)
        return (self.base * self.mando * am * dv, self.base * av * dm)

    def placares(self, mandante: str, visitante: str) -> list:
        """Matriz P[i][j] = probabilidade de i x j."""
        lm, lv = self.medias(mandante, visitante)
        pm = [pmf_poisson(i, lm) for i in range(self.max_gols + 1)]
        pv = [pmf_poisson(j, lv) for j in range(self.max_gols + 1)]
        return [[x * y for y in pv] for x in pm]

    def probabilidades(self, mandante: str, visitante: str) -> tuple:
        m = self.placares(mandante, visitante)
        n = len(m)
        casa = sum(m[i][j] for i in range(n) for j in range(n) if i > j)
        empate = sum(m[i][i] for i in range(n))
        fora = sum(m[i][j] for i in range(n) for j in range(n) if i < j)
        total = casa + empate + fora  # corta a cauda acima de max_gols
        return (casa / total, empate / total, fora / total)


# --------------------------------------------------------------------------
# xG por regressão logística
# --------------------------------------------------------------------------

GOL_X, GOL_Y = 120.0, 40.0      # centro do gol no campo StatsBomb (120 x 80)
TRAVE_1, TRAVE_2 = 36.0, 44.0   # gol de 8 jardas


def distancia(x: float, y: float) -> float:
    return math.hypot(GOL_X - x, GOL_Y - y)


def angulo(x: float, y: float) -> float:
    """Ângulo, em radianos, entre as duas traves visto do ponto do chute."""
    a1 = math.atan2(TRAVE_1 - y, GOL_X - x)
    a2 = math.atan2(TRAVE_2 - y, GOL_X - x)
    return abs(a2 - a1)


def atributos(chute: dict) -> list:
    """Vetor de entrada do modelo: intercepto, distância, ângulo, cabeça."""
    x, y = chute["x"], chute["y"]
    return [1.0, distancia(x, y), angulo(x, y), 1.0 if chute["cabeca"] else 0.0]


NOMES_ATRIBUTOS = ["intercepto", "distancia", "angulo", "cabeca"]


def sigmoide(z: float) -> float:
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def resolver(A: list, b: list) -> list:
    """Eliminação de Gauss com pivô parcial para sistemas pequenos."""
    n = len(b)
    M = [linha[:] + [b[i]] for i, linha in enumerate(A)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[piv] = M[piv], M[c]
        for r in range(c + 1, n):
            f = M[r][c] / M[c][c]
            for k in range(c, n + 1):
                M[r][k] -= f * M[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (M[r][n] - sum(M[r][k] * x[k] for k in range(r + 1, n))) / M[r][r]
    return x


@dataclass
class XGLogistico:
    """Regressão logística ajustada por Newton-Raphson.

    l2 é uma penalidade pequena nos coeficientes (fora o intercepto), só
    para o ajuste não divergir quando um grupo de chutes é todo gol ou
    todo erro.
    """

    l2: float = 1e-4
    coef: list = field(default_factory=list)

    def ajustar(self, X: list, y: list, iteracoes: int = 50, tol: float = 1e-10):
        n = len(X[0])
        w = [0.0] * n
        for _ in range(iteracoes):
            grad = [0.0] * n
            hess = [[0.0] * n for _ in range(n)]
            for xi, yi in zip(X, y):
                p = sigmoide(sum(a * b for a, b in zip(w, xi)))
                r = p - yi
                s = p * (1 - p)
                for i in range(n):
                    grad[i] += r * xi[i]
                    for j in range(n):
                        hess[i][j] += s * xi[i] * xi[j]
            for i in range(1, n):
                grad[i] += self.l2 * w[i]
                hess[i][i] += self.l2
            passo = resolver(hess, grad)
            w = [a - b for a, b in zip(w, passo)]
            if max(abs(s) for s in passo) < tol:
                break
        self.coef = w
        return self

    def prever(self, x: list) -> float:
        return sigmoide(sum(a * b for a, b in zip(self.coef, x)))


# --------------------------------------------------------------------------
# Métricas
# --------------------------------------------------------------------------

def log_loss(probs: list, resultados: list) -> float:
    """Média de -ln(probabilidade dada ao que aconteceu). Menor é melhor."""
    return sum(-math.log(max(p[r], 1e-15)) for p, r in zip(probs, resultados)) / len(probs)


def brier(probs: list, resultados: list) -> float:
    """Soma dos quadrados entre probabilidades e o resultado codificado."""
    tot = 0.0
    for p, r in zip(probs, resultados):
        tot += sum((p[k] - (1.0 if k == r else 0.0)) ** 2 for k in range(len(p)))
    return tot / len(probs)


def rps(probs: list, resultados: list) -> float:
    """Ranked Probability Score para resultados ordenados casa < empate < fora.

    Diferente do Brier, pune menos quem errou por um degrau (deu empate
    e foi vitória) do que quem errou por dois.
    """
    tot = 0.0
    for p, r in zip(probs, resultados):
        acum_p = acum_o = soma = 0.0
        for k in range(len(p) - 1):
            acum_p += p[k]
            acum_o += 1.0 if k == r else 0.0
            soma += (acum_p - acum_o) ** 2
        tot += soma / (len(p) - 1)
    return tot / len(probs)


def acerto(probs: list, resultados: list) -> float:
    """Fração de jogos em que o resultado mais provável aconteceu."""
    ok = sum(1 for p, r in zip(probs, resultados) if max(range(len(p)), key=p.__getitem__) == r)
    return ok / len(probs)


def log_loss_binario(ps: list, ys: list) -> float:
    tot = 0.0
    for p, y in zip(ps, ys):
        p = min(max(p, 1e-15), 1 - 1e-15)
        tot -= y * math.log(p) + (1 - y) * math.log(1 - p)
    return tot / len(ps)


def brier_binario(ps: list, ys: list) -> float:
    return sum((p - y) ** 2 for p, y in zip(ps, ys)) / len(ps)
