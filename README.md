# Ciência de dados no futebol: Elo, Poisson e xG do zero

Ciência de dados no futebol é transformar resultados e eventos de jogo em probabilidades que dá para testar contra o que aconteceu depois. Este repositório implementa em Python puro três modelos clássicos da área (rating Elo, gols por Poisson e xG por regressão logística) e mede cada um em jogos que ele nunca viu.

![Ciência de dados no futebol: matriz de placares, curva logística e ângulo de chute](assets/banner.webp)

Não há `pip install`. O código cabe em `src/models.py`, usa só a biblioteca padrão e roda com Python 3.10 ou mais novo. Os três notebooks em `notebooks/` repetem as contas com explicação, já com a saída salva.

Atualizado em 10/12/2026.

## Como rodar

```bash
git clone https://github.com/nucleusexecutorwinch/ciencia-de-dados-no-futebol.git
cd ciencia-de-dados-no-futebol
python3 -m unittest discover -s tests   # 18 testes, sem internet
python3 run.py elo                      # Elo na Premier League e no Brasileirão 2025
python3 run.py poisson                  # Poisson e a comparação com o Elo, cerca de 40 s
python3 run.py xg                       # baixa a Copa 2022 da StatsBomb na primeira vez
```

| Arquivo | O que tem |
|---|---|
| `src/models.py` | `Elo`, `Poisson`, `XGLogistico` e as métricas (log loss, Brier, RPS) |
| `src/dados.py` | leitura do openfootball e download dos eventos da StatsBomb |
| `src/avaliacao.py` | backtests em ordem de data, sem olhar o futuro |
| `run.py` | imprime todos os números desta página |
| `notebooks/01_elo.ipynb`, `02_poisson.ipynb`, `03_xg.ipynb` | os mesmos passos com fórmulas e comentários |
| `data/` | 10 temporadas da Premier League (2015-16 a 2024-25) e o Brasileirão 2025, 4.180 jogos |

## Modelo Elo

O Elo veio do xadrez e resume cada time em um número. Antes do jogo, a diferença de rating vira a pontuação esperada do mandante, `E = 1 / (1 + 10^(-(Rm + H - Rv) / 400))`. Depois do jogo, os dois ratings andam `K × (resultado - E)` em sentidos opostos, com vitória valendo 1 e empate 0,5.

Dois parâmetros decidem o comportamento. `K` diz quanto um jogo mexe no rating, `H` dá pontos extras a quem joga em casa. Eles foram escolhidos por busca em grade (36 combinações) pelo menor log loss nas temporadas 2017-18 a 2022-23. As duas primeiras temporadas só aquecem os ratings.

```
K=10  mando=45  log loss validação 0.9832
K=10  mando=30  log loss validação 0.9840
K=15  mando=45  log loss validação 0.9846
```

O Elo puro só dá a expectativa de pontos. Para chegar a três probabilidades, o empate recebe a taxa da liga no período de treino (23,39%) e o restante se divide de modo que a média continue sendo `E`. Time promovido entra com a média dos ratings de quem caiu, e não com 1500, porque quem acabou de subir em geral é mais fraco que a média da divisão.

No fim de 2024-25 o topo era Manchester City (1703,9), Liverpool (1691,3) e Arsenal (1659,9). Os três rebaixados daquela temporada, Leicester City, Ipswich Town e Southampton, ficaram com os três menores ratings.

## Modelo de Poisson

Aqui cada time tem um ataque `a` e uma defesa `d`, e os gols de cada lado seguem uma Poisson:

```
gols do mandante  ~ Poisson(γ · h · a_mandante · d_visitante)
gols do visitante ~ Poisson(γ · a_visitante · d_mandante)
```

`h` multiplica os gols de quem está em casa. Defesa acima de 1 significa sofrer mais gols que a média. Com as duas médias sai a matriz de placares, e a soma dos placares em que o mandante marca mais dá a chance de vitória dele. O ajuste é por máxima verossimilhança, com o peso no tempo proposto por Dixon e Coles (1997), em que um jogo de `t` dias atrás pesa `exp(-ξ·t)`.

Com a temporada 2024-25 inteira, um Liverpool x Arsenal em Anfield fica assim (notebook 2):

| | Liverpool | Arsenal |
|---|---:|---:|
| Gols esperados | 1,42 | 1,31 |
| Placar mais provável | 1 x 1 (12,1%) | |
| Vitória | 39,9% | 34,5% |
| Empate | 25,6% | |

No backtest o modelo é reajustado toda semana com os 730 dias anteriores. A grade escolheu `ξ = 0,003` por dia, o que dá meia-vida de 231 dias, e um prior que vale 5 jogos imaginários na média do time. Sem esse prior, um time que passa duas rodadas sem marcar sai com ataque perto de zero (há um teste em `tests/` que mostra isso).

O fator de mando varia muito de liga para liga. No Brasileirão 2025 o Poisson estima `h = 1,530`, com o mandante marcando 1,53 gol por jogo e o visitante 1,00. Na Premier League 2024-25 o mesmo `h` fica em 1,065. O Elo da tabela abaixo começa todos em 1500 na rodada 1, por isso a faixa de ratings é estreita.

| Pos. | Time | Pontos | Elo | Ataque | Defesa |
|---:|---|---:|---:|---:|---:|
| 1 | Flamengo | 79 | 1567,9 | 1,595 | 0,582 |
| 2 | Palmeiras | 76 | 1555,0 | 1,358 | 0,703 |
| 3 | Cruzeiro | 70 | 1548,3 | 1,129 | 0,652 |
| 4 | Mirassol | 67 | 1543,5 | 1,305 | 0,828 |
| 20 | Sport | 17 | 1408,4 | 0,602 | 1,535 |

A tabela é calculada a partir dos 380 jogos do arquivo `data/br.1-2025.json`. Para ver a mesma ideia de Poisson virar simulação de campeonato, rodada a rodada, o [simulador do Brasileirão com Monte Carlo](https://nucleusexecutorwinch.github.io/api-futebol-gratis/simulador-brasileirao/?utm_source=github&utm_medium=readme&utm_campaign=nucleusexecutorwinch) roda no navegador.

## Modelo de xG

xG é a probabilidade de um chute virar gol. O modelo daqui é uma regressão logística com três entradas, ajustada por Newton-Raphson escrito à mão:

- distância do chute até o centro do gol, em jardas;
- ângulo entre as duas traves visto do ponto do chute, em radianos;
- se o chute foi de cabeça.

Os dados são os 64 jogos da Copa do Mundo de 2022 na StatsBomb Open Data. Disputas de pênaltis ficam fora, e os 23 pênaltis de jogo também, porque saem sempre do mesmo ponto. O treino usa os 1.052 chutes da fase de grupos (109 gols) e o teste os 378 chutes do mata-mata (43 gols).

```
coeficientes: intercepto=-1.0297, distancia=-0.1053, angulo=+1.3841, cabeca=-1.2067
```

Na prática, um chute de pé bem de frente para o gol vale isto:

| Distância | xG de pé | xG de cabeça |
|---:|---:|---:|
| 6 jardas | 0,492 | 0,224 |
| 12 jardas (marca do pênalti) | 0,197 | 0,069 |
| 18 jardas (linha da área) | 0,089 | 0,029 |
| 25 jardas | 0,038 | 0,012 |
| 30 jardas | 0,021 | 0,007 |

No teste, os chutes que o modelo pôs entre 0,10 e 0,20 tiveram xG médio de 0,139 e viraram gol em 13,5% das vezes. Na faixa acima de 0,20 o modelo subestima (0,324 previsto contra 0,429 real em 42 chutes). Se você quer ver o xG de cada chute desenhado no campo, o [guia sobre o que é xG no futebol](https://nucleusexecutorwinch.github.io/api-futebol-gratis/o-que-e-xg-no-futebol/?utm_source=github&utm_medium=readme&utm_campaign=nucleusexecutorwinch) traz o mapa interativo com os mesmos dados.

## Avaliação dos modelos

Para Elo e Poisson o teste são as temporadas 2023-24 e 2024-25 da Premier League, 760 jogos fora de qualquer ajuste. Cada previsão usa só jogos anteriores à data, a chamada validação walk-forward, que evita vazamento de informação do futuro. A linha de base dá a todo jogo as frequências de 2015-16 a 2022-23 (44,8% casa, 23,4% empate, 31,8% fora).

| Modelo | Log loss | Brier | RPS | Acerto |
|---|---:|---:|---:|---:|
| Frequências da liga | 1,0675 | 0,6463 | 0,2345 | 43,4% |
| Elo (K=10, mando 45) | 0,9729 | 0,5764 | 0,1996 | 53,4% |
| Poisson (ξ=0,003, prior 5) | **0,9544** | **0,5660** | **0,1951** | **54,2%** |

Nas três métricas, menor é melhor. O log loss pune com força a confiança errada, o Brier soma os erros ao quadrado, e o RPS considera a ordem dos resultados, então prever empate num jogo que o mandante venceu custa menos do que prever vitória do visitante. O Poisson fica à frente porque usa gols, não só o resultado, e um 4 a 0 diz mais sobre os dois times do que um 1 a 0. O acerto aparece por ser intuitivo, mas é a métrica menos útil das quatro, já que não diferencia 51% de 90%.

O mando sumiu numa temporada. Em 2020-21, jogada quase toda sem público, os visitantes venceram 40,3% dos jogos e os mandantes 37,9%. Nas outras nove temporadas a vitória em casa ficou entre 40,8% e 49,2%.

Para o xG, o teste são os chutes do mata-mata:

| Modelo | Log loss | Brier | Soma de xG (43 gols) |
|---|---:|---:|---:|
| Taxa constante do treino (10,36%) | 0,3548 | 0,1009 | 39,17 |
| Logístico deste repositório | 0,3004 | 0,0880 | 37,99 |
| `statsbomb_xg`, como referência | 0,2786 | 0,0792 | 35,10 |

Em log loss, três variáveis cobrem cerca de 70% da distância entre a taxa constante e o modelo da StatsBomb, que conhece também a posição do goleiro e dos defensores e foi treinado com muito mais chutes do que os 1.052 usados aqui.

## Dados e licenças

<a href="https://github.com/statsbomb/open-data"><img src="assets/statsbomb-logo.png" width="200" alt="StatsBomb"></a>

- Jogos e placares: [openfootball/football.json](https://github.com/openfootball/football.json), em domínio público (CC0 1.0). Os arquivos em `data/` são cópias sem alteração. O código remove o sufixo "FC" dos nomes, porque a fonte escreve "Chelsea" numas temporadas e "Chelsea FC" noutras.
- Eventos e chutes: [StatsBomb Open Data](https://github.com/statsbomb/open-data), Copa do Mundo FIFA 2022. O acordo de uso pede o nome e o logo da StatsBomb em análises publicadas e não permite repassar os dados. Por isso nenhum arquivo da StatsBomb fica neste repositório. `src/dados.py` baixa os eventos do GitHub da StatsBomb (cerca de 190 MB) para `.cache/`, que está no `.gitignore`.
- Código: licença MIT. O logo é marca da StatsBomb e aparece só como atribuição.

## FAQ

### O que é ciência de dados no futebol?

É usar dados de jogos, como placares, chutes e passes, para estimar probabilidades e testá-las em partidas futuras. Elo e Poisson estimam o resultado de um jogo, o xG estima a qualidade de cada chance. O que separa um modelo de uma opinião é a etapa de avaliação, com métricas como log loss e RPS em jogos que o modelo não viu.

### Qual modelo é melhor para prever resultados, Elo ou Poisson?

Neste teste com 760 jogos da Premier League, o Poisson venceu nas quatro métricas (log loss 0,9544 contra 0,9729). A vantagem vem dos gols, que trazem mais informação que o resultado. O Elo é mais simples, atualiza jogo a jogo e serve bem quando só há resultados disponíveis.

### Como calcular xG em Python?

Separe os chutes com posição e resultado, calcule distância e ângulo até o gol e ajuste uma regressão logística. Em `src/models.py`, `atributos()` monta as entradas e `XGLogistico.ajustar()` faz o ajuste, sem scikit-learn. O notebook 3 roda o processo inteiro com dados da Copa 2022.

### Onde conseguir dados de futebol gratuitos e com licença?

O openfootball publica placares de várias ligas em domínio público, e a StatsBomb Open Data libera eventos detalhados de competições selecionadas para uso não comercial, com atribuição. As licenças são diferentes, e por isso aqui o openfootball fica no repositório e a StatsBomb é baixada na hora.

### Esses modelos servem para prever um jogo específico?

Eles dão probabilidades, não certezas. Mesmo o melhor modelo daqui acerta o resultado mais provável em 54,2% dos jogos de teste, e o futebol tem muito acaso num placar de poucos gols. O uso honesto é entender força relativa, ritmo de criação de chances e tendência ao longo de uma temporada.
