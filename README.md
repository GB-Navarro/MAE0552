# Compressão, critério de Kelly e mercados preditivos

Trabalho final de Teoria da Informação (IME-USP).

**Questão central:** em que sentido comprimir sem perdas e apostar com o critério de Kelly são o mesmo problema, e o que a tradução entre os dois mundos permite entender?

| | Pergunta | Natureza |
|---|---|---|
| Q1 | Qual é o dicionário exato entre bits e crescimento do capital? | dedução |
| Q2 | Errar o modelo e errar o tamanho da aposta (Kelly fracionário) são a mesma falha? | dedução + simulação |
| Q3 | Quanto custa aprender a distribuição enquanto se comprime ou se aposta? | simulação com codificador aritmético e compressores reais |
| Q4 | Quanto desse dicionário aparece em dados reais de mercados preditivos? | ilustração com dados |

Mercados preditivos entram como pano de fundo: o preço de um contrato YES é uma previsão. O trabalho é exploratório e **não testa se algum modelo supera o mercado**; a segunda previsão usada em Q4 serve apenas para ter $q \neq m$ e aplicar o dicionário.

## Resultado central

Para qualquer alocação (modelo, código) `a`, com `p` a distribuição verdadeira:

```
W(p) − W(a) = D_KL(p ‖ a)
```

Os bits desperdiçados ao codificar com `a` em vez de `p` são exatamente o crescimento logarítmico de capital perdido ao apostar com `a`. Numa aposta contra o preço `m` com crença `q`, o crescimento de cada contrato é `g = L_m − L_q` (em bits, log base 2). Consequências exploradas:

- **Q2:** com `q_λ = m + λ(p − m)`, apostar `λ` vezes o Kelly é exatamente apostar com o modelo `q_λ`; `G(λ) = D(p‖m) − D(p‖q_λ)`. Perto do ótimo, `G ≈ D·λ(2−λ)`; fora dele a curva exata cai mais rápido.
- **Q3:** o estimador de Krichevsky–Trofimov paga `≈ ½ log₂ n + c` bits a mais que o oráculo (`c ≈ −0,4`), e a perda de log-capital do apostador adaptativo é igual a esse excesso de código, trajetória a trajetória.
- **Q4:** a identidade vale nos dados reais com erro numérico (~1e-18 em média).

## Estrutura do repositório

| Pasta | Conteúdo |
|---|---|
| `codigo/kc/` | Biblioteca: `info.py` (entropia, KL, Kelly, G exato e aproximado), `arith.py` (codificador aritmético com modelos KT e fixo), `sources.py` (simulação, KT, compressores zlib/bz2/lzma), `style.py`, `e1.py`, `e2.py`, `e3.py` (os três experimentos) |
| `codigo/tests/` | 19 testes (pytest) |
| `codigo/collect.py` | Coleta nas APIs públicas (Polymarket, Kalshi) |
| `codigo/pilot.py`, `audit.py` | Pilotos e auditoria do estudo de viabilidade das bases |
| `codigo/rodar_tudo.py` | Testes + notebooks executados do zero |
| `codigo/build_notebooks.py`, `validar_plano.py` | Geração dos notebooks e checagens auxiliares |
| `notebooks/` | 01 Kelly vs. modelo (Q1–Q2), 02 custo de aprender (Q3), 03 mercado real (Q4) |
| `figuras/` | Figuras geradas pelos experimentos (PNG) |
| `resultados/` | `e1/e2/e3_resultados.json`, com hash de reprodutibilidade |
| `dados/` | Dados brutos (descritos abaixo) |
| `slides/` | Apresentação em Beamer, tema IME-USP |

## Reproduzir

```bash
pip install numpy scipy pandas scikit-learn matplotlib nbformat nbclient ipykernel pytest
cd codigo
python rodar_tudo.py        # testes + notebooks executados do zero (~1-2 min)
```

Saídas: `resultados/*.json`, `figuras/*.png`, `notebooks/*.ipynb`. Todas as sementes são fixas; os JSON trazem hashes e os resultados são idênticos entre execuções.

### Slides

```bash
cd slides
latexmk -pdf -interaction=nonstopmode main.tex
```

Requer uma distribuição LaTeX com Beamer, TikZ, `biblatex` e `biber` (testado com MiKTeX; ative a instalação automática de pacotes). As figuras vêm de `../figuras/`. Veja `slides/ATRIBUICAO.md` sobre o tema.

---

## Descrição dos dados

Todos os dados são de **mercados binários resolvidos** (YES/NO). Em todas as bases a unidade é um **contrato** (um mercado), com:

- `m` = preço do YES **24 horas antes do fechamento**, lido como probabilidade implícita em [0, 1];
- `y` = resultado (1 se YES, 0 se NO).

Usar o preço 24 h antes do fechamento evita que o preço já tenha convergido para o resultado. Os preços são truncados em `[ε, 1−ε]`, com `ε = 0,0005`, antes de qualquer logaritmo (o menor preço observado é 0,0005).

### Resumo

| Base | Papel | Arquivo | Linhas | Dinheiro | Situação |
|---|---|---|---|---|---|
| Polymarket (CSV de terceiros) | **principal** (Q4) | `dados/polymarket_csv_estudo/polymarket-resolved-markets-2023-2026.csv` | 3.236 | real | usada |
| Polymarket (coleta própria, API) | verificação do CSV | `dados/polymarket_api/poly.csv` | 1.446 | real | só auditoria |
| Kalshi | estudo de viabilidade | `dados/kalshi_descartado/` | 358 + 460 | real | descartada |

### 1. Polymarket, CSV de estudo de calibração (base principal)

- **Origem:** CSV público do estudo de calibração do PredictionMarketMath (predictionmarketmath.org), de terceiros. Não foi coletado por nós. Confira a licença de uso na fonte antes de redistribuir o arquivo.
- **Seleção (feita pela fonte):** mercados YES/NO da Polymarket já resolvidos, com volume acumulado ≥ US$ 50 mil.
- **Cobertura:** fechamentos de 13/03/2023 a 05/10/2026; 3.236 mercados em 1.038 eventos (até 89 mercados por evento).

| Coluna | Significado |
|---|---|
| `id` | identificador do mercado na Polymarket |
| `close_date` | data de fechamento |
| `question` | enunciado do mercado |
| `event` | evento ao qual o mercado pertence (mercados do mesmo evento são dependentes) |
| `volume_usd` | volume acumulado em dólares (mínimo 50.015; mediana ≈ 408 mil) |
| `neg_risk` | `True` se o evento é multirresultado com resultados mutuamente exclusivos (68% dos mercados) |
| `yes_price_24h` | preço do YES 24 h antes do fechamento (granularidade de até 4 casas; mínimo 0,0005) |
| `yes_price_7d` | preço do YES 7 dias antes (132 valores ausentes; **não usado**) |
| `outcome_yes` | resultado: 1 se YES |

Características relevantes:

- Taxa de YES de 17,7% no total (≈ 42% em 2023, ≈ 10% em 2026). Ela cai porque mercados multirresultado têm um único vencedor entre vários candidatos.
- Preços muito concentrados nos extremos: 86% abaixo de 0,10 ou acima de 0,90. Por isso a entropia por contrato é baixa (≈ 0,10 bit).
- 68% dos mercados pertencem a eventos `neg_risk`, logo não são independentes. Todos os intervalos de confiança usam **bootstrap em blocos de evento** (2.000 reamostragens).
- **Verificação:** dos 328 mercados em comum com a coleta própria via API (Gamma/CLOB), preço e resultado coincidem em 100%.
- **Viés de seleção:** análise **retrospectiva**; a seleção por volume final favorece mercados que atraíram negociação, e o fechamento usado é o efetivo.
- **Divisão treino/teste (purgada):** `t* = 05/11/2025` (quantil de 70% dos fechamentos). Teste: fechamentos ≥ `t*` (997 mercados, 223 eventos). Treino: eventos inteiramente anteriores a `t*` (2.181 mercados, 815 eventos). 58 mercados purgados (eventos que cruzam `t*`). Nenhum evento aparece nos dois lados.

### 2. Polymarket via API (auditoria)

Coleta própria (`codigo/collect.py poly`): API Gamma (`gamma-api.polymarket.com`, mercados fechados, volume ≥ US$ 10 mil) e histórico de preços da CLOB (`clob.polymarket.com/prices-history`, fidelidade 60 min). `m24` é o último preço horário observado em `(fechamento − 30 h, fechamento − 24 h]`. 1.446 mercados. Usada apenas para checar o CSV de terceiros (328 mercados em comum); **não entra nos resultados**. Mercados sem `clobTokenIds` são ignorados. Mesmo esquema de colunas dos arquivos da Kalshi.

### 3. Kalshi (descartada)

Dois arquivos, mesmo esquema de colunas: `kalshi.csv` (358 contratos, lista histórica geral) e `kalshi_macro.csv` (460 contratos das séries de CPI, FED, PIB e emprego). A listagem histórica da API é ordenada do mais novo para o mais antigo e, na coleta, cobria apenas 2 dias, dominados por contratos esportivos correlacionados. Mesmo na série macro restavam apenas 19 eventos de teste, insuficientes para intervalos de confiança úteis. Mantida só como registro do estudo de viabilidade; **não é usada**.

### Cuidados gerais

- Probabilidades de mercado não são probabilidades verdadeiras; o "patrimônio" de Q4 é um **escore** (log-fator de capital), não um retorno real: sem custos, spread, impacto de preço ou limites de tamanho.
- A Polymarket pode devolver amostras diferentes se recoletada em outra data.
- Os dados são públicos, mas cada fonte tem seus termos de uso; verifique-os antes de redistribuir.

## Obter os dados de novo

```bash
python codigo/collect.py {poly|kalshi|kalshi_macro} saida.csv 1500
```

APIs públicas, sem chave. O CSV principal da Polymarket vem de terceiros e deve ser baixado da fonte.

## Referências

Kelly (1956); Cover & Thomas, *Elements of Information Theory* (2006); Krichevsky & Trofimov (1981); Wolfers & Zitzewitz (2004). Lista completa em `slides/bibliografia.bib` (a entrada de Krichevsky–Trofimov foi escrita de memória e precisa ser conferida).

## Licenças

Código: defina a licença desejada. Slides: tema baseado no IME-template (CC BY-NC-SA 4.0), ver `slides/ATRIBUICAO.md`.
