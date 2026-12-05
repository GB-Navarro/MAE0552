"""Gera e executa os três notebooks (nbformat + nbclient). Notebooks finos: chamam os módulos de kc/."""
import os
import sys

import nbformat as nbf
from nbclient import NotebookClient

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, ".."))
NB_DIR = os.path.join(ROOT, "notebooks")

SETUP = f'''import sys, os, json
sys.path.insert(0, r"{HERE}")
import numpy as np, pandas as pd
from IPython.display import Image, display, Markdown
pd.set_option("display.width", 160); pd.set_option("display.max_columns", 30)
'''


def md(t):
    return nbf.v4.new_markdown_cell(t)


def code(t):
    return nbf.v4.new_code_cell(t)


def nb1():
    c = [md(r"""# 01 · Kelly fracionário = encolher o modelo (Q2)

**Pergunta:** errar o modelo e errar o tamanho da aposta são a mesma falha?

**Resultado a verificar.** Para um contrato YES com preço $m$ e probabilidade verdadeira $p>m$, apostar uma fração $\lambda$ do Kelly verdadeiro $f^*=(p-m)/(1-m)$ equivale a apostar com a crença $q_\lambda=m+\lambda(p-m)$ (um encolhimento linear do modelo em direção ao mercado, com $\lambda>1$ ultrapassando a verdade). Logo

$$G(\lambda)=D_{KL}(p\|m)-D_{KL}(p\|q_\lambda),$$

e, para vantagem pequena, $G(\lambda)\approx D_{KL}(p\|m)\,\lambda(2-\lambda)$ (conjectura C2).
"""),
         code(SETUP + "from kc import e1\nres, files = e1.run()\nprint('figuras:', [os.path.basename(f) for f in files])"),
         md("## Igualdade exata e conjectura C2, por par $(m,p)$"),
         code('''rows = []
for k, v in res["pairs"].items():
    rows.append({"(m,p)": k.replace("m=","").replace("p=",""), "f*": v["f_star"], "D_KL (bit)": v["D_KL_bits"],
                 "erro |G direto - G KL|": v["max_abs_err_direct_vs_KL"],
                 "G(0,5)/D": v["G_over_D_at_0.5"], "G(1,5)/D": v["G_over_D_at_1.5"],
                 "desvio máx. da parábola (λ≤1,5)": v["max_abs_dev_from_parabola_lam<=1.5"],
                 "λ onde G=0 (exato)": v["lam_zero_exact"], "λ onde G=D/2 (baixo, alto)": (round(v["lam_half_low"],3), None if v["lam_half_high"] is None else round(v["lam_half_high"],3))})
pd.DataFrame(rows)'''),
         md(r"""**Leitura.** A igualdade $G(\lambda)=D_{KL}(p\|m)-D_{KL}(p\|q_\lambda)$ vale a ~$10^{-15}$ em todos os pares: é exata, não aproximada.
A parábola $\lambda(2-\lambda)$ é boa para vantagem pequena (par $(0{,}5;0{,}52)$: desvio máximo $6\cdot10^{-4}$; zero em $\lambda=1{,}998$) e **piora com vantagem grande ou preços assimétricos**: no par $(0{,}9;0{,}95)$ o crescimento em meio Kelly é 70% do máximo (a parábola diria 75%), em $\lambda=1{,}5$ é só 40% (a parábola diria 75%) e o zero cai em $\lambda\approx1{,}61$. Em $(0{,}2;0{,}3)$ o zero está em $\lambda\approx2{,}15$. A conjectura C2 vale, portanto, como aproximação local, não como regra geral."""),
         code('display(Image(os.path.join(r"%s", "figuras", "fig1_kelly_fracionario.png")))' % ROOT.replace("\\", "/")),
         md("## Simulação: o que acontece com o capital (par $m=0{,}6$, $p=0{,}7$, 5 000 trajetórias de 1 000 apostas)"),
         code('''pd.DataFrame(res["mc"]).T.rename(columns={"mean_logW_per_bet":"média log2 W por aposta","theory_G":"G teórico",
      "frac_final_below_start":"fração abaixo do capital inicial","median_max_drawdown":"drawdown máx. mediano"})'''),
         md(r"""**Leitura.** O crescimento médio simulado coincide com $G(\lambda)$. Meio Kelly sacrifica cerca de um quarto do crescimento ($0{,}023$ contra $0{,}031$ bit por aposta) e reduz o drawdown máximo mediano de 96% para 73%, ainda enorme em 1 000 apostas; um quarto de Kelly ainda tem drawdown mediano de 44%. Em $\lambda=1{,}5$, apesar de o crescimento esperado ainda ser positivo ($0{,}022$), 6% das trajetórias terminam abaixo do capital inicial e o drawdown mediano passa de 99,9%; em $\lambda=2$ o crescimento esperado é negativo ($-0{,}009$) e 67% das trajetórias perdem. Otimalidade assintótica não protege contra drawdowns."""),
         md(r"## Erro de probabilidade × bits desperdiçados"),
         code('display(Image(os.path.join(r"%s", "figuras", "fig1b_bits_desperdicados.png")))' % ROOT.replace("\\", "/")),
         md(r"""Como $q_\lambda-p=(\lambda-1)(p-m)$, os pontos $\lambda=0$ (apenas o mercado), $0{,}5$, $1{,}5$ e $2$ ficam na **mesma curva** de bits desperdiçados $D_{KL}(p\|q)$ que um modelo errado pagaria: superaposta e modelo excessivamente confiante são a mesma falha, e a curva é aproximadamente quadrática perto do ótimo.""")]
    return c


def nb2():
    c = [md(r"""# 02 · O custo de aprender a distribuição (Q3)

Fonte $y_t\sim\mathrm{Bern}(p)$ com $p$ desconhecido. O estimador de Krichevsky–Trofimov (KT) prevê $\hat q_{t+1}=(k_t+\tfrac12)/(t+1)$.

* **Compressão:** o código adaptativo tem comprimento $L_{KT}$ (realizado aqui por um codificador aritmético de 64 bits, ver `kc/arith.py`).
* **Aposta:** com odds justas $m=0{,}5$, o apostador que aloca o capital em $\hat q_t$ tem $\log_2W_n=L_m-L_{KT}$ e o oráculo $\log_2W^*_n=L_m-L_p$. Portanto $\log_2W^*_n-\log_2W_n=L_{KT}-L_p$, trajetória a trajetória.
* **Conjectura C3:** $\mathbb E[L_{KT}-L_p]\approx\tfrac12\log_2 n+c$ para fontes de Bernoulli.
"""),
         code(SETUP + "from kc import e2\nres, files = e2.run()\nprint('figuras:', [os.path.basename(f) for f in files])"),
         md("## Custo de aprender ($n$ de 10 a $10^5$; 2 000 repetições, 500 para $n=10^5$)"),
         code('''fit = pd.DataFrame(res["fit"]).T.rename(columns={"slope_per_log2n":"inclinação por log2 n (esperado 0,5)","intercept":"intercepto","c_mean_excess_minus_half_log2n":"c = excesso − ½ log2 n"})
display(fit)
mb = pd.DataFrame(res["model_based"])[["p","n","reps","excess_mean","excess_sd","excess_minus_half_log2n"]]
mb.pivot(index="n", columns="p", values="excess_mean").round(3)'''),
         md(r"""**Leitura.** A inclinação é $0{,}50$ por $\log_2 n$ para os três valores de $p$ e a constante $c\approx-0{,}4$: aprender um parâmetro livre custa $\tfrac12\log_2 n-0{,}4$ bits, independentemente de $p$. Por rodada, o custo cai como $(\log_2 n)/(2n)$. A conjectura C3 se confirma."""),
         code('display(Image(os.path.join(r"%s", "figuras", "fig2_custo_de_aprender.png")))' % ROOT.replace("\\", "/")),
         md("## Tamanhos reais em bits (subamostra: 50 repetições até $n=10^3$, 20 em $10^4$, 3 em $10^5$)"),
         code('''r = pd.DataFrame(res["real"])
cols = {"L_p_mean":"oráculo (ideal)","arith_p_mean":"aritmético, p conhecido","L_kt_mean":"KT (ideal)","arith_kt_mean":"aritmético + KT",
        "zlib_emp_mean":"zlib (empacotado)","zlib_sim_mean":"zlib (1 byte/símb.)","bz2_sim_mean":"bz2 (1 byte/símb.)","lzma_sim_mean":"lzma (1 byte/símb.)"}
sel = r[(r.p==0.7)].set_index("n")[list(cols)].rename(columns=cols).round(1)
display(Markdown("**p = 0,7**: bits médios por tamanho de sequência"))
display(sel)
ok = r[["p","n","reps","roundtrip_ok","arith_kt_minus_L_kt_mean","arith_kt_minus_L_kt_max"]].rename(columns={"arith_kt_minus_L_kt_mean":"aritmético − KT ideal (média)","arith_kt_minus_L_kt_max":"aritmético − KT ideal (máx.)"})
display(Markdown("**Ida e volta do codificador e distância ao comprimento ideal**"))
display(ok.round(3))'''),
         md(r"""**Leitura.** O codificador aritmético decodifica a sequência original em 100% dos casos e fica a no máximo ~2 bits do comprimento ideal $L_{KT}$ (os 2 bits de terminação), ou seja, o log loss é, de fato, um tamanho de arquivo realizável. Os compressores de propósito geral dependem muito da representação. Com **um byte por símbolo** (p=0,7), ficam 38–40% acima do oráculo em $n=10^4$ e 18–31% em $n=10^5$; com os **bits empacotados em bytes** o zlib chega a ~2% acima em $n=10^5$ (a distribuição dos bytes é um produto de Bernoullis e o Huffman a captura bem), mas ainda fica 8% acima em $n=10^4$ e 23% em $n=10^3$. O codificador aritmético com KT fica a menos de 1% do oráculo já em $n=10^3$, nas duas representações. Em $n$ pequeno os cabeçalhos dominam (o `lzma` gasta 544 bits para 10 símbolos). `zlib` foi rodado com nível 9, `bz2` com nível 9 e `lzma` com preset 6 (o preset 9 esgotou a memória virtual nesta máquina)."""),
         md("## Capital e código são a mesma quantidade; estimar com poucos dados leva a superaposta"),
         code('display(Image(os.path.join(r"%s", "figuras", "fig2b_identidade_e_superaposta.png")))' % ROOT.replace("\\", "/")),
         code('''print("erro máximo da identidade  log2 W* - log2 W = L_KT - L_p  (todas as trajetórias da subamostra): %.2e bit" % res["identity_max_abs_err_bits"])
ob = pd.DataFrame(res["overbet_exact"])
ob["P(λ ef.>2) %"] = (100*ob["P_gt_2"]).map(lambda v: f"{v:.3g}")
ob["P(lado errado) %"] = (100*ob["P_wrong_side"]).map(lambda v: f"{v:.3g}")
ob[["p","n","P(λ ef.>2) %","P(lado errado) %"]].pivot(index="n", columns="p")'''),
         md(r"""**Leitura.** A perda de log-capital do apostador que aprende é igual, trajetória a trajetória, ao excesso de código (erro numérico $\sim10^{-10}$ em $n$ até $10^5$). Com $\hat q$ estimada de poucas observações, o apostador efetivo usa $\lambda=(\hat q-m)/(p-m)$ com grande dispersão: para $p=0{,}55$ e $n=10$, há ~27% de chance de $\lambda>2$ (crescimento negativo) e ~26% de apostar no lado errado do contrato. Isso liga Q3 a Q2: o custo de aprender é, em parte, o custo de superapostar quando a estimativa é ruidosa.""")]
    return c


def nb3():
    c = [md(r"""# 03 · O dicionário em dados reais (Q4)

Ilustração com mercados binários resolvidos da Polymarket (CSV do estudo de calibração, 3.236 mercados, verificado contra as APIs). **Não é um teste de superar o mercado**: a previsão $\hat p$ vem de uma recalibração logística mínima, usada só para ter uma segunda previsão $q_i\neq m_i$ com a qual aplicar o dicionário.

Procedimento congelado: $m_i$ = preço 24 h antes do fechamento, truncado em $[\varepsilon,1-\varepsilon]$ com $\varepsilon=0{,}0005$; corte temporal em 70% com **purga** (nenhum evento nos dois lados, treino inteiramente anterior ao teste); recalibração logística ajustada só no treino; bootstrap por evento (2 000). Os pilotos de viabilidade olharam o teste; este é o resultado final, gerado uma vez com o procedimento fixo.
"""),
         code(SETUP + "from kc import e3\nout, files = e3.run()\nprim = out['primary_polymarket']\nprint('figuras:', [os.path.basename(f) for f in files])"),
         md("## Dados e divisão"),
         code('''ch = prim["checks"]
pd.Series({"corte temporal t*": ch["t_star"][:10], "treino (mercados)": ch["n_train"], "teste (mercados)": ch["n_test"],
           "descartados pela purga": ch["n_purged"], "eventos no treino / teste": f'{ch["events_train"]} / {ch["events_test"]}',
           "eventos nos dois lados": ch["events_in_both"], "treino fecha antes de t*": ch["train_max_close_before_t_star"],
           "teste fecha a partir de t*": ch["test_min_close_ge_t_star"],
           "taxa de Yes (treino / teste)": f'{prim["yes_rate_train"]:.3f} / {prim["yes_rate_test"]:.3f}',
           "contratos no teste com m em (0,1; 0,9)": prim["n_mid_test_0.1_0.9"], "contratos com m em [0,4; 0,6]": prim["n_mid_test_0.4_0.6"],
           "α, β (recalibração)": f'{prim["alpha"]:.3f}, {prim["beta"]:.3f}'}).to_frame("valor")'''),
         md("## Compressão e economia de bits"),
         code('''pd.Series({"L uniforme (bits/evento)": prim["L_uniform"], "L mercado": prim["L_market"], "L recalibrado": prim["L_recal"],
           "ΔL = L_m − L_p̂": prim["delta_L"], "IC 95% (bootstrap por evento)": [round(v,5) for v in prim["delta_L_ci95"]],
           "|média(g_i) − ΔL|": prim["identity_abs_err"], "max |g_i − (L_m,i − L_p̂,i)|": prim["identity_max_abs_err_per_contract"]}).to_frame("valor")'''),
         md(r"""**Leitura.** O modelo uniforme gasta 1 bit por evento; o mercado, ~0,10 bit (a esmagadora maioria dos preços está nos extremos e acerta). A recalibração economiza ~0,002 bit por evento, mas o intervalo de confiança **inclui zero**: não dá para afirmar que ela supera o mercado. A identidade, que é o ponto da seção, vale a ~$10^{-18}$ na média e a $<10^{-12}$ em **cada contrato**."""),
         code('display(Image(os.path.join(r"%s", "figuras", "fig3b_compressao.png")))' % ROOT.replace("\\", "/")),
         md("## Calibração e decomposição calibração × refinamento"),
         code('display(Image(os.path.join(r"%s", "figuras", "fig3a_calibracao.png")))' % ROOT.replace("\\", "/")),
         code('''pd.DataFrame({"mercado": out["decomposition_market"], "recalibrado": out["decomposition_recal"]}).round(4)'''),
         md(r"""A log loss se decompõe aproximadamente em **refinamento** (entropia dentro das faixas, a parte que ninguém reduz com esta informação) mais **calibração** (a divergência KL entre frequência observada e previsão média da faixa, a parte que um modelo poderia corrigir). Quase tudo é refinamento: o mercado já está perto de calibrado, e por isso o ganho possível é pequeno. A soma aproximada difere ligeiramente do valor exato porque as previsões variam dentro de cada faixa."""),
         md("## Kelly: acumulado e fração aplicada"),
         code('display(Image(os.path.join(r"%s", "figuras", "fig3c_kelly.png")))' % ROOT.replace("\\", "/")),
         md(r"""À esquerda, a soma de $g_i$ (crescimento de Kelly) e a soma dos bits economizados são **a mesma curva**. Não é patrimônio real: pressupõe reinvestimento sequencial, preços executáveis e contratos sem sobreposição. À direita, o crescimento médio quando se aplica a fração $\lambda$ do modelo: côncavo, com máximo perto de $\lambda\approx1$ e queda para $\lambda>1$ (região sombreada: $q_\lambda$ truncado). É a curva de E1, vista nos dados, com incerteza grande."""),
         md("## Sensibilidade a ε e categorias"),
         code('''sens = pd.DataFrame([{"ε": s["eps"], "L_m": s["L_market"], "L_p̂": s["L_recal"], "ΔL": s["delta_L"], "IC95 baixo": s["delta_L_ci95"][0], "IC95 alto": s["delta_L_ci95"][1], "n teste": s["n_test"]} for s in out["sensitivity_eps"]])
display(sens.round(5))
display(pd.DataFrame(out["by_category"]).T.round(5))'''),
         md(r"""O resultado da Polymarket é estável em $\varepsilon$ (ΔL entre +0,0020 e +0,0023 bit; os ICs alargam com $\varepsilon$ maior). Por categoria o sinal muda: mercados avulsos (150 contratos, 112 eventos) têm ΔL = −0,003 bit, IC [−0,017; +0,009]; multirresultado (847 contratos, 111 eventos) tem ΔL = +0,003 bit, IC [−0,003; +0,008]. Os dois ICs incluem zero, então não há como afirmar diferença entre categorias."""),
         md("## Exemplo real, passo a passo (primeiro contrato do teste com $m\\in[0{,}40;0{,}60]$)"),
         code('''ex = out["example_contract"]
m_, q_, y_ = ex["price_m"], ex["model_q"], ex["outcome_y"]
print(f'Pergunta: {ex["question"]}  (fechou em {ex["close"]}; regra prévia cumprida: {not ex["fallback_first_of_test"]})')
print(f'1) Preço do mercado 24 h antes:     m = {m_:.4f}')
print(f'2) Previsão recalibrada:            q = {q_:.4f}')
print(f'3) Fração de Kelly ({ex["side"]}):          f = (q − m)/(1 − m) = ({q_:.4f} − {m_:.4f})/(1 − {m_:.4f}) = {ex["kelly_fraction"]:.4f}')
print(f'4) Resultado:                       y = {y_}')
print(f'5) Comprimento ideal (mercado):     −log2(m) = {ex["L_market_bits"]:.4f} bits' if y_==1 else f'5) Comprimento ideal (mercado):     −log2(1−m) = {ex["L_market_bits"]:.4f} bits')
print(f'6) Comprimento ideal (recalibrado): {ex["L_recal_bits"]:.4f} bits')
print(f'7) Fator de crescimento do capital: q/m = {q_/m_:.4f}  (calculado pela posição: {ex["growth_factor"]:.4f})' if y_==1 else f'7) Fator de crescimento do capital: (1−q)/(1−m) = {(1-q_)/(1-m_):.4f}  (calculado pela posição: {ex["growth_factor"]:.4f})')
print(f'8) Escore g = log2(fator) = {ex["g_bits"]:.4f} bits;  L_m − L_p̂ = {ex["L_market_bits"]-ex["L_recal_bits"]:.4f} bits;  iguais: {ex["g_equals_Lm_minus_Lp"]}')''')]
    return c


def build(name, cells):
    nb = nbf.v4.new_notebook()
    nb.cells = cells
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    path = os.path.join(NB_DIR, name)
    NotebookClient(nb, timeout=1800, kernel_name="python3", resources={"metadata": {"path": NB_DIR}}).execute()
    nbf.write(nb, path)
    return path


if __name__ == "__main__":
    os.makedirs(NB_DIR, exist_ok=True)
    for name, fn in (("01_kelly_vs_modelo.ipynb", nb1), ("02_custo_de_aprender.ipynb", nb2), ("03_mercado_real.ipynb", nb3)):
        print("executando", name, flush=True)
        print(build(name, fn()))
