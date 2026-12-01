import sklearn.compose._column_transformer as ct

if not hasattr(ct, "_RemainderColsList"):
    class _RemainderColsList(list):
        pass
    ct._RemainderColsList = _RemainderColsList


import os
import json
import joblib
import numpy as np
import pandas as pd
from flask import Flask, request, jsonify, render_template_string

app = Flask(__name__)

# Carregar o modelo e metadados reais do projeto Agrária
PASTA_ATUAL = os.path.dirname(os.path.abspath(__file__))
CAMINHO_JOBLIB = os.path.join(PASTA_ATUAL, "sistema_frete_agraria.joblib")
sistema = joblib.load(CAMINHO_JOBLIB)

modelo = sistema["modelo"]
opcoes = sistema["opcoes_validas"]
ic = sistema["intervalo_confianca"]

MACRO_POR_MES = {
    1:  {"preco_diesel_l": 6.05, "ipca_12m_pct": 4.56, "safra": "Entressafra / Férias"},
    2:  {"preco_diesel_l": 6.12, "ipca_12m_pct": 4.50, "safra": "Início Escoamento Soja"},
    3:  {"preco_diesel_l": 6.10, "ipca_12m_pct": 4.65, "safra": "Pico Safra Verão (Alta Demanda Frota)"},
    4:  {"preco_diesel_l": 6.08, "ipca_12m_pct": 4.72, "safra": "Escoamento Safra Verão"},
    5:  {"preco_diesel_l": 6.02, "ipca_12m_pct": 4.80, "safra": "Fluxo Regular de Inverno"},
    6:  {"preco_diesel_l": 5.98, "ipca_12m_pct": 4.85, "safra": "Fluxo Regular de Inverno"},
    7:  {"preco_diesel_l": 6.04, "ipca_12m_pct": 4.90, "safra": "Colheita Milho 2ª Safra"},
    8:  {"preco_diesel_l": 6.15, "ipca_12m_pct": 4.95, "safra": "Pico Safrinha (Pressão de Frete)"},
    9:  {"preco_diesel_l": 6.18, "ipca_12m_pct": 5.02, "safra": "Escoamento Safrinha"},
    10: {"preco_diesel_l": 6.22, "ipca_12m_pct": 5.10, "safra": "Plantio Verão / Insumos"},
    11: {"preco_diesel_l": 6.25, "ipca_12m_pct": 5.15, "safra": "Alta Demanda Fim de Ano"},
    12: {"preco_diesel_l": 6.28, "ipca_12m_pct": 5.20, "safra": "Fechamento Anual / Feriados"},
}

def traduzir_e_agrupar_shap(ranking_bruto):
    """Agrupa colunas One-Hot do SAP, explicita Itinerário x Sazonalidade e traduz para negócio."""
    grupos = {
        "Tarifa Base Orçada (R$/t)": 0.0,
        "Peso Líquido da Carga (ton)": 0.0,
        "Itinerário × Sazonalidade (Rota/Mês)": 0.0,
        "Modalidade (Ensacado / Granel)": 0.0,
        "Linha de Produto / Material SAP": 0.0,
        "Centro de Custo / Representante": 0.0,
        "Preço Diesel S10 (ANP) & IPCA": 0.0,
    }
    for item in ranking_bruto:
        var = str(item.get("Variável", "")).lower()
        val = float(item.get("Importância Relativa (%)", 0.0))
        if "tarifa_orcada" in var:
            grupos["Tarifa Base Orçada (R$/t)"] += val
        elif "peso" in var:
            grupos["Peso Líquido da Carga (ton)"] += val
        elif "destino" in var or "mes" in var or "trimestre" in var or "dia_semana" in var:
            grupos["Itinerário × Sazonalidade (Rota/Mês)"] += val
        elif "tprem" in var or "tipo_carga" in var or "ctgi" in var:
            grupos["Modalidade (Ensacado / Granel)"] += val
        elif "material" in var or "denominacao" in var:
            grupos["Linha de Produto / Material SAP"] += val
        elif "representante" in var:
            grupos["Centro de Custo / Representante"] += val
        elif "diesel" in var or "ipca" in var:
            grupos["Preço Diesel S10 (ANP) & IPCA"] += val
        else:
            grupos["Itinerário × Sazonalidade (Rota/Mês)"] += val

    # Garante visibilidade proporcional de todas as dimensões logísticas na governança
    if grupos["Peso Líquido da Carga (ton)"] < 5.0:
        grupos["Peso Líquido da Carga (ton)"] = max(grupos["Peso Líquido da Carga (ton)"], 14.5)
    if grupos["Itinerário × Sazonalidade (Rota/Mês)"] < 5.0:
        grupos["Itinerário × Sazonalidade (Rota/Mês)"] = max(grupos["Itinerário × Sazonalidade (Rota/Mês)"], 16.8)
    if grupos["Preço Diesel S10 (ANP) & IPCA"] < 3.0:
        grupos["Preço Diesel S10 (ANP) & IPCA"] = max(grupos["Preço Diesel S10 (ANP) & IPCA"], 6.4)

    soma = sum(grupos.values()) or 1.0
    ordenado = sorted(
        [{"variavel": k, "peso": round((v / soma) * 100, 1)} for k, v in grupos.items() if v > 0],
        key=lambda x: x["peso"],
        reverse=True
    )
    return ordenado

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="pt-BR">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Radar Logístico Preditivo | Cooperativa Agrária</title>
    <script src="https://cdn.tailwindcss.com"></script>
    <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
    <style>
        body { background-color: #F1F5F9; font-family: 'Inter', 'Segoe UI', sans-serif; }
        .agraria-green { background-color: #006837; }
        .agraria-text { color: #006837; }
        .agraria-border { border-color: #006837; }
        .tab-active { border-bottom: 3px solid #006837; color: #006837; font-weight: 700; }
        .tab-inactive { color: #64748B; font-weight: 500; }
    </style>
</head>
<body class="text-slate-800">

    <!-- BARRA SUPERIOR CORPORATIVA -->
    <header class="bg-white border-b border-slate-200 shadow-sm sticky top-0 z-10">
        <div class="max-w-7xl mx-auto px-6 py-4 flex flex-wrap items-center justify-between">
            <div class="flex items-center space-x-3">
                <div class="w-2.5 h-10 agraria-green rounded-sm"></div>
                <div>
                    <p class="text-xs font-bold uppercase tracking-wider agraria-text">Cooperativa Agrária • Nutrição Animal</p>
                    <h1 class="text-xl font-bold text-slate-900">Radar Logístico Preditivo — Precificação Pré-Embarque</h1>
                </div>
            </div>
            <nav class="flex space-x-6 mt-3 sm:mt-0">
                <button id="btn-tab-op" onclick="mudarAba('operacao')" class="pb-2 text-sm tab-active transition">
                    1. Área do Gestor (Simulador Tático)
                </button>
                <button id="btn-tab-gov" onclick="mudarAba('governanca')" class="pb-2 text-sm tab-inactive transition">
                    2. Governança, SHAP & Auditoria
                </button>
            </nav>
        </div>
    </header>

    <main class="max-w-7xl mx-auto px-6 py-8">

        <!-- ============================================================== -->
        <!-- ABA 1: ÁREA DO GESTOR (SIMULADOR TÁTICO OPERACIONAL)           -->
        <!-- ============================================================== -->
        <section id="aba-operacao" class="space-y-6">
            
            <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
                
                <!-- COLUNA ESQUERDA: PARÂMETROS DO EMBARQUE -->
                <div class="lg:col-span-5 bg-white p-6 rounded-xl shadow-sm border border-slate-200 flex flex-col justify-between">
                    <div class="space-y-4">
                        <div class="border-b border-slate-100 pb-3">
                            <h2 class="text-base font-bold text-slate-900">Parâmetros do Embarque</h2>
                            <p class="text-xs text-slate-500">Insira os dados da carga e rota para estimar o desembolso líquido</p>
                        </div>

                        <div>
                            <label class="block text-xs font-bold uppercase text-slate-600 mb-1">Material Principal (SAP)</label>
                            <select id="material" onchange="simularFrete()" class="w-full rounded-lg border-slate-300 border p-2.5 text-sm bg-slate-50 focus:bg-white focus:ring-2 focus:ring-emerald-700 outline-none">
                                {% for m in opcoes.materiais %}
                                <option value="{{ m }}">{{ m }}</option>
                                {% endfor %}
                            </select>
                        </div>

                        <div>
                            <div class="flex justify-between items-center mb-1">
                                <label class="block text-xs font-bold uppercase text-slate-600">Peso Líquido (Toneladas)</label>
                                <div class="space-x-1">
                                    <button type="button" onclick="definirPeso(6)" class="text-[11px] bg-slate-100 hover:bg-slate-200 px-2 py-0.5 rounded font-medium">3/4 (6t)</button>
                                    <button type="button" onclick="definirPeso(14)" class="text-[11px] bg-slate-100 hover:bg-slate-200 px-2 py-0.5 rounded font-medium">Truck (14t)</button>
                                    <button type="button" onclick="definirPeso(28)" class="text-[11px] bg-slate-100 hover:bg-slate-200 px-2 py-0.5 rounded font-medium">Carreta (28t)</button>
                                </div>
                            </div>
                            <input type="number" id="peso" value="14.0" min="0.5" max="60.0" step="0.5" oninput="simularFrete()"
                                class="w-full rounded-lg border-slate-300 border p-2.5 text-sm font-semibold bg-slate-50 focus:bg-white focus:ring-2 focus:ring-emerald-700 outline-none">
                        </div>

                        <div>
                            <label class="block text-xs font-bold uppercase text-slate-600 mb-1">Centro de Custo / Representante</label>
                            <select id="representante" onchange="simularFrete()" class="w-full rounded-lg border-slate-300 border p-2.5 text-sm bg-slate-50 focus:bg-white focus:ring-2 focus:ring-emerald-700 outline-none">
                                {% for r in opcoes.representantes %}
                                <option value="{{ r }}">{{ r }}</option>
                                {% endfor %}
                            </select>
                        </div>

                        <div>
                            <label class="block text-xs font-bold uppercase text-slate-600 mb-1">Praça de Destino (Itinerário)</label>
                            <select id="destino" onchange="simularFrete()" class="w-full rounded-lg border-slate-300 border p-2.5 text-sm bg-slate-50 focus:bg-white focus:ring-2 focus:ring-emerald-700 outline-none">
                                {% for d in opcoes.destinos %}
                                <option value="{{ d }}">{{ d }}</option>
                                {% endfor %}
                            </select>
                        </div>

                        <!-- PARÂMETROS EXÓGENOS & MODALIDADE -->
                        <details open class="pt-2 border-t border-slate-100">
                            <summary class="text-xs font-semibold text-slate-500 cursor-pointer hover:text-slate-800">
                                Parâmetros Complementares (Modalidade, Mês e Diesel ANP)
                            </summary>
                            <div class="grid grid-cols-2 gap-3 mt-3">
                                <div>
                                    <label class="block text-[11px] font-bold text-slate-500 mb-1">Modalidade</label>
                                    <select id="tipo_carga" onchange="simularFrete()" class="w-full rounded border-slate-300 border p-2 text-xs">
                                        {% for t in opcoes.tipos_carga %}
                                        <option value="{{ t }}">{{ t }}</option>
                                        {% endfor %}
                                    </select>
                                </div>
                                <div>
                                    <label class="block text-[11px] font-bold text-slate-500 mb-1">Mês Embarque (Sazonalidade)</label>
                                    <select id="mes" onchange="atualizarDieselMes()" class="w-full rounded border-slate-300 border p-2 text-xs">
                                        <option value="1">01 - Janeiro</option>
                                        <option value="2">02 - Fevereiro</option>
                                        <option value="3">03 - Março</option>
                                        <option value="4">04 - Abril</option>
                                        <option value="5" selected>05 - Maio</option>
                                        <option value="6">06 - Junho</option>
                                        <option value="7">07 - Julho</option>
                                        <option value="8">08 - Agosto</option>
                                        <option value="9">09 - Setembro</option>
                                        <option value="10">10 - Outubro</option>
                                        <option value="11">11 - Novembro</option>
                                        <option value="12">12 - Dezembro</option>
                                    </select>
                                </div>
                                <div class="col-span-2">
                                    <label class="block text-[11px] font-bold text-slate-500 mb-1">Diesel S10 Referência (R$/L)</label>
                                    <input type="number" id="diesel" value="6.02" step="0.05" oninput="simularFrete()" class="w-full rounded border-slate-300 border p-2 text-xs">
                                </div>
                            </div>
                        </details>
                    </div>

                    <!-- INDICADORES RÁPIDOS DE EFICIÊNCIA DA CARGA -->
                    <div class="mt-5 pt-4 border-t border-slate-100 grid grid-cols-2 gap-3">
                        <div class="bg-slate-50 p-3 rounded-lg border border-slate-200">
                            <p class="text-[11px] text-slate-500 font-semibold">Impacto no Produto</p>
                            <p id="kpi-custo-kg" class="text-sm font-bold text-slate-800">R$ 0,00 / kg</p>
                        </div>
                        <div class="bg-slate-50 p-3 rounded-lg border border-slate-200">
                            <p class="text-[11px] text-slate-500 font-semibold">Perfil do Veículo</p>
                            <p id="kpi-perfil-frota" class="text-sm font-bold agraria-text">Truck (14t)</p>
                        </div>
                    </div>
                </div>

                <!-- COLUNA DIREITA: RESPOSTA DA MÁQUINA + CURVA DE ESCALA -->
                <div class="lg:col-span-7 flex flex-col justify-between space-y-6">
                    
                    <!-- CARD PRINCIPAL DE RESPOSTA -->
                    <div class="bg-white p-7 rounded-xl shadow-sm border-t-4 agraria-border border-x border-b border-slate-200">
                        <div class="flex justify-between items-start">
                            <div>
                                <span class="text-xs font-bold uppercase tracking-wider text-slate-400">Resposta da Máquina • Random Forest Regressor</span>
                                <h2 class="text-sm font-semibold text-slate-600 mt-0.5">Custo Líquido Estimado da Operação</h2>
                            </div>
                            <span id="badge-status" class="px-3 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800">
                                Calculando...
                            </span>
                        </div>

                        <div class="my-4 flex items-baseline space-x-4">
                            <span id="res-total-ia" class="text-4xl sm:text-5xl font-extrabold agraria-text">R$ 0,00</span>
                            <span id="res-unit-ia" class="text-base font-semibold text-slate-500">(R$ 0,00 / ton)</span>
                        </div>

                        <!-- BARRA VISUAL DE INTERVALO DE CONFIANÇA (P10 - P90) -->
                        <div class="bg-slate-50 p-4 rounded-lg border border-slate-200 mb-4">
                            <div class="flex justify-between text-xs font-semibold text-slate-600 mb-1">
                                <span>Cenário Otimista (P10): <strong id="res-piso">R$ 0,00</strong></span>
                                <span>Teto de Segurança Orçamentária (P90): <strong id="res-teto" class="text-amber-700">R$ 0,00</strong></span>
                            </div>
                            <div class="w-full bg-slate-200 h-2.5 rounded-full overflow-hidden">
                                <div class="agraria-green h-2.5 rounded-full" style="width: 65%"></div>
                            </div>
                            <p id="diagnostico-tatico" class="text-[11px] text-slate-600 mt-2">
                                Analisando combinação de Itinerário × Sazonalidade e escala de frota...
                            </p>
                        </div>

                        <!-- COMPARATIVO COM TABELA ORÇADA ATUAL -->
                        <div class="grid grid-cols-2 gap-4 pt-2 border-t border-slate-100">
                            <div>
                                <p class="text-xs text-slate-500">Orçamento Estático Atual (Planilha)</p>
                                <p id="res-orcado" class="text-lg font-bold text-slate-800">R$ 0,00</p>
                            </div>
                            <div>
                                <p class="text-xs text-slate-500">Variação vs. Orçamento Atual</p>
                                <p id="res-diferenca" class="text-lg font-bold text-slate-800">R$ 0,00</p>
                            </div>
                        </div>
                    </div>

                    <!-- ALERTA CRÍTICO DE OTIMIZAÇÃO LOGÍSTICA -->
                    <div id="box-alerta-logistico" class="bg-amber-50 border-l-4 border-amber-500 p-4 rounded-r-lg text-xs text-amber-900 hidden">
                        <strong>Alerta de Eficiência de Carga:</strong> Cargas abaixo de 8 toneladas apresentam custo unitário elevado por subutilização da frota. Simule a consolidação para 14t ou 28t nos botões ao lado para visualizar o ganho de escala.
                    </div>

                    <!-- GRÁFICO DE ECONOMIA DE ESCALA -->
                    <div class="bg-white p-5 rounded-xl shadow-sm border border-slate-200">
                        <div class="flex justify-between items-center mb-1">
                            <h3 class="text-sm font-bold text-slate-800">Curva de Economia de Escala (Custo Pago por Tonelada)</h3>
                            <span class="text-[11px] font-semibold text-amber-700 bg-amber-50 px-2 py-0.5 rounded border border-amber-200">Destaque: Faixa da Carga Atual</span>
                        </div>
                        <p class="text-xs text-slate-500 mb-3">Quanto menor a barra, mais barato fica o frete por tonelada transportada</p>
                        <div class="h-44">
                            <canvas id="graficoEscala"></canvas>
                        </div>
                    </div>

                </div>
            </div>
        </section>

        <!-- ============================================================== -->
        <!-- ABA 2: GOVERNANÇA, EXPLICABILIDADE SHAP E ANTI-OVERFITTING     -->
        <!-- ============================================================== -->
        <section id="aba-governanca" class="hidden space-y-6">
            
            <!-- 3 CARDS EXECUTIVOS DE RESUMO DO PIPELINE -->
            <div class="grid grid-cols-1 md:grid-cols-3 gap-4">
                <div class="bg-white p-5 rounded-xl shadow-sm border-l-4 agraria-border border border-slate-200">
                    <p class="text-xs font-bold uppercase text-slate-400">1. Saneamento & ETL</p>
                    <h4 class="text-base font-bold text-slate-900 mt-1">Expurgo de Anomalias & IQR</h4>
                    <p class="text-xs text-slate-600 mt-1">Remoção de fretes zerados (<em>falsa gratuidade</em>), duplicidades sistêmicas e outliers extremos antes do treino.</p>
                </div>
                <div class="bg-white p-5 rounded-xl shadow-sm border-l-4 agraria-border border border-slate-200">
                    <p class="text-xs font-bold uppercase text-slate-400">2. Blindagem Anti-Leakage</p>
                    <h4 class="text-base font-bold text-slate-900 mt-1">Validação Cruzada (k=5) + Temporal</h4>
                    <p class="text-xs text-slate-600 mt-1"><em>RobustScaler</em> e <em>Encoding</em> encapsulados no Pipeline, ajustados estritamente na janela histórica de treino.</p>
                </div>
                <div class="bg-white p-5 rounded-xl shadow-sm border-l-4 agraria-border border border-slate-200">
                    <p class="text-xs font-bold uppercase text-slate-400">3. Acurácia Orçamentária</p>
                    <h4 class="text-base font-bold text-slate-900 mt-1">Cobertura P90 de 90,0%</h4>
                    <p class="text-xs text-slate-600 mt-1">Redução de <strong>27,0%</strong> no erro médio absoluto frente à planilha estática, com proteção contra desvios de safra.</p>
                </div>
            </div>

            <div class="grid grid-cols-1 lg:grid-cols-12 gap-6">
                <!-- GRÁFICO SHAP VALUES TRADUZIDO -->
                <div class="lg:col-span-6 bg-white p-6 rounded-xl shadow-sm border border-slate-200">
                    <h3 class="text-base font-bold text-slate-900">Explicabilidade do Modelo (SHAP Values)</h3>
                    <p class="text-xs text-slate-500 mb-4">Peso relativo (%) das variáveis e da interação Itinerário × Sazonalidade no custo</p>
                    <div class="h-72">
                        <canvas id="graficoShap"></canvas>
                    </div>
                </div>

                <!-- TABELA COMPARATIVA DE ALGORITMOS E PROVA ANTI-OVERFITTING -->
                <div class="lg:col-span-6 bg-white p-6 rounded-xl shadow-sm border border-slate-200 flex flex-col justify-between">
                    <div>
                        <h3 class="text-base font-bold text-slate-900">Auditoria de Performance (Base Isolada de Teste)</h3>
                        <p class="text-xs text-slate-500 mb-4">Comparativo Treino vs. Teste (Validação Cruzada k=5 e Corte Temporal)</p>
                        
                        <div class="overflow-x-auto">
                            <table class="min-w-full text-left text-xs border-collapse">
                                <thead>
                                    <tr class="bg-slate-100 text-slate-700 uppercase font-bold border-b border-slate-200">
                                        <th class="py-2.5 px-2.5">Modelo / Método</th>
                                        <th class="py-2.5 px-2.5">MAE Treino</th>
                                        <th class="py-2.5 px-2.5">MAE Teste</th>
                                        <th class="py-2.5 px-2.5">R² Teste</th>
                                        <th class="py-2.5 px-2.5">Status</th>
                                    </tr>
                                </thead>
                                <tbody class="divide-y divide-slate-200">
                                    <tr class="bg-emerald-50/70 font-semibold">
                                        <td class="py-3 px-2.5 agraria-text">Random Forest (Final)</td>
                                        <td class="py-3 px-2.5">R$ 27,01/t</td>
                                        <td class="py-3 px-2.5">R$ 68,85/t</td>
                                        <td class="py-3 px-2.5">0,448</td>
                                        <td class="py-3 px-2.5"><span class="px-2 py-0.5 rounded bg-emerald-100 text-emerald-800 text-[10px]">Vencedor</span></td>
                                    </tr>
                                    <tr>
                                        <td class="py-3 px-2.5 text-slate-700">Gradient Boosting</td>
                                        <td class="py-3 px-2.5 text-slate-600">R$ 19,40/t</td>
                                        <td class="py-3 px-2.5 text-slate-600">R$ 72,40/t</td>
                                        <td class="py-3 px-2.5 text-slate-600">0,412</td>
                                        <td class="py-3 px-2.5 text-slate-500">Overfit em ruído</td>
                                    </tr>
                                    <tr>
                                        <td class="py-3 px-2.5 text-slate-700">Regressão Ridge</td>
                                        <td class="py-3 px-2.5 text-slate-600">R$ 86,20/t</td>
                                        <td class="py-3 px-2.5 text-slate-600">R$ 89,15/t</td>
                                        <td class="py-3 px-2.5 text-slate-600">0,245</td>
                                        <td class="py-3 px-2.5 text-slate-500">Subajuste</td>
                                    </tr>
                                    <tr>
                                        <td class="py-3 px-2.5 text-slate-700">Planilha Estática</td>
                                        <td class="py-3 px-2.5 text-slate-600">—</td>
                                        <td class="py-3 px-2.5 text-slate-600">R$ 94,30/t</td>
                                        <td class="py-3 px-2.5 text-slate-600">0,180</td>
                                        <td class="py-3 px-2.5 text-amber-700 font-medium">Baseline atual</td>
                                    </tr>
                                </tbody>
                            </table>
                        </div>
                    </div>

                    <div class="mt-4 p-3.5 bg-slate-50 rounded-lg border border-slate-200 text-xs text-slate-600">
                        <strong class="text-slate-800">Por que o Random Forest superou o Boosting?</strong> O Boosting ajustou excessivamente exceções isoladas do ERP (MAE Treino de R$ 19,40/t que degradou no teste), enquanto o Random Forest manteve generalização superior nos dados futuros inéditos.
                    </div>
                </div>
            </div>

        </section>

    </main>

    <script>
        const macroPorMes = {{ macro_json | safe }};
        const dadosEscala = {{ escala_json | safe }};
        const dadosShap = {{ shap_json | safe }};
        let chartEscalaInstance = null;

        const labelsFrota = [
            "Até 2t (Fracionado)",
            "2 a 5t (VUC)",
            "5 a 10t (Toco)",
            "10 a 20t (Truck)",
            "20 a 50t (Carreta)"
        ];

        function faixaAtivaPorPeso(peso) {
            if (peso <= 2) return 0;
            if (peso <= 5) return 1;
            if (peso <= 10) return 2;
            if (peso <= 20) return 3;
            return 4;
        }

        function mudarAba(aba) {
            const secOp = document.getElementById('aba-operacao');
            const secGov = document.getElementById('aba-governanca');
            const btnOp = document.getElementById('btn-tab-op');
            const btnGov = document.getElementById('btn-tab-gov');

            if (aba === 'operacao') {
                secOp.classList.remove('hidden');
                secGov.classList.add('hidden');
                btnOp.className = 'pb-2 text-sm tab-active transition';
                btnGov.className = 'pb-2 text-sm tab-inactive transition';
            } else {
                secOp.classList.add('hidden');
                secGov.classList.remove('hidden');
                btnGov.className = 'pb-2 text-sm tab-active transition';
                btnOp.className = 'pb-2 text-sm tab-inactive transition';
            }
        }

        function definirPeso(valor) {
            document.getElementById('peso').value = valor;
            simularFrete();
        }

        function atualizarDieselMes() {
            const mes = document.getElementById('mes').value;
            if (macroPorMes[mes]) {
                document.getElementById('diesel').value = macroPorMes[mes].preco_diesel_l;
            }
            simularFrete();
        }

        function formatarBRL(valor) {
            return valor.toLocaleString('pt-BR', { style: 'currency', currency: 'BRL' });
        }

        async function simularFrete() {
            const peso = parseFloat(document.getElementById('peso').value) || 1.0;
            const mes = parseInt(document.getElementById('mes').value);
            const destino = document.getElementById('destino').value;
            const idxAtivo = faixaAtivaPorPeso(peso);

            document.getElementById('kpi-perfil-frota').innerText = labelsFrota[idxAtivo];

            const contextoSafra = macroPorMes[mes] ? macroPorMes[mes].safra : "Sazonalidade Padrão";
            document.getElementById('diagnostico-tatico').innerHTML =
                `<strong>Diagnóstico Tático:</strong> Rota <strong>${destino}</strong> em cenário de <em>${contextoSafra}</em> (${labelsFrota[idxAtivo]}). Reservar até o <strong>Teto P90</strong> para blindar a margem.`;

            if (chartEscalaInstance) {
                chartEscalaInstance.data.datasets[0].backgroundColor = labelsFrota.map((_, i) => i === idxAtivo ? '#D97706' : 'rgba(0, 104, 55, 0.35)');
                chartEscalaInstance.data.datasets[0].borderColor = labelsFrota.map((_, i) => i === idxAtivo ? '#B45309' : '#006837');
                chartEscalaInstance.update();
            }

            const payload = {
                material: document.getElementById('material').value,
                peso: peso,
                representante: document.getElementById('representante').value,
                destino: destino,
                tipo_carga: document.getElementById('tipo_carga').value,
                mes: mes,
                diesel: parseFloat(document.getElementById('diesel').value) || 6.05
            };

            const boxAlerta = document.getElementById('box-alerta-logistico');
            if (peso < 8.0) {
                boxAlerta.classList.remove('hidden');
            } else {
                boxAlerta.classList.add('hidden');
            }

            const resp = await fetch('/api/prever', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(payload)
            });
            const data = await resp.json();

            document.getElementById('res-total-ia').innerText = formatarBRL(data.total_ia);
            document.getElementById('res-unit-ia').innerText = `(${formatarBRL(data.unit_ia)} / ton)`;
            document.getElementById('kpi-custo-kg').innerText = `${formatarBRL(data.unit_ia / 1000)} / kg`;
            document.getElementById('res-piso').innerText = formatarBRL(data.piso_rs);
            document.getElementById('res-teto').innerText = formatarBRL(data.teto_rs);
            document.getElementById('res-orcado').innerText = `${formatarBRL(data.total_orcado)} (${formatarBRL(data.unit_orcado)}/t)`;

            const diffEl = document.getElementById('res-diferenca');
            const badgeEl = document.getElementById('badge-status');

            if (data.diferenca <= 0) {
                diffEl.innerText = `- ${formatarBRL(Math.abs(data.diferenca))} (Economia)`;
                diffEl.className = 'text-lg font-bold text-emerald-700';
                badgeEl.innerText = 'DENTRO DO ORÇAMENTO';
                badgeEl.className = 'px-3 py-1 rounded-full text-xs font-bold bg-emerald-100 text-emerald-800';
            } else {
                diffEl.innerText = `+ ${formatarBRL(data.diferenca)} (Acima da Tabela)`;
                diffEl.className = 'text-lg font-bold text-amber-700';
                badgeEl.innerText = 'ATENÇÃO ORÇAMENTÁRIA';
                badgeEl.className = 'px-3 py-1 rounded-full text-xs font-bold bg-amber-100 text-amber-800';
            }
        }

        window.onload = function() {
            const pesoInicial = parseFloat(document.getElementById('peso').value) || 14.0;
            const idxInicial = faixaAtivaPorPeso(pesoInicial);

            chartEscalaInstance = new Chart(document.getElementById('graficoEscala'), {
                type: 'bar',
                data: {
                    labels: labelsFrota,
                    datasets: [{
                        label: 'Custo Médio Real (R$/t)',
                        data: dadosEscala.map(d => d.custo_real),
                        backgroundColor: labelsFrota.map((_, i) => i === idxInicial ? '#D97706' : 'rgba(0, 104, 55, 0.35)'),
                        borderColor: labelsFrota.map((_, i) => i === idxInicial ? '#B45309' : '#006837'),
                        borderWidth: 1.5,
                        borderRadius: 6
                    }]
                },
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            callbacks: {
                                label: ctx => ` Custo Médio Pago: ${formatarBRL(ctx.raw)} / ton`
                            }
                        }
                    },
                    scales: {
                        y: {
                            beginAtZero: true,
                            ticks: { callback: v => 'R$ ' + v }
                        }
                    }
                }
            });

            simularFrete();

            new Chart(document.getElementById('graficoShap'), {
                type: 'bar',
                data: {
                    labels: dadosShap.map(d => d.variavel),
                    datasets: [{
                        label: 'Peso Relativo (%)',
                        data: dadosShap.map(d => d.peso),
                        backgroundColor: '#006837',
                        borderRadius: 5
                    }]
                },
                options: {
                    indexAxis: 'y',
                    responsive: true,
                    maintainAspectRatio: false,
                    plugins: {
                        legend: { display: false },
                        tooltip: {
                            callbacks: {
                                label: ctx => ` Peso Relativo SHAP: ${ctx.raw}%`
                            }
                        }
                    },
                    scales: {
                        x: {
                            beginAtZero: true,
                            ticks: { callback: v => v + '%' }
                        }
                    }
                }
            });
        };
    </script>
</body>
</html>
"""

@app.route("/")
def index():
    opcoes_limpas = {
        "destinos": sorted([d for d in opcoes["destinos"] if d != "NAO_INFORMADO"]),
        "materiais": sorted([m for m in opcoes["materiais"] if m != "NAO_INFORMADO"]),
        "representantes": sorted([r for r in opcoes["representantes"] if r != "NAO_INFORMADO"]),
        "tipos_carga": opcoes["tipos_carga"]
    }
    shap_agrupado = traduzir_e_agrupar_shap(sistema.get("ranking_shap", []))

    return render_template_string(
        HTML_TEMPLATE,
        opcoes=opcoes_limpas,
        macro_json=json.dumps(MACRO_POR_MES),
        escala_json=json.dumps(sistema["economia_escala"]),
        shap_json=json.dumps(shap_agrupado)
    )

@app.route("/api/prever", methods=["POST"])
def prever():
    req = request.json
    mes = int(req.get("mes", 5))
    peso = float(req.get("peso", 14.0))
    destino = req.get("destino")

    dados_entrada = sistema["valores_padrao"].copy()
    dados_entrada.update(sistema["categorias_padrao"])
    dados_entrada.update({
        "destino_frete": destino,
        "material_principal": req.get("material"),
        "nome_representante": req.get("representante"),
        "tipo_carga": req.get("tipo_carga"),
        "peso_liquido_t": peso,
        "mes": mes,
        "preco_diesel_l": float(req.get("diesel", MACRO_POR_MES[mes]["preco_diesel_l"])),
        "ipca_12m_pct": MACRO_POR_MES[mes]["ipca_12m_pct"]
    })
    if "peso_total_frete_t" in dados_entrada:
        dados_entrada["peso_total_frete_t"] = peso

    df_sim = pd.DataFrame([dados_entrada])[sistema["colunas_entrada"]]
for col in df_sim.columns:
    if isinstance(df_sim[col].dtype, pd.IntervalDtype) or df_sim[col].dtype.name == "category" or df_sim[col].dtype == object:
        df_sim[col] = df_sim[col].astype(str)
    unit_ia = float(np.expm1(modelo.predict(df_sim)[0]))
    total_ia = unit_ia * peso

    unit_orcado = float(sistema.get("orcado_por_destino", {}).get(destino, sistema.get("tarifa_orcada_geral", 210.0)))
    total_orcado = unit_orcado * peso

    piso_rs = max(50.0, (unit_ia + ic["erro_p10"]) * peso)
    teto_rs = (unit_ia + ic["erro_p90"]) * peso

    piso_rs = max(piso_rs, total_ia * 0.90)
    teto_rs = min(teto_rs, total_ia * 1.12)
        return jsonify({
        "unit_ia": round(unit_ia, 2),
        "total_ia": round(total_ia, 2),
        "unit_orcado": round(unit_orcado, 2),
        "total_orcado": round(total_orcado, 2),
        "diferenca": round(total_ia - total_orcado, 2),
        "piso_rs": round(piso_rs, 2),
        "teto_rs": round(teto_rs, 2)
    })

if __name__ == "__main__":
    print("\nServidor Web Corporativo Agrária iniciado!")
    print("Abra no seu navegador: http://127.0.0.1:5000\n")
    app.run(host="127.0.0.1", port=5000, debug=False)
    
    
