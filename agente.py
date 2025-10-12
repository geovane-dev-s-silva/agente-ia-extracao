"""
Nome do arquivo: agente.py
Autor: Alquimistas Digitais
Data: 10/06/2025
Versão: 2.0 (com correções para limitações do Pandas e problemas no Gemini)
"""

from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import zipfile
import pandas as pd
from typing import List, Dict, Any
import logging
import threading
import time
import base64
from dotenv import load_dotenv
from functools import lru_cache

load_dotenv()
from call_gemini_lang_chain import call_gemini

# Suprimir warnings
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=pd.errors.DtypeWarning)

# Configuração de logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
    handlers=[logging.StreamHandler()],
)
logger = logging.getLogger("NFAgent")
logger.setLevel(logging.DEBUG)

app = Flask(__name__)
CORS(
    app,
    resources={
        r"/api/*": {
            "origins": ["http://localhost:8501"],
            "methods": ["GET", "POST"],
        }
    },
)

"""
 Alquimistas Digitais - Análise Inteligente de Notas Fiscais

 Versão 2.0 com correções para:
 - Limitações na análise com Pandas
 - Problemas de resposta do Gemini
 - Tratamento de erros
"""


class NFAnalysisAgent:
    """Agente de IA para análise de Notas Fiscais com tratamento aprimorado de erros"""

    def __init__(self, gemini_api_key: str):
        self.gemini_api_key = gemini_api_key
        self.df_cabecalho = None
        self.df_itens = None
        self.df_combined = None
        self.is_ready = False
        self.data_load_time = 0

    def extract_zip_files(self, zip_path: str, extract_to: str = "./data/") -> tuple:
        """Extrai arquivos CSV do ZIP com tratamento robusto de erros"""
        logger.info(f"Extraindo arquivos ZIP: {zip_path} -> {extract_to}")

        try:
            os.makedirs(extract_to, exist_ok=True)

            if not os.path.exists(zip_path):
                logger.error(f"Arquivo ZIP não encontrado: {zip_path}")
                return None, None

            with zipfile.ZipFile(zip_path, "r") as zip_ref:
                zip_ref.extractall(extract_to)
                extracted_files = zip_ref.namelist()

            logger.info(f"Arquivos extraídos: {len(extracted_files)} arquivos")

            cabecalho_file = None
            itens_file = None

            for file in extracted_files:
                full_path = os.path.join(extract_to, file)
                if "Cabecalho" in file or "cabecalho" in file:
                    cabecalho_file = full_path
                elif "Itens" in file or "itens" in file:
                    itens_file = full_path

            if not cabecalho_file or not itens_file:
                logger.error(
                    "Não foi possível localizar arquivos Cabecalho e Itens no ZIP"
                )

            return cabecalho_file, itens_file

        except Exception as e:
            logger.exception(f"Erro crítico ao extrair ZIP: {e}")
            return None, None

    def load_csv_files(self, cabecalho_path: str, itens_path: str) -> bool:
        """Carrega arquivos CSV com tratamento de tipos de dados e validação"""
        logger.info(f"Carregando CSVs: {cabecalho_path}, {itens_path}")

        if not cabecalho_path or not itens_path:
            logger.error("Caminhos inválidos fornecidos")
            return False

        start_time = time.time()

        try:
            # Carregar com tipos específicos e conversão de datas
            self.df_cabecalho = pd.read_csv(
                cabecalho_path,
                dtype={
                    "CHAVE DE ACESSO": str,
                    "CNPJ EMITENTE": str,
                    "CNPJ DESTINATARIO": str,
                    "VALOR NOTA FISCAL": float,
                },
                parse_dates=["DATA EMISSÃO"],
                dayfirst=True,
            )

            self.df_itens = pd.read_csv(
                itens_path,
                dtype={
                    "CHAVE DE ACESSO": str,
                    "QUANTIDADE": float,
                    "VALOR UNITÁRIO": float,
                    "VALOR TOTAL": float,
                },
            )

            # Limpar nomes das colunas
            self.df_cabecalho.columns = self.df_cabecalho.columns.str.strip()
            self.df_itens.columns = self.df_itens.columns.str.strip()

            logger.info(
                f"Cabeçalho: {self.df_cabecalho.shape[0]} registros, {self.df_cabecalho.shape[1]} colunas"
            )
            logger.info(
                f"Itens: {self.df_itens.shape[0]} registros, {self.df_itens.shape[1]} colunas"
            )

            # Criar DataFrame combinado
            self.df_combined = pd.merge(
                self.df_cabecalho,
                self.df_itens,
                on="CHAVE DE ACESSO",
                how="inner",
                suffixes=("_cab", "_item"),
            )

            logger.info(f"DataFrame combinado: {self.df_combined.shape[0]} registros")

            self.is_ready = True
            self.data_load_time = time.time() - start_time
            logger.info(f"Dados carregados em {self.data_load_time:.2f} segundos")
            return True

        except Exception as e:
            logger.exception(f"Erro crítico ao carregar CSVs: {e}")
            self.is_ready = False
            return False

    def get_data_summary(self) -> dict:
        """Retorna resumo dos dados em formato JSON com tratamento robusto"""
        if not self.is_ready or self.df_cabecalho is None:
            return {"error": "Dados não carregados"}

        try:
            # Estatísticas financeiras
            valor_total = float(self.df_cabecalho["VALOR NOTA FISCAL"].sum())
            valor_medio = float(self.df_cabecalho["VALOR NOTA FISCAL"].mean())
            maior_nota = float(self.df_cabecalho["VALOR NOTA FISCAL"].max())

            # Período
            data_min = self.df_cabecalho["DATA EMISSÃO"].min().strftime("%Y-%m-%d")
            data_max = self.df_cabecalho["DATA EMISSÃO"].max().strftime("%Y-%m-%d")

            # Principais fornecedores
            top_fornecedores = (
                self.df_cabecalho.groupby("RAZÃO SOCIAL EMITENTE")["VALOR NOTA FISCAL"]
                .sum()
                .sort_values(ascending=False)
                .head(5)
            )
            principais_fornecedores = top_fornecedores.to_dict()

            return {
                "total_notas": int(self.df_cabecalho.shape[0]),
                "total_itens": int(self.df_itens.shape[0]),
                "estatisticas_financeiras": {
                    "valor_total": valor_total,
                    "valor_medio": valor_medio,
                    "maior_nota": maior_nota,
                },
                "periodo": {"inicio": data_min, "fim": data_max},
                "principais_fornecedores": principais_fornecedores,
                "load_time": self.data_load_time,
            }

        except Exception as e:
            logger.error(f"Erro ao gerar resumo: {e}")
            return {"error": str(e)}

    def execute_pandas_analysis(self, question: str) -> str:
        """Executa análise direta com pandas com mais casos e tratamento de tipos"""
        if not self.is_ready:
            return None

        try:
            question_lower = question.lower()

            # Garantir tipos numéricos
            if "VALOR NOTA FISCAL" in self.df_cabecalho:
                self.df_cabecalho["VALOR NOTA FISCAL"] = pd.to_numeric(
                    self.df_cabecalho["VALOR NOTA FISCAL"], errors="coerce"
                )

            if "QUANTIDADE" in self.df_itens:
                self.df_itens["QUANTIDADE"] = pd.to_numeric(
                    self.df_itens["QUANTIDADE"], errors="coerce"
                )

            # Casos adicionais de análise
            if "maior montante" in question_lower or (
                "fornecedor" in question_lower and "maior" in question_lower
            ):
                fornecedor_montante = (
                    self.df_cabecalho.groupby("RAZÃO SOCIAL EMITENTE")[
                        "VALOR NOTA FISCAL"
                    ]
                    .sum()
                    .sort_values(ascending=False)
                )
                maior_fornecedor = fornecedor_montante.index[0]
                maior_valor = fornecedor_montante.iloc[0]
                return f"🏆 O fornecedor com maior montante é: **{maior_fornecedor}** com R$ {maior_valor:,.2f}"

            elif "produto" in question_lower and "mais vendido" in question_lower:
                produto_vendido = (
                    self.df_itens.groupby("DESCRIÇÃO DO PRODUTO/SERVIÇO")["QUANTIDADE"]
                    .sum()
                    .sort_values(ascending=False)
                )
                produto_top = produto_vendido.index[0]
                quantidade = produto_vendido.iloc[0]
                return f"📦 O produto mais vendido é: **{produto_top}** com {quantidade:.0f} unidades"

            elif "estado" in question_lower or "uf" in question_lower:
                estados_emitente = (
                    self.df_cabecalho["UF EMITENTE"].value_counts().head(5)
                )
                result = "📍 Estados com mais emissões:\n"
                for estado, count in estados_emitente.items():
                    result += f"• {estado}: {count} notas\n"
                return result.strip()

            elif (
                "maiores notas" in question_lower or "maiores valores" in question_lower
            ):
                maiores_notas = self.df_cabecalho.nlargest(10, "VALOR NOTA FISCAL")[
                    ["RAZÃO SOCIAL EMITENTE", "VALOR NOTA FISCAL"]
                ]
                result = "💰 As 10 maiores notas fiscais:\n"
                for idx, row in maiores_notas.iterrows():
                    result += f"• {row['RAZÃO SOCIAL EMITENTE']}: R$ {row['VALOR NOTA FISCAL']:,.2f}\n"
                return result.strip()

            # Novos casos adicionados
            elif "valor médio" in question_lower or "média de valor" in question_lower:
                avg = self.df_cabecalho["VALOR NOTA FISCAL"].mean()
                return f"📊 O valor médio das notas é R$ {avg:,.2f}"

            elif "total de itens" in question_lower:
                total_itens = self.df_itens["QUANTIDADE"].sum()
                return f"🧮 Total de itens: {total_itens:,}"

            elif "mês" in question_lower or "mes" in question_lower:
                if "DATA EMISSÃO" in self.df_cabecalho:
                    monthly = self.df_cabecalho.groupby(
                        self.df_cabecalho["DATA EMISSÃO"].dt.month
                    )["VALOR NOTA FISCAL"].sum()

                    result = "📅 Valor por mês:\n"
                    for month, total in monthly.items():
                        result += f"• Mês {month}: R$ {total:,.2f}\n"
                    return result.strip()
                else:
                    return None

            elif "categoria" in question_lower or "produtos por" in question_lower:
                if "CATEGORIA" in self.df_itens:
                    categorias = self.df_itens.groupby("CATEGORIA")["QUANTIDADE"].sum()
                    result = "🏷️ Produtos por categoria:\n"
                    for cat, qtd in categorias.items():
                        result += f"• {cat}: {qtd:,} unidades\n"
                    return result.strip()
                else:
                    return None

            elif "fornecedor" in question_lower and "notas" in question_lower:
                fornecedores = (
                    self.df_cabecalho["RAZÃO SOCIAL EMITENTE"].value_counts().head(5)
                )
                result = "🏢 Fornecedores com mais notas:\n"
                for forn, count in fornecedores.items():
                    result += f"• {forn}: {count} notas\n"
                return result.strip()

            else:
                return None

        except Exception as e:
            logger.error(f"Erro na análise pandas: {e}")
            return None

    @lru_cache(maxsize=100)
    def query(self, question: str) -> dict:
        """
        Processa uma pergunta com sistema híbrido (Pandas + Gemini)
        com tratamento robusto de erros e fallback
        """
        if not self.is_ready:
            return {
                "status": "error",
                "response": "Agente não está pronto",
                "source": "system",
            }

        start_time = time.time()
        logger.info(f"Processando pergunta: '{question}'")

        try:
            # Primeiro tenta análise direta com pandas
            pandas_result = self.execute_pandas_analysis(question)
            if pandas_result:
                logger.info(f"Resposta via Pandas ({time.time()-start_time:.2f}s)")
                return {
                    "status": "success",
                    "response": pandas_result,
                    "source": "pandas",
                    "response_time": time.time() - start_time,
                }

            # Se Pandas não conseguiu, tenta Gemini
            logger.info("Consultando Gemini...")
            resultado_gemini = call_gemini(question)
            gemini_time = time.time() - start_time

            # Tratamento robusto da resposta do Gemini
            if resultado_gemini.get("status") == "critical":
                logger.error("Erro crítico no Gemini")
                return {
                    "status": "error",
                    "response": "⚠️ Serviço de IA temporariamente indisponível",
                    "source": "system",
                    "response_time": gemini_time,
                }

            elif resultado_gemini.get("erro"):
                logger.warning(f"Erro do Gemini: {resultado_gemini['erro']}")
                return {
                    "status": "error",
                    "response": f"❌ {resultado_gemini['erro']}",
                    "source": "gemini",
                    "response_time": gemini_time,
                }

            elif not resultado_gemini.get("texto"):
                logger.warning("Gemini retornou resposta vazia")
                return {
                    "status": "error",
                    "response": "🤖 Não consegui entender sua pergunta",
                    "source": "gemini",
                    "response_time": gemini_time,
                }

            # Sucesso com Gemini
            logger.info(f"Resposta via Gemini ({gemini_time:.2f}s)")
            return {
                "status": "success",
                "response": resultado_gemini["texto"],
                "source": "gemini",
                "response_time": gemini_time,
            }

        except Exception as e:
            logger.exception(f"Falha crítica ao processar pergunta: {str(e)}")
            return {
                "status": "error",
                "response": "⛔ Erro interno no sistema",
                "source": "system",
                "response_time": time.time() - start_time,
            }


# Instância global do agente
nf_agent = None
agent_loading = False


def initialize_agent():
    """Inicializa o agente em background com busca robusta de arquivos"""
    global nf_agent, agent_loading

    if agent_loading:
        logger.warning("Agente já está sendo carregado")
        return

    agent_loading = True
    logger.info("Iniciando carregamento do agente...")

    try:
        # Verificar API key
        api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            logger.critical("GOOGLE_API_KEY não configurada!")
            agent_loading = False
            return

        # Busca robusta do arquivo ZIP
        logger.info("Procurando arquivo ZIP...")
        zip_paths = [
            "202401_NFs.zip",
            "data/202401_NFs.zip",
            "./data/202401_NFs.zip",
            "/app/data/202401_NFs.zip",  # Para Docker
            os.path.join(os.getcwd(), "202401_NFs.zip"),
        ]

        zip_path = None
        for path in zip_paths:
            if os.path.exists(path):
                zip_path = path
                logger.info(f"Arquivo ZIP encontrado em: {zip_path}")
                break

        if not zip_path:
            logger.error(
                "Arquivo ZIP das NFs não encontrado em nenhum local conhecido!"
            )
            agent_loading = False
            return

        # Inicializar agente
        nf_agent = NFAnalysisAgent(api_key)

        # Extrair e carregar dados
        cabecalho_path, itens_path = nf_agent.extract_zip_files(zip_path, "./data/")
        if not cabecalho_path or not itens_path:
            logger.error("Erro ao extrair arquivos do ZIP")
            agent_loading = False
            return

        if not nf_agent.load_csv_files(cabecalho_path, itens_path):
            logger.error("Erro ao carregar arquivos CSV")
            agent_loading = False
            return

        logger.info("Agente carregado com sucesso!")

    except Exception as e:
        logger.exception(f"Erro crítico ao inicializar agente: {e}")
    finally:
        agent_loading = False


# Inicializar agente ao startar o servidor
threading.Thread(target=initialize_agent, daemon=True).start()

# ========== ROTAS DA API ==========


@app.route("/api/health", methods=["GET"])
def health_check():
    """Verifica status da API e do agente"""
    return jsonify(
        {
            "status": "ok",
            "agent_ready": nf_agent is not None and nf_agent.is_ready,
            "agent_loading": agent_loading,
            "timestamp": time.time(),
        }
    )


@app.route("/api/summary", methods=["GET"])
def get_summary():
    """Retorna resumo dos dados"""
    if not nf_agent or not nf_agent.is_ready:
        return jsonify({"error": "Agente não está pronto"}), 503

    summary = nf_agent.get_data_summary()
    if "error" in summary:
        return jsonify(summary), 500

    return jsonify(summary)


@app.route("/api/query", methods=["POST"])
def process_query():
    """Processa pergunta do usuário com tratamento robusto"""
    if not nf_agent or not nf_agent.is_ready:
        return (
            jsonify(
                {
                    "status": "error",
                    "error": "Agente não está pronto. Aguarde o carregamento dos dados.",
                }
            ),
            503,
        )

    data = request.get_json()
    if not data or "question" not in data:
        return jsonify({"status": "error", "error": "Pergunta não fornecida"}), 400

    question = data["question"].strip()
    if not question:
        return jsonify({"status": "error", "error": "Pergunta vazia"}), 400

    try:
        logger.info(f"Processando pergunta: {question}")
        response = nf_agent.query(question)
        return jsonify(response)

    except Exception as e:
        logger.error(f"Erro ao processar pergunta: {e}")
        return jsonify({"status": "error", "error": str(e)}), 500


@app.route("/api/reload", methods=["POST"])
def reload_agent():
    """Recarrega o agente"""
    threading.Thread(target=initialize_agent, daemon=True).start()
    return jsonify({"status": "reloading"})


if __name__ == "__main__":
    print("🚀 Iniciando servidor backend...")
    print("📡 API disponível em: http://localhost:5000")
    print("🔧 Health check: http://localhost:5000/api/health")
    print("📊 Resumo: http://localhost:5000/api/summary")
    print("💬 Query: POST http://localhost:5000/api/query")

    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False, threaded=True)
