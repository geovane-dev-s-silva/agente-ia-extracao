# ===== MIGRAÇÃO PARA RETORNO DUPLO =====
# Versão modificada para retornar tanto o texto tratado quanto a resposta bruta (raw_response) do Gemini
# Com correções para problemas de limite de tamanho e tratamento de erros

import os
import base64
import logging
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage
from dotenv import load_dotenv
import re

# Configuração avançada do logger
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(name)s - %(message)s",
)
logger = logging.getLogger("GeminiCaller")
logger.setLevel(logging.DEBUG)

load_dotenv()  # Carrega variáveis do .env

# Limite máximo de tamanho para arquivos (em MB)
MAX_FILE_SIZE_MB = 10


def clean_csv_content(content: bytes) -> bytes:
    """Remove caracteres não-ASCII e problemas comuns em CSVs"""
    try:
        # Decodificar, remover caracteres problemáticos e recodificar
        decoded = content.decode("utf-8", errors="replace")
        cleaned = re.sub(r"[^\x00-\x7F]+", " ", decoded)  # Remove caracteres não-ASCII
        cleaned = re.sub(r"\r\n", "\n", cleaned)  # Normaliza quebras de linha
        return cleaned.encode("utf-8")
    except Exception as e:
        logger.error(f"Erro ao limpar CSV: {str(e)}")
        return content


def call_gemini(pergunta: str) -> dict:
    logger.info("Iniciando chamada ao Gemini via LangChain")
    try:
        logger.info(f"Pergunta recebida: '{pergunta}'")

        gemini_api_key = os.environ.get("GOOGLE_API_KEY")
        if not gemini_api_key:
            logger.critical("GOOGLE_API_KEY não encontrada nas variáveis de ambiente!")
            return {"erro": "Chave API não configurada", "status": "critical"}

        # ===== Configuração do modelo Gemini via LangChain =====
        llm = ChatGoogleGenerativeAI(
            model="gemini-1.5-flash-latest",  # Modelo mais recente
            google_api_key=gemini_api_key,
            temperature=0.3,  # Mais determinístico
            max_output_tokens=4096,  # Aumentado para respostas mais completas
            timeout=120,  # Timeout aumentado
        )

        # ===== Leitura dos arquivos CSV =====
        caminho_arquivo1 = "data/202401_NFs_Cabecalho.csv"
        caminho_arquivo2 = "data/202401_NFs_Itens.csv"

        logger.info(f"Verificando arquivos: {caminho_arquivo1}, {caminho_arquivo2}")

        # Verificar existência dos arquivos
        if not os.path.exists(caminho_arquivo1):
            logger.error(f"Arquivo não encontrado: {caminho_arquivo1}")
            return {
                "erro": f"Arquivo {caminho_arquivo1} não encontrado",
                "status": "error",
            }

        if not os.path.exists(caminho_arquivo2):
            logger.error(f"Arquivo não encontrado: {caminho_arquivo2}")
            return {
                "erro": f"Arquivo {caminho_arquivo2} não encontrado",
                "status": "error",
            }

        # Verificar tamanho dos arquivos
        file1_size = os.path.getsize(caminho_arquivo1) / (1024 * 1024)  # em MB
        file2_size = os.path.getsize(caminho_arquivo2) / (1024 * 1024)

        if file1_size > MAX_FILE_SIZE_MB or file2_size > MAX_FILE_SIZE_MB:
            logger.error(
                f"Arquivo excede tamanho máximo ({MAX_FILE_SIZE_MB}MB): "
                f"{caminho_arquivo1} ({file1_size:.2f}MB), {caminho_arquivo2} ({file2_size:.2f}MB)"
            )
            return {
                "erro": f"Arquivo muito grande (limite: {MAX_FILE_SIZE_MB}MB)",
                "status": "error",
            }

        # Ler e pré-processar arquivos
        with open(caminho_arquivo1, "rb") as f1:
            dados_cabecalho = clean_csv_content(f1.read())

        with open(caminho_arquivo2, "rb") as f2:
            dados_itens = clean_csv_content(f2.read())

        # ===== Codificação dos CSVs em Base64 =====
        base64_cabecalho = base64.b64encode(dados_cabecalho).decode("utf-8")
        base64_itens = base64.b64encode(dados_itens).decode("utf-8")

        # ===== Prompt do sistema com orientações de resposta =====
        system_prompt = """
        Você é um especialista em análise de notas fiscais. Siga estas regras:
        
        1. Responda APENAS com base nos dados fornecidos
        2. Formate valores monetários como R$ 1.234,56
        3. Use emojis relevantes para tornar a resposta amigável
        4. Se não encontrar dados suficientes, responda: "Não encontrei informações suficientes"
        5. Nunca mencione que é uma IA, sobre os arquivos ou o processo técnico
        6. Mantenha a resposta curta, direta e em português brasileiro
        7. Inclua números e dados específicos sempre que possível
        8. Para perguntas complexas, dê uma resposta resumida com os principais insights
        9. Se a pergunta for irrelevante ou fora do contexto, responda educadamente
        """

        # ===== Construção da mensagem composta =====
        message_content = [
            {
                "type": "text",
                "text": (
                    f"Instruções do Sistema:\n{system_prompt}\n\n"
                    f"Contexto: Você está analisando dados de notas fiscais\n"
                    f"Arquivos disponíveis: Cabecalho_NFs.csv (dados principais) e Itens_NFs.csv (detalhes dos itens)\n\n"
                    f"Pergunta do usuário: {pergunta}"
                ),
            },
            {
                "type": "media",
                "mime_type": "text/csv",
                "data": base64_cabecalho,
                "metadata": {"filename": "Cabecalho_NFs.csv"},
            },
            {
                "type": "media",
                "mime_type": "text/csv",
                "data": base64_itens,
                "metadata": {"filename": "Itens_NFs.csv"},
            },
        ]

        # ===== Criação da mensagem para o LLM =====
        message = HumanMessage(content=message_content)

        # ===== Invoca o modelo Gemini =====
        logger.info("Enviando requisição para o Gemini...")
        resposta = llm.invoke([message])
        logger.debug(f"Resposta bruta recebida: {resposta}")

        # ===== Tratamento da resposta =====
        if not resposta or not resposta.content:
            logger.error("Resposta vazia recebida do Gemini")
            return {
                "erro": "O Gemini retornou uma resposta vazia",
                "raw_response": str(resposta),
                "status": "error",
            }

        # Limpeza básica da resposta
        texto_resposta = resposta.content.strip()
        if texto_resposta.startswith("**") and texto_resposta.endswith("**"):
            texto_resposta = texto_resposta[2:-2].strip()

        # Verificar se a resposta contém erros conhecidos
        error_patterns = [
            "I cannot answer",
            "not supported",
            "not provided",
            "não posso",
            "não consigo",
            "limitação",
        ]

        if any(pattern in texto_resposta.lower() for pattern in error_patterns):
            logger.warning(f"Resposta contém possível erro: {texto_resposta[:100]}...")
            return {
                "texto": "🤖 Não consegui processar sua pergunta com os dados disponíveis. Tente reformular ou perguntar algo diferente.",
                "raw_response": str(resposta),
                "status": "partial",
            }

        # ===== Retorna tanto o texto tratado quanto a resposta bruta =====
        return {
            "texto": texto_resposta,
            "raw_response": str(resposta),
            "status": "success",
        }

    except Exception as e:
        logger.exception(f"Erro crítico na chamada do Gemini: {str(e)}")
        return {"erro": f"Falha no serviço: {str(e)}", "status": "critical"}
