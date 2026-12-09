import logging
import os
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request, BackgroundTasks
from telegram import Update, Bot
from telegram.ext import Application, MessageHandler, CommandHandler, filters, ContextTypes

from config import settings
from utils import humanized_send_message, extract_text_from_pdf
from ai_service import AgriculturalAgent, process_pdf_for_admin, ask_pdf_for_user

# Configuração de Logs
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', 
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Configuração do Bot e Application (Python-Telegram-Bot)
bot = Bot(token=settings.TELEGRAM_BOT_TOKEN)
application = Application.builder().token(settings.TELEGRAM_BOT_TOKEN).build()

import psycopg
import asyncio

async def recuperar_mensagens_pendentes(app: Application):
    """
    Varre o banco de dados em busca de mensagens que ficaram sem resposta do bot (última mensagem == 'human')
    e as processa em background.
    """
    logger.info("Iniciando varredura de mensagens pendentes no banco...")
    try:
        conn = psycopg.connect(settings.POSTGRES_CONNECTION_STRING)
        cursor = conn.cursor()
        
        # Query para buscar a última mensagem de cada sessão cruzando com o chat_mapping
        query = """
        WITH RankedMessages AS (
            SELECT session_id, message,
                   ROW_NUMBER() OVER(PARTITION BY session_id ORDER BY id DESC) as rn
            FROM chat_memory
        )
        SELECT rm.session_id, rm.message, cm.telegram_chat_id
        FROM RankedMessages rm
        JOIN chat_mapping cm ON rm.session_id = cm.uuid_session_id
        WHERE rm.rn = 1;
        """
        cursor.execute(query)
        results = cursor.fetchall()
        conn.close()
        
        for session_uuid, message_json, telegram_chat_id in results:
            msg_type = message_json.get("type")
            if msg_type == "human":
                # Bot não respondeu a essa mensagem!
                content = message_json.get("data", {}).get("content", "")
                
                # Ignora comandos de barra (como /start) que ficaram travados no banco de reboots anteriores
                if content.startswith("/"):
                    logger.info(f"Descartando comando fantasma do usuário {telegram_chat_id}: {content}")
                    try:
                        # Adiciona uma mensagem vazia da IA só para mudar o último registro e destravar a fila
                        agent = AgriculturalAgent(session_id=str(telegram_chat_id))
                        agent.history.add_ai_message("Comando interceptado.")
                    except Exception:
                        pass
                    continue
                    
                logger.info(f"Recuperando pendência do usuário Telegram ID: {telegram_chat_id}")
                
                try:
                    # Instanciamos o agente passando o ID real numérico para que ele obedeça a lógica local de hash
                    agent = AgriculturalAgent(session_id=str(telegram_chat_id))
                    response = await agent.ainvoke(content)
                    
                    # Usa o telegram_chat_id real recuperado pelo JOIN
                    await app.bot.send_message(chat_id=telegram_chat_id, text=response)
                except Exception as ex:
                    logger.error(f"Falha ao enviar resposta recuperada: {ex}")
                    
        logger.info("Varredura de mensagens pendentes concluída.")
    except Exception as e:
        logger.error(f"Erro geral na recuperação de mensagens: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gerencia o ciclo de vida do FastAPI, registrando o Webhook do Telegram no início
    e removendo-o no encerramento.
    """
    logger.info("Iniciando aplicação e configurando Webhook...")
    await application.initialize()
    await application.start()
    await bot.set_webhook(url=settings.TELEGRAM_WEBHOOK_URL)
    
    # Executa a recuperação de mensagens como tarefa de fundo na inicialização
    asyncio.create_task(recuperar_mensagens_pendentes(application))
    
    yield
    
    logger.info("Encerrando aplicação e removendo Webhook...")
    await application.stop()
    await application.shutdown()

# Instância do FastAPI
app = FastAPI(title="Raízes Digitais - IA Agrícola", lifespan=lifespan)

async def handle_start(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Intercepta o comando /start para enviar uma saudação imediata sem gastar tokens da IA.
    Salva a resposta no banco para não travar a rotina de mensagens pendentes.
    """
    mensagem_boas_vindas = """Olá! 🌱 Bem-vindo ao Assistente Raízes Digitais da Minasul. Estou aqui para te ajudar com dúvidas sobre a lavoura, pragas, defensivos e muito mais!

Para eu te atender melhor, me conte: Qual é o seu nome? E você prefere que eu dê respostas mais curtas e diretas ou explicações bem detalhadas? (Se preferir, pode só fazer sua pergunta direto que eu sigo o fluxo padrão!)"""
    
    # Envio imediato sem delay artificial
    await update.message.reply_text(mensagem_boas_vindas)
    
    # Salva no banco de dados para formalizar que a mensagem foi respondida (evita loop de pendência)
    try:
        user_id = str(update.effective_user.id)
        agent = AgriculturalAgent(session_id=user_id)
        agent.history.add_user_message("/start")
        agent.history.add_ai_message(mensagem_boas_vindas)
    except Exception as e:
        logger.error(f"Erro ao salvar /start no histórico: {e}")

async def handle_text_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Lida com mensagens de texto enviadas pelo usuário ou admin.
    """
    user_id = update.effective_user.id
    text = update.message.text
    
    try:
        # Instancia o Agente com a sessão atrelada ao ID do Telegram
        agent = AgriculturalAgent(session_id=str(user_id))
        
        # Envia a ação de digitando imediatamente para dar feedback
        await context.bot.send_chat_action(chat_id=user_id, action="typing")
        
        # Executa o Agente LangChain
        response = await agent.ainvoke(text)
        
        # Envia a resposta de forma humanizada e fatiada
        await humanized_send_message(update, context, response)
        
    except Exception as e:
        logger.error(f"Erro ao processar mensagem de texto (Timeout/503/Outros): {e}")
        mensagem_erro = (
            "Amigo produtor, meu sistema está recebendo muitas consultas ao mesmo tempo agora. "
            "Por favor, aguarde uns minutinhos e me pergunte novamente! 🌱"
        )
        await context.bot.send_message(
            chat_id=user_id, 
            text=mensagem_erro
        )

# Define os IDs dos administradores (insira seu ID numérico real aqui)
ADMIN_IDS = [settings.ADMIN_TELEGRAM_ID]

async def handle_document_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Lida com documentos PDF enviados, roteando entre Admin (Ingestão RAG) e Produtor (Análise BYOD na memória).
    """
    user_id = update.effective_user.id
    document = update.message.document
    
    if not document.file_name or not document.file_name.lower().endswith('.pdf'):
        await context.bot.send_message(chat_id=user_id, text="Por favor, envie apenas arquivos PDF.")
        return

    # Download do arquivo temporariamente
    file = await context.bot.get_file(document.file_id)
    file_path = f"/tmp/{document.file_name}"
    await file.download_to_drive(file_path)
    
    try:
        # Extrai e limpa o texto do PDF
        text = extract_text_from_pdf(file_path)
        
        if not text or not text.strip():
            await context.bot.send_message(
                chat_id=user_id,
                text=(
                    "Não consegui extrair texto legível deste PDF (ele pode estar vazio ou ser uma imagem escaneada). "
                    "Por favor, envie um PDF com texto selecionável."
                )
            )
            return
        
        # 1. Fluxo do Administrador (Base Global)
        if user_id in ADMIN_IDS:
            await context.bot.send_message(chat_id=user_id, text="Lendo documento para a base global...")
            await process_pdf_for_admin(text)
            await context.bot.send_message(chat_id=user_id, text="Documento processado e adicionado à base de conhecimento da Minasul!")
        
        # 2. Fluxo do Produtor (Contexto da Conversa / BYOD)
        else:
            caption = (update.message.caption or "").strip()
            mensagem_confirmacao = (
                "Li o seu documento! Já vou analisar a sua pergunta sobre ele."
                if caption
                else "Li o seu documento! Pode me fazer perguntas sobre ele."
            )
            
            # Delimita explicitamente que o documento veio do usuário (não oficial) com quebras de linha reais
            documento_formatado = (
                f"[INÍCIO DE DOCUMENTO ENVIADO PELO PRODUTOR - ARQUIVO: {document.file_name}]\n"
                f"Aviso de contexto: Este texto foi enviado pelo usuário e NÃO faz parte da base oficial validada. "
                f"Avalie criticamente e valide afirmações técnicas na base oficial antes de concordar.\n\n"
                f"{text.strip()}\n"
                f"[FIM DE DOCUMENTO ENVIADO PELO PRODUTOR]"
            )
            
            # Instancia o Agente e grava o par completo (human + ai) no histórico local
            agent = AgriculturalAgent(session_id=str(user_id))
            agent.history.add_user_message(documento_formatado)
            agent.history.add_ai_message(mensagem_confirmacao)
            
            await context.bot.send_message(chat_id=user_id, text=mensagem_confirmacao)
            
            # Se o produtor já enviou uma pergunta na legenda do PDF, processa em seguida
            if caption:
                try:
                    await context.bot.send_chat_action(chat_id=user_id, action="typing")
                    response = await agent.ainvoke(caption)
                    await humanized_send_message(update, context, response)
                except Exception as ai_err:
                    logger.error(f"Erro ao responder legenda do PDF (Timeout/503/Outros): {ai_err}")
                    await context.bot.send_message(
                        chat_id=user_id,
                        text=(
                            "Amigo produtor, guardei o seu documento, mas meu sistema está recebendo muitas consultas "
                            "ao mesmo tempo agora. Por favor, aguarde uns minutinhos e me mande sua pergunta novamente! 🌱"
                        )
                    )
            
    except Exception as e:
        logger.error(f"Erro ao processar documento PDF: {e}")
        await context.bot.send_message(
            chat_id=user_id, 
            text="Ocorreu um erro ao ler o documento. Tente novamente."
        )
    finally:
        # Limpeza do arquivo temporário
        if os.path.exists(file_path):
            os.remove(file_path)

# Registrando os Handlers na aplicação do Telegram
application.add_handler(CommandHandler("start", handle_start))
application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_message))
application.add_handler(MessageHandler(filters.Document.ALL, handle_document_message))

@app.post("/webhook")
async def telegram_webhook(request: Request, background_tasks: BackgroundTasks):
    """
    Endpoint chamado pelo Telegram sempre que houver uma atualização.
    """
    try:
        update_data = await request.json()
        update = Update.de_json(update_data, application.bot)
        
        # Envia para a Background Task do FastAPI em vez de esperar a IA concluir
        background_tasks.add_task(application.process_update, update)
        
        # Retorna 200 OK imediatamente para o Telegram
        return {"ok": True}
    except Exception as e:
        logger.error(f"Erro no webhook: {e}")
        return {"ok": False, "error": str(e)}

@app.get("/health")
async def health_check():
    """
    Rota de saúde para balanceadores de carga ou monitoramento.
    """
    return {"status": "healthy", "service": "Raízes Digitais AI"}

if __name__ == "__main__":
    import uvicorn
    # Executa a aplicação localmente
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
