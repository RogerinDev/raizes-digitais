import asyncio
import logging
import os
import tempfile
import time
import uuid
from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from telegram import Update, Bot, InlineKeyboardButton, InlineKeyboardMarkup
from telegram.ext import (
    Application,
    MessageHandler,
    CommandHandler,
    CallbackQueryHandler,
    filters,
    ContextTypes,
)

from config import settings
from utils import humanized_send_message, humanized_send_to_chat, extract_text_from_pdf
from ai_service import (
    AgriculturalAgent,
    process_pdf_for_admin,
    open_db_pool,
    close_db_pool,
    get_db_connection,
    get_db_pool_stats,
    list_global_documents,
    search_global_documents_for_removal,
    delete_global_documents_by_ids,
)

# Configuração de Logs
logging.basicConfig(
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s', 
    level=logging.INFO
)
logger = logging.getLogger(__name__)

# Configuração do Bot e Application (Python-Telegram-Bot)
bot = Bot(token=settings.TELEGRAM_BOT_TOKEN)
application = Application.builder().token(settings.TELEGRAM_BOT_TOKEN).build()
active_update_tasks: set[asyncio.Task] = set()

async def recuperar_mensagens_pendentes(app: Application):
    """
    Varre o banco de dados em busca de mensagens que ficaram sem resposta do bot (última mensagem == 'human')
    e as processa em background sem duplicar registros e mantendo o envio humanizado.
    """
    logger.info("Iniciando varredura de mensagens pendentes no banco...")
    try:
        pendentes_processadas = 0
        # Query para buscar a última mensagem de cada sessão cruzando com o chat_mapping
        query = """
        WITH RankedMessages AS (
            SELECT id, session_id, message,
                   ROW_NUMBER() OVER(PARTITION BY session_id ORDER BY id DESC) as rn
            FROM chat_memory
        )
        SELECT rm.id, rm.session_id::text, rm.message, cm.telegram_chat_id
        FROM RankedMessages rm
        JOIN chat_mapping cm ON rm.session_id::text = cm.uuid_session_id::text
        WHERE rm.rn = 1;
        """
        with get_db_connection() as conn:
            with conn.cursor() as cursor:
                cursor.execute(query)
                results = cursor.fetchall()
        
        for msg_id, session_uuid, message_json, telegram_chat_id in results:
            msg_type = message_json.get("type")
            if msg_type == "human":
                # Verifica se a sessão não recebeu nova interação ao vivo desde o snapshot inicial
                with get_db_connection() as conn:
                    with conn.cursor() as cursor:
                        cursor.execute(
                            "SELECT MAX(id) FROM chat_memory WHERE session_id::text = %s;",
                            (str(session_uuid),),
                        )
                        row = cursor.fetchone()
                        if not row or row[0] != msg_id:
                            logger.info(
                                f"Sessão do usuário {telegram_chat_id} já avançou ao vivo; pulando recuperação antiga."
                            )
                            continue

                content = message_json.get("data", {}).get("content", "")
                
                # Ignora comandos de barra (como /start) que ficaram travados no banco de reboots anteriores
                if content.startswith("/"):
                    logger.info(f"Descartando comando fantasma do usuário {telegram_chat_id}: {content}")
                    try:
                        agent = AgriculturalAgent(session_id=str(telegram_chat_id))
                        agent.history.add_ai_message("Comando interceptado.")
                    except Exception:
                        pass
                    continue
                    
                logger.info(f"Recuperando pendência do usuário Telegram ID: {telegram_chat_id}")
                
                try:
                    # persist_user_message=False pois a pergunta já está salva; persist_ai_message=False para só confirmar após entrega
                    agent = AgriculturalAgent(session_id=str(telegram_chat_id))
                    response = await agent.ainvoke(
                        content,
                        persist_user_message=False,
                        persist_ai_message=False,
                    )
                    
                    # Envia de forma humanizada e fatiada para o produtor
                    await humanized_send_to_chat(app.bot, telegram_chat_id, response)
                    agent.history.add_ai_message(response)
                    pendentes_processadas += 1
                except Exception as ex:
                    logger.error(f"Falha ao enviar resposta recuperada: {ex}")
                    
        logger.info(
            f"Varredura de mensagens pendentes concluída ({pendentes_processadas} recuperada(s) em {len(results)} sessão(ões))."
        )
    except Exception as e:
        logger.error(f"Erro geral na recuperação de mensagens: {e}")

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Gerencia o ciclo de vida do FastAPI: inicializa/fecha o pool PostgreSQL,
    registra o Webhook do Telegram e dispara a varredura de pendências.
    """
    logger.info("Iniciando aplicação, pool PostgreSQL e configurando Webhook...")
    open_db_pool()
    recovery_task = None
    try:
        await application.initialize()
        await application.start()
        await bot.set_webhook(
            url=settings.TELEGRAM_WEBHOOK_URL,
            allowed_updates=["message", "callback_query"],
        )

        # Executa a recuperação de mensagens como tarefa de fundo na inicialização
        recovery_task = asyncio.create_task(recuperar_mensagens_pendentes(application))

        yield
    finally:
        logger.info("Encerrando aplicação e liberando conexões PostgreSQL...")
        if active_update_tasks:
            tasks_to_cancel = list(active_update_tasks)
            for t in tasks_to_cancel:
                if not t.done():
                    t.cancel()
            await asyncio.gather(*tasks_to_cancel, return_exceptions=True)
        if recovery_task and not recovery_task.done():
            recovery_task.cancel()
            try:
                await recovery_task
            except asyncio.CancelledError:
                pass
        try:
            await application.stop()
            await application.shutdown()
        finally:
            close_db_pool()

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
        agent.history.add_turn("/start", mensagem_boas_vindas)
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
        
        # Executa o Agente LangChain (só confirma a resposta da IA no banco após entregar no Telegram)
        response = await agent.ainvoke(text, persist_ai_message=False)
        
        # Envia a resposta de forma humanizada e fatiada
        await humanized_send_message(update, context, response)
        
        # Confirma a entrega gravando a resposta da IA no histórico
        agent.history.add_ai_message(response)
        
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
PENDING_ADMIN_ACTIONS_TTL = 3600
pending_admin_pdfs: dict = {}
pending_admin_deletions: dict = {}

def _cleanup_expired_pending_actions():
    """Remove ações pendentes de confirmação expiradas para não acumular memória."""
    cutoff = time.time() - PENDING_ADMIN_ACTIONS_TTL
    for store in (pending_admin_pdfs, pending_admin_deletions):
        expired_keys = [k for k, v in store.items() if v.get("created_at", 0) < cutoff]
        for k in expired_keys:
            store.pop(k, None)

async def _save_pdf_to_conversation_memory(
    user_id: int,
    file_name: str,
    text: str,
    caption: str,
    update: Update,
    context: ContextTypes.DEFAULT_TYPE,
):
    """
    Salva o conteúdo do PDF exclusivamente no histórico da conversa do usuário (BYOD)
    e responde caso já exista uma pergunta na legenda.
    """
    mensagem_confirmacao = (
        "Li o seu documento! Já vou analisar a sua pergunta sobre ele."
        if caption
        else "Li o seu documento! Pode me fazer perguntas sobre ele."
    )

    # Delimita explicitamente que o documento veio do usuário (não oficial) com quebras de linha reais
    documento_formatado = (
        f"[INÍCIO DE DOCUMENTO ENVIADO PELO PRODUTOR - ARQUIVO: {file_name}]\n"
        f"Aviso de contexto: Este texto foi enviado pelo usuário e NÃO faz parte da base oficial validada. "
        f"Avalie criticamente e valide afirmações técnicas na base oficial antes de concordar.\n\n"
        f"{text.strip()}\n"
        f"[FIM DE DOCUMENTO ENVIADO PELO PRODUTOR]"
    )

    # Instancia o Agente e grava o par completo (human + ai) no histórico local
    agent = AgriculturalAgent(session_id=str(user_id))
    agent.history.add_turn(documento_formatado, mensagem_confirmacao)

    await context.bot.send_message(chat_id=user_id, text=mensagem_confirmacao)

    # Se o usuário já enviou uma pergunta na legenda do PDF, processa em seguida
    if caption:
        try:
            await context.bot.send_chat_action(chat_id=user_id, action="typing")
            response = await agent.ainvoke(caption, persist_ai_message=False)
            await humanized_send_message(update, context, response)
            agent.history.add_ai_message(response)
        except Exception as ai_err:
            logger.error(f"Erro ao responder legenda do PDF (Timeout/503/Outros): {ai_err}")
            await context.bot.send_message(
                chat_id=user_id,
                text=(
                    "Amigo produtor, guardei o seu documento, mas meu sistema está recebendo muitas consultas "
                    "ao mesmo tempo agora. Por favor, aguarde uns minutinhos e me mande sua pergunta novamente! 🌱"
                )
            )

async def handle_document_message(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Lida com documentos PDF enviados, roteando entre Admin (com confirmação Inline)
    e Produtor (Análise BYOD na memória da conversa).
    """
    user_id = update.effective_user.id
    document = update.message.document
    safe_file_name = os.path.basename(document.file_name or "")

    if not safe_file_name or not safe_file_name.lower().endswith('.pdf'):
        await context.bot.send_message(chat_id=user_id, text="Por favor, envie apenas arquivos PDF.")
        return

    # Respeita o teto de 20 MB da Bot API do Telegram para downloads
    if document.file_size and document.file_size > 20 * 1024 * 1024:
        await context.bot.send_message(
            chat_id=user_id,
            text="O arquivo excede o limite de 20 MB suportado pelo Telegram. Por favor, envie um PDF menor."
        )
        return

    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        file_path = tmp_file.name

    try:
        # Download e extração em worker thread separada para não bloquear o event loop do FastAPI
        file = await context.bot.get_file(document.file_id)
        await file.download_to_drive(file_path)

        text = await asyncio.to_thread(extract_text_from_pdf, file_path)

        if not text or not text.strip():
            await context.bot.send_message(
                chat_id=user_id,
                text=(
                    "Não consegui extrair texto legível deste PDF (ele pode estar vazio ou ser uma imagem escaneada). "
                    "Por favor, envie um PDF com texto selecionável."
                )
            )
            return

        caption = (update.message.caption or "").strip()

        # 1. Fluxo do Administrador: exige confirmação antes de indexar na Base Global
        if user_id in ADMIN_IDS:
            _cleanup_expired_pending_actions()
            token = uuid.uuid4().hex[:8]
            pending_admin_pdfs[token] = {
                "user_id": user_id,
                "file_name": safe_file_name,
                "text": text,
                "caption": caption,
                "created_at": time.time(),
            }
            keyboard = InlineKeyboardMarkup([
                [InlineKeyboardButton("🌍 Salvar na Base Global (RAG)", callback_data=f"pdf_global:{token}")],
                [InlineKeyboardButton("💬 Usar só nesta conversa (Teste)", callback_data=f"pdf_local:{token}")],
                [InlineKeyboardButton("❌ Cancelar", callback_data=f"pdf_cancel:{token}")],
            ])
            await update.message.reply_text(
                (
                    f"📄 PDF recebido no modo Administrador: {safe_file_name}\n"
                    f"Caracteres extraídos: {len(text.strip())}\n\n"
                    "Como deseja processar este arquivo?"
                ),
                reply_markup=keyboard,
            )

        # 2. Fluxo do Produtor (Contexto da Conversa / BYOD)
        else:
            await _save_pdf_to_conversation_memory(
                user_id=user_id,
                file_name=safe_file_name,
                text=text,
                caption=caption,
                update=update,
                context=context,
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

async def handle_list_manuals(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Lista os manuais e origens indexadas na tabela global documents (apenas Admin).
    """
    if update.effective_user.id not in ADMIN_IDS:
        await update.message.reply_text("⛔ Comando restrito a administradores.")
        return

    try:
        docs = list_global_documents()
        if not docs:
            await update.message.reply_text("📭 A base global (documents) está vazia no momento.")
            return

        linhas = ["📚 Documentos na Base Global (Supabase):\n"]
        for item in docs[:30]:
            linhas.append(
                f"• {item['source']} — {item['chunks']} trecho(s) [IDs {item['min_id']}..{item['max_id']}]"
            )
        if len(docs) > 30:
            linhas.append(f"\n... e mais {len(docs) - 30} origem(ns).")

        linhas.append("\nPara remover: /remover_global <nome_arquivo ou trecho> ou /remover_global ultimos 3")
        await update.message.reply_text("\n".join(linhas))
    except Exception as e:
        logger.error(f"Erro ao listar manuais globais: {e}")
        await update.message.reply_text("Erro ao consultar a base global no Supabase.")

async def handle_remove_global(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Busca trechos na base global por arquivo, texto ou 'ultimos N' e pede confirmação Inline para remover.
    """
    user_id = update.effective_user.id
    if user_id not in ADMIN_IDS:
        await update.message.reply_text("⛔ Comando restrito a administradores.")
        return

    target = " ".join(context.args).strip()
    if not target:
        await update.message.reply_text(
            "Uso do comando:\n"
            "• /remover_global nome_do_arquivo.pdf\n"
            "• /remover_global trecho de texto único (ex: REL-AGRO-00492-TESTE)\n"
            "• /remover_global ultimos 3"
        )
        return

    try:
        matches = search_global_documents_for_removal(target)
        if not matches:
            await update.message.reply_text(
                f"🔍 Nenhum trecho encontrado na base global para: '{target}'."
            )
            return

        _cleanup_expired_pending_actions()
        token = uuid.uuid4().hex[:8]
        pending_admin_deletions[token] = {
            "user_id": user_id,
            "target": target,
            "ids": [m["id"] for m in matches],
            "created_at": time.time(),
        }

        previews = []
        for m in matches[:5]:
            compact = " ".join(m["preview"].split())
            previews.append(f"• ID {m['id']} ({m['source']}): {compact}...")
        if len(matches) > 5:
            previews.append(f"... e mais {len(matches) - 5} trecho(s).")

        keyboard = InlineKeyboardMarkup([
            [InlineKeyboardButton(f"🗑️ Confirmar exclusão ({len(matches)} trechos)", callback_data=f"del_confirm:{token}")],
            [InlineKeyboardButton("❌ Cancelar", callback_data=f"del_cancel:{token}")],
        ])
        await update.message.reply_text(
            (
                f"⚠️ Encontrados {len(matches)} trecho(s) na base global para '{target}':\n\n"
                + "\n".join(previews)
                + "\n\nDeseja remover permanentemente esses registros do Supabase?"
            ),
            reply_markup=keyboard,
        )
    except Exception as e:
        logger.error(f"Erro ao buscar documentos para remoção: {e}")
        await update.message.reply_text("Erro ao buscar documentos na base global.")

async def handle_admin_callback(update: Update, context: ContextTypes.DEFAULT_TYPE):
    """
    Processa cliques nos botões de confirmação do Administrador (upload de PDF e exclusão global).
    """
    query = update.callback_query
    await query.answer()

    user_id = query.from_user.id
    if user_id not in ADMIN_IDS:
        await query.edit_message_text("⛔ Ação restrita a administradores.")
        return

    action, _, token = (query.data or "").partition(":")
    _cleanup_expired_pending_actions()

    if action in ("pdf_global", "pdf_local", "pdf_cancel"):
        pending = pending_admin_pdfs.pop(token, None)
        if not pending or pending.get("user_id") != user_id:
            await query.edit_message_text("⌛ Esta solicitação expirou ou já foi processada. Reenvie o PDF se necessário.")
            return

        if action == "pdf_cancel":
            await query.edit_message_text("❌ Upload cancelado. O documento não foi salvo em nenhuma base.")
            return

        if action == "pdf_global":
            try:
                await query.edit_message_text(f"⏳ Indexando '{pending['file_name']}' na base global...")
                total_chunks = await process_pdf_for_admin(
                    pending["text"],
                    source_name=pending["file_name"],
                )
                await query.edit_message_text(
                    f"✅ Documento '{pending['file_name']}' processado ({total_chunks} trecho(s)) e adicionado à base de conhecimento da Minasul!"
                )
            except Exception as e:
                logger.error(f"Erro ao indexar PDF global via confirmação: {e}")
                await query.edit_message_text("❌ Ocorreu um erro ao salvar o documento na base global. Tente novamente.")
            return

        if action == "pdf_local":
            try:
                await query.edit_message_text(
                    f"💬 Modo conversa ativado para '{pending['file_name']}'. Salvando apenas neste chat..."
                )
                await _save_pdf_to_conversation_memory(
                    user_id=user_id,
                    file_name=pending["file_name"],
                    text=pending["text"],
                    caption=pending["caption"],
                    update=update,
                    context=context,
                )
            except Exception as e:
                logger.error(f"Erro ao salvar PDF em memória local via confirmação: {e}")
                await query.edit_message_text("❌ Erro ao salvar o documento na memória da conversa.")
            return

    if action in ("del_confirm", "del_cancel"):
        pending = pending_admin_deletions.pop(token, None)
        if not pending or pending.get("user_id") != user_id:
            await query.edit_message_text("⌛ Esta solicitação de exclusão expirou ou já foi processada.")
            return

        if action == "del_cancel":
            await query.edit_message_text("❌ Exclusão cancelada. Nenhum documento foi removido da base global.")
            return

        try:
            deleted_count = delete_global_documents_by_ids(pending["ids"])
            await query.edit_message_text(
                f"🗑️ Pronto! {deleted_count} trecho(s) correspondentes a '{pending['target']}' foram removidos da base global."
            )
        except Exception as e:
            logger.error(f"Erro ao excluir documentos globais: {e}")
            await query.edit_message_text("❌ Ocorreu um erro ao excluir os registros do Supabase.")

# Registrando os Handlers na aplicação do Telegram
application.add_handler(CommandHandler("start", handle_start))
application.add_handler(CommandHandler("manuais", handle_list_manuals))
application.add_handler(CommandHandler("remover_global", handle_remove_global))
application.add_handler(CallbackQueryHandler(handle_admin_callback))
application.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, handle_text_message))
application.add_handler(MessageHandler(filters.Document.ALL, handle_document_message))

@app.post("/webhook")
async def telegram_webhook(request: Request):
    """
    Endpoint chamado pelo Telegram sempre que houver uma atualização.
    """
    try:
        update_data = await request.json()
        update = Update.de_json(update_data, application.bot)
        
        # Agenda em task assíncrona rastreada (retorna 200 OK imediato e permite cancelamento limpo no Ctrl+C)
        task = asyncio.create_task(application.process_update(update))
        active_update_tasks.add(task)
        task.add_done_callback(active_update_tasks.discard)
        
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
    return {
        "status": "healthy",
        "service": "Raízes Digitais AI",
        "db_pool": get_db_pool_stats(),
    }

if __name__ == "__main__":
    import uvicorn
    # Executa a aplicação localmente
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
