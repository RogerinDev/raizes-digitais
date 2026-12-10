import asyncio
import re
from telegram import Bot, Update
from telegram.constants import ChatAction
from telegram.ext import CallbackContext

async def humanized_send_to_chat(bot: Bot, chat_id: int, text: str):
    """
    Fatia a resposta por quebras de linha e envia cada parágrafo com delay simulando digitação,
    criando um loop interativo e humano diretamente para um chat_id.
    """
    # Quebra o texto por quebras de linha (seja \n ou \n\n) e remove espaços em branco extras
    paragraphs = [p.strip() for p in re.split(r'\n+', text) if p.strip()]
    
    for p in paragraphs:
        # Envia ação de 'digitando' para a API do Telegram
        await bot.send_chat_action(
            chat_id=chat_id, 
            action=ChatAction.TYPING
        )
        
        # Delay dinâmico baseado no tamanho do texto fatiado
        delay = max(len(p) * 0.02, 0.5)
        await asyncio.sleep(delay)
        
        # Dispara a mensagem
        await bot.send_message(
            chat_id=chat_id, 
            text=p
        )

async def humanized_send_message(update: Update, context: CallbackContext, text: str):
    """
    Wrapper compatível com handlers de Update que delega para humanized_send_to_chat.
    """
    await humanized_send_to_chat(context.bot, update.effective_chat.id, text)

def extract_text_from_pdf(pdf_path: str) -> str:
    """
    Lê um arquivo PDF, extrai todo o texto e limpa as quebras de linha duplicadas.
    """
    import pdfplumber
    text = ""
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text + "\n"
                
    # Limpar quebras de linha duplicadas
    text = re.sub(r'\n+', '\n', text)
    return text
