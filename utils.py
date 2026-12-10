import asyncio
import re
from typing import List
from telegram import Bot, Update
from telegram.constants import ChatAction
from telegram.ext import CallbackContext

# Margem segura abaixo do limite rígido de 4096 caracteres por mensagem da API do Telegram
TELEGRAM_MAX_MESSAGE_LEN = 4000

def split_text_for_telegram(text: str, max_length: int = TELEGRAM_MAX_MESSAGE_LEN) -> List[str]:
    """
    Divide o texto em parágrafos naturais por quebra de linha e fatia com segurança
    qualquer bloco que ultrapasse o limite de caracteres do Telegram, sem cortar palavras ao meio.
    """
    raw_paragraphs = [p.strip() for p in re.split(r'\n+', text) if p.strip()]
    chunks: List[str] = []

    for p in raw_paragraphs:
        if len(p) <= max_length:
            chunks.append(p)
            continue

        remaining = p
        while len(remaining) > max_length:
            window = remaining[:max_length]
            # Prioriza quebrar no final de uma frase; se não houver, quebra no último espaço
            split_idx = -1
            for sep in (". ", "! ", "? ", "; "):
                pos = window.rfind(sep)
                if pos > max_length // 2:
                    split_idx = max(split_idx, pos + 1)
            if split_idx == -1:
                split_idx = window.rfind(" ")
            if split_idx <= 0:
                split_idx = max_length

            part = remaining[:split_idx].strip()
            if part:
                chunks.append(part)
            remaining = remaining[split_idx:].strip()

        if remaining:
            chunks.append(remaining)

    return chunks

async def humanized_send_to_chat(bot: Bot, chat_id: int, text: str):
    """
    Fatia a resposta por quebras de linha (respeitando o teto de 4096 chars do Telegram)
    e envia cada parágrafo com delay simulando digitação diretamente para um chat_id.
    """
    paragraphs = split_text_for_telegram(text)
    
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
