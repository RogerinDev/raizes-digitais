from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    TELEGRAM_BOT_TOKEN: str
    TELEGRAM_WEBHOOK_URL: str
    ADMIN_TELEGRAM_ID: int = 6350942589
    GOOGLE_API_KEY: str
    SUPABASE_URL: str
    SUPABASE_SERVICE_KEY: str
    POSTGRES_CONNECTION_STRING: str

    # Parâmetros de escalabilidade do Pool PostgreSQL (ajustáveis via .env)
    DB_POOL_MIN_SIZE: int = 1
    DB_POOL_MAX_SIZE: int = 5
    DB_POOL_MAX_IDLE: float = 300.0
    DB_POOL_MAX_LIFETIME: float = 1800.0
    DB_POOL_TIMEOUT: float = 30.0

    # Parâmetros de ajuste fino da Busca Híbrida (RAG)
    RAG_MATCH_COUNT: int = 4
    RAG_MIN_SIMILARITY: float = 0.48

    # Limites da Janela Deslizante de Memória (proteção de cota TPM e latência)
    CHAT_HISTORY_MAX_MESSAGES: int = 16
    CHAT_HISTORY_MAX_CHARS: int = 30000
    CHAT_MAX_DOC_CHARS: int = 20000

    class Config:
        env_file = ".env"
        env_file_encoding = 'utf-8'

settings = Settings()
