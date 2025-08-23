@echo off
setlocal

echo ======================================================
echo Script para envio do schema Firebird para o Pinecone
echo ======================================================

REM Verificar se o arquivo JSON existe
if not exist "firebird_schema_enhanced_20250823_120640.json" (
    echo Erro: Arquivo firebird_schema_enhanced_20250823_120640.json nao encontrado!
    echo Certifique-se de executar primeiro o script firebird_schema_to_pinecone.py
    pause
    exit /b 1
)

REM Verificar se o arquivo .env existe
if not exist ".env" (
    echo Aviso: Arquivo .env nao encontrado!
    echo Certifique-se de configurar as variaveis de ambiente necessarias.
    pause
)

echo.
echo Enviando schema para o Pinecone...
echo.

REM Executar o script Python
python send_to_pinecone.py firebird_schema_enhanced_20250823_120640.json %*

if %errorlevel% equ 0 (
    echo.
    echo ======================================================
    echo Processo concluido com sucesso!
    echo ======================================================
) else (
    echo.
    echo ======================================================
    echo Ocorreu um erro durante o processo.
    echo Verifique os logs para mais detalhes.
    echo ======================================================
)

pause