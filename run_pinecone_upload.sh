#!/bin/bash

echo "======================================================"
echo "Script para envio do schema Firebird para o Pinecone"
echo "======================================================"

# Verificar se o arquivo JSON existe
if [ ! -f "firebird_schema_enhanced_20250823_120640.json" ]; then
    echo "Erro: Arquivo firebird_schema_enhanced_20250823_120640.json não encontrado!"
    echo "Certifique-se de executar primeiro o script firebird_schema_to_pinecone.py"
    read -p "Pressione Enter para continuar..."
    exit 1
fi

# Verificar se o arquivo .env existe
if [ ! -f ".env" ]; then
    echo "Aviso: Arquivo .env não encontrado!"
    echo "Certifique-se de configurar as variáveis de ambiente necessárias."
    read -p "Pressione Enter para continuar..."
fi

echo ""
echo "Enviando schema para o Pinecone..."
echo ""

# Executar o script Python
python send_to_pinecone.py firebird_schema_enhanced_20250823_120640.json "$@"

if [ $? -eq 0 ]; then
    echo ""
    echo "======================================================"
    echo "Processo concluído com sucesso!"
    echo "======================================================"
else
    echo ""
    echo "======================================================"
    echo "Ocorreu um erro durante o processo."
    echo "Verifique os logs para mais detalhes."
    echo "======================================================"
fi

read -p "Pressione Enter para continuar..."