# Firebird 5 Schema to Pinecone (Versão Enriquecida)

Este projeto extrai o esquema completo de um banco de dados Firebird 5 e o carrega como embeddings enriquecidos no Pinecone usando o modelo Mistral AI. Esta versão inclui metadados avançados e geração automática de templates de queries.

## Requisitos

- Python 3.10+ (recomendado Python 3.11 ou 3.12)
- Firebird 5 (incluindo versão containerizada)
- Conta no Mistral AI
- Conta no Pinecone

## Instalação Passo a Passo

### 1. Criar e Ativar um Ambiente Virtual (Recomendado)

```bash
# Criar ambiente virtual
python -m venv venv

# Ativar ambiente virtual
# No Windows:
venv\Scripts\activate
# No macOS/Linux:
source venv/bin/activate
```

### 2. Instalar as Dependências Principais

```bash
pip install -r requirements.txt
```

### 3. Instalar o Driver do Firebird

Devido a problemas de compatibilidade com versões mais recentes do Python, o driver do Firebird (`fdb`) pode precisar ser instalado separadamente:

```bash
# Método 1: Instalação padrão
pip install fdb

# Método 2: Se o método 1 falhar, tente instalar diretamente do GitHub
pip install git+https://github.com/FirebirdSQL/fdb.git

# Método 3: Em alguns sistemas Windows, você pode precisar:
pip install fdb-firebird
```

### 4. Configurar as Variáveis de Ambiente

1. Copie o arquivo [.env](file:///C:/Users/PC/PyCharmMiscProject/.env) para um novo arquivo chamado `.env`:
   ```bash
   cp .env .env
   ```

2. Edite o arquivo `.env` com suas credenciais:
   ```
   # Configurações do Firebird
   FB_HOST=localhost
   FB_PORT=3050
   FB_USER=SYSDBA
   FB_PASSWORD=sua_senha
   FB_DATABASE=/caminho/para/seu/banco.fdb

   # Configurações do Mistral AI
   MISTRAL_API_KEY=sua_api_key_aqui

   # Configurações do Pinecone
   PINECONE_API_KEY=sua_api_key_aqui
   PINECONE_ENVIRONMENT=seu_environment_aqui
   PINECONE_INDEX_NAME=nome_do_seu_indice
   ```

### 5. Verificar a Instalação

Para verificar se as dependências foram instaladas corretamente:

```bash
# Testar importação dos módulos principais
python -c "import pinecone; print('Pinecone OK')"
python -c "from dotenv import load_dotenv; print('dotenv OK')"
python -c "import mistralai; print('Mistral AI OK')"

# Se o fdb estiver instalado:
python -c "import fdb; print('fdb OK')"
```

## Uso

Execute o script:
```bash
python firebird_schema_to_pinecone.py
```

## Como executar o script de envio para o Pinecone

Após gerar o schema do banco de dados Firebird, você pode enviar os embeddings para o Pinecone usando o script `send_to_pinecone.py`.

### Execução automática (recomendada)

Para facilitar a execução, foram criados scripts auxiliares:

**No Windows:**
```cmd
run_pinecone_upload.bat
```

**No Linux/macOS:**
```bash
chmod +x run_pinecone_upload.sh
./run_pinecone_upload.sh
```

### Execução manual

#### Execução básica

```bash
python send_to_pinecone.py firebird_schema_enhanced_20250823_120640.json
```

#### Execução com parâmetros adicionais

```bash
# Com tamanhos de lote personalizados
python send_to_pinecone.py firebird_schema_enhanced_20250823_120640.json --batch-size 5 --upload-batch-size 20

# Com nível de log mais detalhado
python send_to_pinecone.py firebird_schema_enhanced_20250823_120640.json --log-level DEBUG

# Modo de simulação (dry-run) - não envia dados para o Pinecone
python send_to_pinecone.py firebird_schema_enhanced_20250823_120640.json --dry-run
```

### Requisitos

Antes de executar, certifique-se de ter as variáveis de ambiente configuradas no arquivo `.env`:
- `OPENAI_API_KEY`
- `PINECONE_API_KEY`

Opcionalmente, você também pode configurar:
- `PINECONE_INDEX_NAME` (padrão: "firebird-schema-index")
- `PINECONE_ENVIRONMENT` (padrão: "us-west-2")

## Conectando a um container Docker

Se você estiver executando o Firebird 5 em um container Docker, precisará considerar os seguintes pontos:

1. **Mapeamento de porta**: Certifique-se de que a porta do Firebird (padrão 3050) esteja mapeada corretamente no container.
   ```bash
   docker run -d --name firebird5 -p 3050:3050 -e FIREBIRD_PASSWORD=sua_senha firebird:5.0
   ```

2. **Host**: Se estiver executando localmente, use `localhost` ou `127.0.0.1` como host. Se estiver em outro servidor, use o IP ou hostname apropriado.

3. **Caminho do banco de dados**: O caminho do banco de dados deve ser o caminho *dentro* do container. Por exemplo, se você estiver usando o caminho padrão:
   ```
   FB_DATABASE=/firebird/data/seu_banco.fdb
   ```

4. **Exemplo de configuração para container local**:
   ```
   FB_HOST=localhost
   FB_PORT=3050
   FB_USER=SYSDBA
   FB_PASSWORD=sua_senha
   FB_DATABASE=/firebird/data/seu_banco.fdb
   ```

5. **Exemplo de configuração para container em rede Docker**:
   Se você estiver executando o script em um container em rede com o container do Firebird:
   ```
   FB_HOST=nome_do_container_firebird
   FB_PORT=3050
   FB_USER=SYSDBA
   FB_PASSWORD=sua_senha
   FB_DATABASE=/firebird/data/seu_banco.fdb
   ```

## Funcionalidades

- Conecta ao banco de dados Firebird 5
- Extrai tabelas, colunas, views, procedures, triggers, constraints e índices
- Salva o esquema extraído em um arquivo JSON formatado (`firebird_schema_enhanced.json`)
- Gera embeddings usando o modelo Mistral AI
- Carrega os embeddings no Pinecone com metadados enriquecidos
- Gera automaticamente templates de queries para cada tabela
- Analisa contexto de negócio com base em padrões de nomes
- Tratamento de erros e resumo da carga
- Logging detalhado em arquivo

## Estrutura do Código

O script está organizado nas seguintes funções:

1. `connect_firebird()` - Conecta ao banco Firebird
2. `extract_enhanced_schema()` - Extrai o esquema completo do banco
3. `extract_table_constraints()` - Extrai constraints de tabelas
4. `extract_indexes()` - Extrai índices de tabelas
5. `extract_table_stats()` - Extrai estatísticas de tabelas
6. `analyze_business_context()` - Analisa contexto de negócio
7. `generate_query_templates()` - Gera templates de queries
8. `save_schema_to_json()` - Salva o esquema em arquivo JSON
9. `load_schema_from_json()` - Carrega o esquema do arquivo JSON
10. `create_enhanced_descriptions()` - Cria descrições enriquecidas para embeddings
11. `initialize_mistral()` - Inicializa o cliente Mistral AI
12. `generate_embeddings()` - Gera embeddings para os objetos
13. `initialize_pinecone()` - Inicializa o cliente Pinecone
14. `prepare_data_for_upload()` - Prepara os dados para upload
15. `upload_to_pinecone()` - Carrega os dados no Pinecone
16. `print_summary()` - Imprime resumo da carga
17. `main()` - Função principal

## Configuração

As seguintes variáveis de ambiente são necessárias:

- `FB_HOST` - Host do Firebird
- `FB_PORT` - Porta do Firebird
- `FB_USER` - Usuário do Firebird
- `FB_PASSWORD` - Senha do Firebird
- `FB_DATABASE` - Caminho do banco de dados
- `MISTRAL_API_KEY` - Chave da API do Mistral AI
- `PINECONE_API_KEY` - Chave da API do Pinecone
- `PINECONE_ENVIRONMENT` - Ambiente do Pinecone
- `PINECONE_INDEX_NAME` - Nome do índice Pinecone

## Arquivo JSON de Saída

O script gera um arquivo `firebird_schema_enhanced.json` que contém todo o esquema do banco de dados extraído com metadados enriquecidos. Este arquivo é útil para:

1. **Persistência**: Manter uma cópia do esquema mesmo se houver problemas durante o processamento
2. **Depuração**: Verificar os dados extraídos antes da geração de embeddings
3. **Reprocessamento**: Reexecutar partes do processo sem reconectar ao banco de dados
4. **Auditoria**: Ter um registro legível do esquema do banco de dados
5. **Integração**: Usar os dados em outros sistemas ou processos

O formato do arquivo é:
```json
{
  "tables": {
    "NOME_TABELA": {
      "columns": [
        {
          "column": "NOME_COLUNA",
          "type": "TIPO_DADO",
          "length": 50,
          "scale": 2,
          "description": "DESCRIÇÃO",
          "nullable": true,
          "default": "VALOR_PADRÃO"
        }
      ],
      "constraints": {
        "primary_keys": ["COLUNA1", "COLUNA2"],
        "foreign_keys": [
          {
            "constraint_name": "NOME_CONSTRAINT",
            "local_column": "COLUNA_LOCAL",
            "referenced_table": "TABELA_REFERENCIADA",
            "referenced_column": "COLUNA_REFERENCIADA"
          }
        ],
        "unique_keys": [
          {
            "constraint_name": "NOME_CONSTRAINT",
            "columns": ["COLUNA1", "COLUNA2"]
          }
        ]
      },
      "indexes": [
        {
          "name": "NOME_INDEX",
          "unique": true,
          "description": "DESCRIÇÃO",
          "columns": ["COLUNA1", "COLUNA2"]
        }
      ],
      "stats": {
        "estimated_rows": 1000,
        "has_data": true
      },
      "business_context": {
        "category": "master_data",
        "purpose": "Descrição do propósito",
        "key_fields": ["CAMPOS_PRINCIPAIS"],
        "data_patterns": ["PADRÕES_ENCONTRADOS"],
        "common_operations": ["SELECT", "INSERT"],
        "suggested_queries": ["QUERIES_SUGERIDAS"]
      },
      "query_templates": {
        "select_all": "SELECT * FROM TABELA",
        "TEMPLATE_CUSTOMIZADO": "QUERY_TEMPLATE"
      }
    }
  },
  "views": {
    "NOME_VIEW": {
      "definition": "DEFINIÇÃO_VIEW",
      "query_templates": {
        "select_all": "SELECT * FROM VIEW",
        "count": "SELECT COUNT(*) FROM VIEW"
      }
    }
  },
  "procedures": [
    {
      "name": "NOME_PROCEDURE",
      "source": "CÓDIGO_FONTE",
      "blr": "CÓDIGO_BINÁRIO"
    }
  ],
  "triggers": [
    {
      "name": "NOME_TRIGGER",
      "affected_table": "TABELA_AFETADA",
      "type": "TIPO_TRIGGER",
      "source": "CÓDIGO_FONTE"
    }
  ],
  "relationships": [
    {
      "from_table": "TABELA_ORIGEM",
      "from_column": "COLUNA_ORIGEM",
      "to_table": "TABELA_DESTINO",
      "to_column": "COLUNA_DESTINO",
      "constraint_name": "NOME_CONSTRAINT"
    }
  ],
  "metadata": {
    "extraction_date": "DATA_EXTRAÇÃO",
    "total_objects": 42
  }
}
```

## Queries Melhoradas para Extração de Dados

O script utiliza queries aprimoradas para extrair informações detalhadas do Firebird:

### Tabelas e Colunas
```sql
SELECT 
    rf.rdb$relation_name AS tabela,
    rf.rdb$field_name AS coluna,
    CASE f.rdb$field_type
        WHEN 7 THEN 'SMALLINT'
        WHEN 8 THEN 'INTEGER'
        WHEN 9 THEN 'QUAD'
        WHEN 10 THEN 'FLOAT'
        WHEN 11 THEN 'D_FLOAT'
        WHEN 12 THEN 'DATE'
        WHEN 13 THEN 'TIME'
        WHEN 14 THEN 'CHAR'
        WHEN 16 THEN 'BIGINT'
        WHEN 27 THEN 'DOUBLE'
        WHEN 35 THEN 'TIMESTAMP'
        WHEN 37 THEN 'VARCHAR'
        WHEN 261 THEN 'BLOB'
        ELSE 'UNKNOWN'
    END AS tipo,
    f.rdb$field_length AS tamanho,
    f.rdb$field_scale AS escala,
    rf.rdb$description AS descricao,
    rf.rdb$null_flag AS obrigatorio,
    rf.rdb$default_source AS valor_padrao
FROM rdb$relation_fields rf
JOIN rdb$fields f ON f.rdb$field_name = rf.rdb$field_source
WHERE COALESCE(rf.rdb$system_flag, 0) = 0
ORDER BY rf.rdb$relation_name, rf.rdb$field_position
```

### Constraints (Corrigido)
```sql
SELECT 
    rc.rdb$constraint_name,
    rc.rdb$relation_name,
    rc.rdb$constraint_type
FROM rdb$relation_constraints rc
WHERE rc.rdb$relation_name = ?
  AND rc.rdb$constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY', 'UNIQUE', 'CHECK')
ORDER BY rc.rdb$constraint_name
```

### Índices
```sql
SELECT 
    i.rdb$index_name,
    i.rdb$unique_flag,
    i.rdb$description
FROM rdb$indices i
WHERE i.rdb$relation_name = ?
  AND COALESCE(i.rdb$system_flag, 0) = 0
ORDER BY i.rdb$index_name
```

## Notas sobre Compatibilidade

Devido a problemas com o módulo `fdb` em versões mais recentes do Python, você pode encontrar dificuldades ao instalá-lo. Em alguns casos, pode ser necessário:

1. Usar uma versão mais antiga do Python (3.9 ou 3.10)
2. Instalar o driver do Firebird manualmente
3. Compilar o módulo fdb a partir do código-fonte

O script foi desenvolvido com tratamento de erros para lidar com a ausência do módulo fdb, permitindo que outras funcionalidades continuem funcionando mesmo que a conexão com o Firebird não seja possível.