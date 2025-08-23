#!/usr/bin/env python3
"""
Script para ler o arquivo JSON gerado e enviar os embeddings para o Pinecone.
Versão melhorada com tratamento de erros robusto e otimizações de performance.
"""

import os
import sys
import json
import time
import logging
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    print("Aviso: Módulo dotenv não disponível. Certifique-se de definir as variáveis de ambiente manualmente.")

try:
    from pinecone import Pinecone, ServerlessSpec
except ImportError:
    try:
        from pinecone.grpc import PineconeGRPC as Pinecone
        from pinecone import ServerlessSpec
    except ImportError:
        Pinecone = None
        ServerlessSpec = None
        print("Erro: Módulo Pinecone não disponível. Instale com: pip install pinecone-client")

try:
    from openai import OpenAI
except ImportError:
    OpenAI = None
    print("Erro: Módulo OpenAI não disponível. Instale com: pip install openai")

try:
    from tqdm import tqdm
except ImportError:
    # Fallback simples se tqdm não estiver disponível
    def tqdm(iterable, desc="", **kwargs):
        print(f"{desc}...")
        return iterable

import argparse


# Configuração de logging melhorada
def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Configura o sistema de logging."""
    log_filename = f'pinecone_upload_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'

    # Criar diretório de logs se não existir
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    log_path = log_dir / log_filename

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format='%(asctime)s - %(levelname)s - [%(funcName)s:%(lineno)d] - %(message)s',
        handlers=[
            logging.FileHandler(log_path, encoding='utf-8'),
            logging.StreamHandler(sys.stdout)
        ]
    )

    logger = logging.getLogger(__name__)
    logger.info(f"Log salvo em: {log_path}")
    return logger


logger = setup_logging()

# Constantes de configuração
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIMENSION = 1536
MAX_METADATA_SIZE = 32768  # Limite do Pinecone para metadados
DEFAULT_BATCH_SIZE = 8
DEFAULT_UPLOAD_BATCH_SIZE = 25
MAX_RETRIES = 3
RETRY_DELAY = 1


class PineconeUploadError(Exception):
    """Exceção customizada para erros de upload."""
    pass


def validate_environment() -> Dict[str, str]:
    """Valida e retorna as variáveis de ambiente necessárias."""
    required_vars = {
        "OPENAI_API_KEY": os.getenv("OPENAI_API_KEY"),
        "PINECONE_API_KEY": os.getenv("PINECONE_API_KEY"),
    }

    optional_vars = {
        "PINECONE_INDEX_NAME": os.getenv("PINECONE_INDEX_NAME", "firebird-schema-index"),
        "PINECONE_ENVIRONMENT": os.getenv("PINECONE_ENVIRONMENT", "us-west-2"),
    }

    missing_vars = [var for var, value in required_vars.items() if not value]
    if missing_vars:
        raise ValueError(f"Variáveis de ambiente obrigatórias não encontradas: {', '.join(missing_vars)}")

    return {**required_vars, **optional_vars}


def initialize_openai(api_key: str) -> OpenAI:
    """Inicializa o cliente OpenAI com validação."""
    if OpenAI is None:
        raise ImportError("Módulo OpenAI não disponível. Instale com: pip install openai")

    try:
        client = OpenAI(api_key=api_key)
        # Testar conexão com uma chamada simples
        client.models.list()
        logger.info("Cliente OpenAI inicializado e testado com sucesso.")
        return client
    except Exception as e:
        raise ConnectionError(f"Erro ao inicializar cliente OpenAI: {e}")


def initialize_pinecone(api_key: str, environment: str, index_name: str) -> Tuple[Any, str]:
    """Inicializa o cliente Pinecone com validação."""
    if Pinecone is None:
        raise ImportError("Módulo Pinecone não disponível. Instale com: pip install pinecone-client")

    try:
        pc = Pinecone(api_key=api_key)
        logger.info("Cliente Pinecone inicializado com sucesso.")
        return pc, index_name
    except Exception as e:
        raise ConnectionError(f"Erro ao inicializar cliente Pinecone: {e}")


def load_schema_from_json(json_file_path: str) -> Dict[str, Any]:
    """Carrega e valida o schema do arquivo JSON."""
    file_path = Path(json_file_path)

    if not file_path.exists():
        raise FileNotFoundError(f"Arquivo não encontrado: {json_file_path}")

    if not file_path.suffix.lower() == '.json':
        raise ValueError(f"Arquivo deve ter extensão .json: {json_file_path}")

    try:
        logger.info(f"Carregando schema do arquivo: {json_file_path}")
        with open(file_path, 'r', encoding='utf-8') as f:
            schema = json.load(f)

        # Validação básica da estrutura
        if not isinstance(schema, dict):
            raise ValueError("Schema deve ser um objeto JSON válido")

        tables_count = len(schema.get('tables', {}))
        views_count = len(schema.get('views', {}))
        procedures_count = len(schema.get('procedures', []))
        triggers_count = len(schema.get('triggers', []))
        relationships_count = len(schema.get('relationships', []))

        logger.info(f"Schema carregado: {tables_count} tabelas, {views_count} views, "
                    f"{procedures_count} procedures, {triggers_count} triggers, {relationships_count} relacionamentos")

        return schema

    except json.JSONDecodeError as e:
        raise ValueError(f"Erro ao decodificar JSON: {e}")
    except Exception as e:
        raise IOError(f"Erro ao ler arquivo: {e}")


def truncate_text(text: str, max_length: int = 500) -> str:
    """Trunca texto mantendo informações importantes."""
    if len(text) <= max_length:
        return text
    return text[:max_length] + "..."


def safe_get_string(obj: Any, default: str = '') -> str:
    """Converte objeto para string de forma segura."""
    if obj is None:
        return default
    if isinstance(obj, str):
        return obj
    return str(obj)


def create_table_description(table_name: str, table_data: Dict[str, Any]) -> str:
    """Cria descrição detalhada de uma tabela para vetorização."""
    try:
        columns_info = []
        for col in table_data.get('columns', []):
            if isinstance(col, dict):
                col_desc = f"{col.get('name', 'unknown')}: {col.get('type', 'unknown')}"
                if col.get('length'):
                    col_desc += f"({col.get('length')}"
                    if col.get('scale'):
                        col_desc += f",{col.get('scale')}"
                    col_desc += ")"
                if not col.get('nullable', True):
                    col_desc += " NOT NULL"
                if col.get('default_value'):
                    col_desc += f" DEFAULT {col.get('default_value')}"
                if col.get('description'):
                    col_desc += f" - {truncate_text(col.get('description'), 100)}"
                columns_info.append(col_desc)

        # Constraints
        constraints = table_data.get('constraints', {})
        pk_info = "Primary Keys: " + ", ".join([
            f"{pk.get('constraint_name', 'unknown')}({', '.join(pk.get('columns', []))})"
            for pk in constraints.get('primary_keys', [])
        ]) if constraints.get('primary_keys') else "No Primary Keys"

        fk_info = "Foreign Keys: " + ", ".join([
            f"{fk.get('constraint_name', 'unknown')}({', '.join(fk.get('columns', []))} -> "
            f"{fk.get('referenced_table', 'unknown')}.{', '.join(fk.get('referenced_columns', []))})"
            for fk in constraints.get('foreign_keys', [])
        ]) if constraints.get('foreign_keys') else "No Foreign Keys"

        # Indexes
        idx_info = "Indexes: " + ", ".join([
            f"{idx.get('name', 'unknown')}" + ("(UNIQUE)" if idx.get('unique') else "")
            for idx in table_data.get('indexes', [])
        ]) if table_data.get('indexes') else "No Indexes"

        # Business context
        business_context = table_data.get('business_context', {})
        context_info = f"Category: {business_context.get('category', 'unknown')}, " \
                       f"Importance: {business_context.get('importance_score', 0)}, " \
                       f"Purpose: {truncate_text(safe_get_string(business_context.get('purpose')), 200)}"

        # Statistics
        stats = table_data.get('statistics', {})
        stats_info = f"Rows: {stats.get('estimated_rows', 0)}, " \
                     f"Has Data: {stats.get('has_data', False)}, " \
                     f"Size: {stats.get('table_size_kb', 0)}KB"

        # Recommended queries - limitar a 3 para evitar excesso de dados
        queries_info = "No recommended queries"
        recommended_queries = table_data.get('recommended_queries', [])
        if recommended_queries:
            query_strings = []
            for query in recommended_queries[:3]:  # Limitar a 3 queries
                if isinstance(query, (dict, list)):
                    # Se for dicionário ou lista, converter para string JSON
                    query_strings.append(json.dumps(query, ensure_ascii=False))
                elif query is not None:
                    # Para outros tipos não None, converter para string
                    query_strings.append(str(query))
                else:
                    # Para None, adicionar string vazia
                    query_strings.append("")
            
            if query_strings:
                queries_info = "Recommended Queries: " + "; ".join(query_strings)

        # Montar descrição completa
        table_description = f"""
Table: {table_name}
Columns: {', '.join(columns_info[:10])}{'...' if len(columns_info) > 10 else ''}
{pk_info}
{fk_info}
{idx_info}
{context_info}
{stats_info}
{truncate_text(queries_info, 300)}
""".strip()

        return table_description

    except Exception as e:
        logger.warning(f"Erro ao criar descrição para tabela {table_name}: {e}")
        return f"Table: {table_name} (error creating description)"


def create_view_description(view_name: str, view_data: Dict[str, Any]) -> str:
    """Cria descrição detalhada de uma view para vetorização."""
    try:
        description = truncate_text(safe_get_string(view_data.get('description')), 200) or 'N/A'
        definition = truncate_text(safe_get_string(view_data.get('definition')), 500) or 'N/A'
        complexity = view_data.get('complexity_score', 0) or 0

        view_description = f"""
View: {view_name}
Description: {description}
Definition: {definition}
Complexity Score: {complexity}
""".strip()

        return view_description

    except Exception as e:
        logger.warning(f"Erro ao criar descrição para view {view_name}: {e}")
        return f"View: {view_name} (error creating description)"


def create_procedure_description(procedure: Dict[str, Any], index: int) -> str:
    """Cria descrição detalhada de uma procedure para vetorização."""
    try:
        proc_name = procedure.get('name', f'procedure_{index}')
        source = safe_get_string(procedure.get('source'))
        definition = truncate_text(source, 500)

        proc_description = f"""
Procedure: {proc_name}
Definition: {definition}
Input Parameters: {procedure.get('input_parameters', 0)}
Output Parameters: {procedure.get('output_parameters', 0)}
Complexity Score: {procedure.get('complexity_score', 0)}
Tables Referenced: {', '.join(procedure.get('tables_referenced', []))[:200]}
Operations: {', '.join(procedure.get('operations', []))[:200]}
""".strip()

        return proc_description

    except Exception as e:
        logger.warning(f"Erro ao criar descrição para procedure {index}: {e}")
        return f"Procedure: procedure_{index} (error creating description)"


def create_trigger_description(trigger: Dict[str, Any], index: int) -> str:
    """Cria descrição detalhada de um trigger para vetorização."""
    try:
        trigger_name = trigger.get('name', f'trigger_{index}')
        source = safe_get_string(trigger.get('source'))
        definition = truncate_text(source, 500)

        trigger_description = f"""
Trigger: {trigger_name}
Definition: {definition}
Timing: {trigger.get('timing', 'UNKNOWN')}
Event: {trigger.get('event', 'UNKNOWN')}
Active: {trigger.get('active', True)}
Complexity Score: {trigger.get('complexity_score', 0)}
""".strip()

        return trigger_description

    except Exception as e:
        logger.warning(f"Erro ao criar descrição para trigger {index}: {e}")
        return f"Trigger: trigger_{index} (error creating description)"


def create_relationship_description(relationship: Dict[str, Any], index: int) -> str:
    """Cria descrição detalhada de um relacionamento para vetorização."""
    try:
        from_table = relationship.get('from_table', 'unknown')
        to_table = relationship.get('to_table', 'unknown')
        from_columns = ', '.join(relationship.get('from_columns', []))
        to_columns = ', '.join(relationship.get('to_columns', []))
        constraint_name = relationship.get('constraint_name', 'unknown')
        
        relationship_description = f"""
Relationship: {constraint_name}
From Table: {from_table} ({from_columns})
To Table: {to_table} ({to_columns})
Type: {relationship.get('type', 'unknown')}
Confidence: {relationship.get('confidence', 'unknown')}
""".strip()

        return relationship_description

    except Exception as e:
        logger.warning(f"Erro ao criar descrição para relacionamento {index}: {e}")
        return f"Relationship: relationship_{index} (error creating description)"


def create_enriched_vector_descriptions(schema: Dict[str, Any]) -> List[Dict[str, Any]]:
    """
    Cria descrições detalhadas para vetorização com metadados estruturados.
    Retorna lista de dicionários com 'text' e 'metadata'.
    """
    descriptions = []
    logger.info("Criando descrições enriquecidas para vetorização...")
    logger.info(f"Schema contém: {len(schema.get('tables', {}))} tabelas, "
                f"{len(schema.get('views', {}))} views, "
                f"{len(schema.get('procedures', []))} procedures, "
                f"{len(schema.get('triggers', []))} triggers, "
                f"{len(schema.get('relationships', []))} relacionamentos")

    # Processar tabelas
    tables = schema.get('tables', {})
    for table_name, table_data in tables.items():
        if not isinstance(table_data, dict):
            logger.warning(f"Tabela {table_name} tem dados inválidos (não é dict)")
            continue

        try:
            description = create_table_description(table_name, table_data)
            descriptions.append({
                'text': description,
                'metadata': {
                    'type': 'table',
                    'name': table_name,
                    'source_data': table_data
                }
            })
            logger.debug(f"Descrição criada para tabela: {table_name}")
        except Exception as e:
            logger.warning(f"Erro ao processar tabela {table_name}: {e}")
            continue

    # Processar views
    views = schema.get('views', {})
    for view_name, view_data in views.items():
        if not isinstance(view_data, dict):
            logger.warning(f"View {view_name} tem dados inválidos (não é dict)")
            continue

        try:
            description = create_view_description(view_name, view_data)
            descriptions.append({
                'text': description,
                'metadata': {
                    'type': 'view',
                    'name': view_name,
                    'source_data': view_data
                }
            })
            logger.debug(f"Descrição criada para view: {view_name}")
        except Exception as e:
            logger.warning(f"Erro ao processar view {view_name}: {e}")
            continue

    # Processar procedures (lista)
    procedures = schema.get('procedures', [])
    logger.info(f"Processando {len(procedures)} procedures")
    for i, procedure in enumerate(procedures):
        if procedure is None or not isinstance(procedure, dict):
            logger.warning(f"Procedure {i} tem dados inválidos")
            continue

        try:
            description = create_procedure_description(procedure, i)
            proc_name = procedure.get('name', f'procedure_{i}')
            descriptions.append({
                'text': description,
                'metadata': {
                    'type': 'procedure',
                    'name': proc_name,
                    'source_data': procedure
                }
            })
            logger.debug(f"Descrição criada para procedure: {proc_name}")
        except Exception as e:
            logger.warning(f"Erro ao processar procedure {i}: {e}")
            continue

    # Processar triggers (lista)
    triggers = schema.get('triggers', [])
    logger.info(f"Processando {len(triggers)} triggers")
    for i, trigger in enumerate(triggers):
        if trigger is None or not isinstance(trigger, dict):
            logger.warning(f"Trigger {i} tem dados inválidos")
            continue

        try:
            description = create_trigger_description(trigger, i)
            trigger_name = trigger.get('name', f'trigger_{i}')
            descriptions.append({
                'text': description,
                'metadata': {
                    'type': 'trigger',
                    'name': trigger_name,
                    'source_data': trigger
                }
            })
            logger.debug(f"Descrição criada para trigger: {trigger_name}")
        except Exception as e:
            logger.warning(f"Erro ao processar trigger {i}: {e}")
            continue

    # Processar relacionamentos (lista)
    relationships = schema.get('relationships', [])
    logger.info(f"Processando {len(relationships)} relacionamentos")
    for i, relationship in enumerate(relationships):
        if relationship is None or not isinstance(relationship, dict):
            logger.warning(f"Relacionamento {i} tem dados inválidos")
            continue

        try:
            description = create_relationship_description(relationship, i)
            descriptions.append({
                'text': description,
                'metadata': {
                    'type': 'relationship',
                    'name': relationship.get('constraint_name', f'relationship_{i}'),
                    'source_data': relationship
                }
            })
            logger.debug(f"Descrição criada para relacionamento: {relationship.get('constraint_name', f'relationship_{i}')}")
        except Exception as e:
            logger.warning(f"Erro ao processar relacionamento {i}: {e}")
            continue

    logger.info(f"Geradas {len(descriptions)} descrições para vetorização")
    return descriptions


def generate_embeddings_batch(client: OpenAI, descriptions: List[Dict[str, Any]],
                              batch_size: int = DEFAULT_BATCH_SIZE) -> List[Optional[List[float]]]:
    """Geração de embeddings em lotes com tratamento robusto de erros."""
    embeddings = []
    texts = [desc['text'] for desc in descriptions]

    logger.info(f"Gerando embeddings para {len(texts)} textos em lotes de {batch_size}")
    logger.debug(f"Exemplo de texto (1º item): {texts[0][:200] if texts else 'Nenhum texto'}")

    for i in tqdm(range(0, len(texts), batch_size), desc="Gerando embeddings"):
        batch = texts[i:i + batch_size]
        batch_num = i // batch_size + 1
        total_batches = (len(texts) + batch_size - 1) // batch_size

        logger.debug(f"Processando lote {batch_num}/{total_batches} com {len(batch)} textos")
        
        # Verificar tamanhos dos textos no batch
        for j, text in enumerate(batch):
            if len(text) > 10000:  # Limite aproximado para embeddings
                logger.warning(f"Texto muito longo no lote {batch_num}, item {j}: {len(text)} caracteres")
                logger.debug(f"Amostra do texto longo: {text[:200]}")

        for attempt in range(MAX_RETRIES):
            try:
                logger.debug(f"Gerando embeddings para lote {batch_num}")
                response = client.embeddings.create(
                    model=EMBEDDING_MODEL,
                    input=batch
                )
                batch_embeddings = [item.embedding for item in response.data]
                embeddings.extend(batch_embeddings)
                
                logger.debug(f"Lote {batch_num}: gerados {len(batch_embeddings)} embeddings")
                
                # Verificar dimensões dos embeddings
                for j, emb in enumerate(batch_embeddings):
                    if len(emb) != EMBEDDING_DIMENSION:
                        logger.warning(f"Lote {batch_num}, embedding {j}: dimensão incorreta {len(emb)}, esperado {EMBEDDING_DIMENSION}")

                # Rate limiting mais conservador
                time.sleep(RETRY_DELAY)
                break

            except Exception as e:
                logger.warning(f"Erro no lote {batch_num}, tentativa {attempt + 1}: {e}")
                if attempt < MAX_RETRIES - 1:
                    delay = RETRY_DELAY * (2 ** attempt)
                    logger.warning(f"Tentando novamente em {delay}s...")
                    time.sleep(delay)
                else:
                    logger.error(f"Falha final no lote {batch_num}: {e}")
                    # Adicionar embeddings None para manter o índice
                    embeddings.extend([None] * len(batch))

    logger.info(f"Gerados {sum(1 for e in embeddings if e is not None)} embeddings válidos de {len(embeddings)} total")
    
    # Verificar embeddings None
    none_count = sum(1 for e in embeddings if e is None)
    if none_count > 0:
        logger.warning(f"{none_count} embeddings são None")
        
    return embeddings


def prepare_metadata(source_data: Dict[str, Any], object_type: str, name: str) -> Dict[str, Any]:
    """Prepara metadados otimizados para Pinecone."""

    # Metadados base
    metadata = {
        'type': object_type,
        'name': name[:100],  # Limitar tamanho do nome
        'search_tags': f"{name.lower()} {object_type}".strip()
    }

    try:
        if object_type == 'table':
            business_context = source_data.get('business_context', {})
            constraints = source_data.get('constraints', {})
            statistics = source_data.get('statistics', {})

            # Calcular data quality score
            data_samples = source_data.get('data_samples', {})
            data_quality_score = 0
            if data_samples.get('analysis', {}).get('column_patterns'):
                patterns = data_samples['analysis']['column_patterns']
                null_percentages = [
                    col.get('null_percentage', 0) for col in patterns.values()
                    if isinstance(col, dict)
                ]
                if null_percentages:
                    avg_null = sum(null_percentages) / len(null_percentages)
                    data_quality_score = max(0, 100 - avg_null)

            # Adicionar campos ao metadata apenas se não forem None
            table_metadata = {
                'category': business_context.get('category', 'unknown')[:50] if business_context.get('category') else 'unknown',
                'purpose': truncate_text(safe_get_string(business_context.get('purpose')), 200) if business_context.get('purpose') else '',
                'importance_score': min(100, max(0, business_context.get('importance_score', 0))),
                'column_count': len(source_data.get('columns', [])),
                'has_primary_key': len(constraints.get('primary_keys', [])) > 0,
                'foreign_key_count': len(constraints.get('foreign_keys', [])),
                'index_count': len(source_data.get('indexes', [])),
                'estimated_rows': statistics.get('estimated_rows', 0),
                'has_data': statistics.get('has_data', False),
                'table_size_kb': statistics.get('table_size_kb', 0),
                'data_quality_score': int(data_quality_score),
                'has_data_samples': data_samples.get('sample_count', 0) > 0,
            }
            
            # Filtrar valores None e verificar tipos aceitos pelo Pinecone
            for key, value in table_metadata.items():
                serialized_value = serialize_for_pinecone(value)
                if (isinstance(serialized_value, (str, int, float, bool)) or 
                    (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                    metadata[key] = serialized_value

            # Tags de busca mais ricas
            tags = [name.lower(), object_type]
            if business_context.get('category'):
                tags.append(business_context['category'])
            if statistics.get('has_data'):
                tags.append('has_data')
            else:
                tags.append('empty')
            if business_context.get('importance_score', 0) > 80:
                tags.append('high_importance')

            metadata['search_tags'] = ' '.join(tags)

        elif object_type == 'view':
            view_metadata = {
                'description': truncate_text(safe_get_string(source_data.get('description')), 200) if source_data.get('description') else '',
                'complexity_score': source_data.get('complexity_score', 0),
                'has_definition': bool(source_data.get('definition')),
                'search_tags': f"{name.lower()} view database_view"
            }
            
            # Filtrar valores None e verificar tipos aceitos pelo Pinecone
            for key, value in view_metadata.items():
                serialized_value = serialize_for_pinecone(value)
                if (isinstance(serialized_value, (str, int, float, bool)) or 
                    (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                    metadata[key] = serialized_value

        elif object_type in ['procedure', 'trigger']:
            common_metadata = {
                'complexity_score': source_data.get('complexity_score', 0),
                'has_definition': bool(source_data.get('source')),
            }
            
            # Filtrar valores None e verificar tipos aceitos pelo Pinecone
            for key, value in common_metadata.items():
                serialized_value = serialize_for_pinecone(value)
                if (isinstance(serialized_value, (str, int, float, bool)) or 
                    (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                    metadata[key] = serialized_value

            if object_type == 'procedure':
                proc_metadata = {
                    'input_parameters': source_data.get('input_parameters', 0),
                    'output_parameters': source_data.get('output_parameters', 0),
                    'tables_referenced_count': len(source_data.get('tables_referenced', [])),
                }
                # Filtrar valores None e verificar tipos aceitos pelo Pinecone
                for key, value in proc_metadata.items():
                    serialized_value = serialize_for_pinecone(value)
                    if (isinstance(serialized_value, (str, int, float, bool)) or 
                        (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                        metadata[key] = serialized_value
            else:  # trigger
                trigger_metadata = {
                    'timing': source_data.get('timing', 'UNKNOWN')[:20] if source_data.get('timing') else 'UNKNOWN',
                    'event': source_data.get('event', 'UNKNOWN')[:20] if source_data.get('event') else 'UNKNOWN',
                    'active': source_data.get('active', True),
                }
                # Filtrar valores None e verificar tipos aceitos pelo Pinecone
                for key, value in trigger_metadata.items():
                    serialized_value = serialize_for_pinecone(value)
                    if (isinstance(serialized_value, (str, int, float, bool)) or 
                        (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                        metadata[key] = serialized_value
        
        elif object_type == 'relationship':
            rel_metadata = {
                'from_table': source_data.get('from_table', 'unknown')[:50] if source_data.get('from_table') else 'unknown',
                'to_table': source_data.get('to_table', 'unknown')[:50] if source_data.get('to_table') else 'unknown',
                'relationship_type': source_data.get('type', 'unknown')[:20] if source_data.get('type') else 'unknown',
                'confidence': source_data.get('confidence', 'unknown')[:20] if source_data.get('confidence') else 'unknown',
                'search_tags': f"{name.lower()} relationship foreign_key"
            }
            
            # Filtrar valores None e verificar tipos aceitos pelo Pinecone
            for key, value in rel_metadata.items():
                serialized_value = serialize_for_pinecone(value)
                if (isinstance(serialized_value, (str, int, float, bool)) or 
                    (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                    metadata[key] = serialized_value

    except Exception as e:
        logger.warning(f"Erro ao preparar metadados para {name}: {e}")

    # Verificar tamanho dos metadados
    metadata_str = json.dumps(metadata, ensure_ascii=False)
    if len(metadata_str.encode('utf-8')) > MAX_METADATA_SIZE:
        logger.warning(f"Metadados muito grandes para {name}, truncando...")
        # Remover campos menos importantes se necessário
        for field in ['purpose', 'description', 'search_tags']:
            if field in metadata and metadata[field]:
                metadata[field] = metadata[field][:100]

    return metadata


def serialize_for_pinecone(obj, max_depth=3):
    """
    Serializa objetos para serem compatíveis com Pinecone.
    Pinecone aceita strings, números, booleanos e listas/objetos desses tipos.
    Valores null devem ser removidos ou convertidos.
    Objetos dict devem ser convertidos para strings JSON.
    """
    if max_depth <= 0:
        return str(obj) if obj is not None else ""
    
    if obj is None:
        return ""  # Converter null para string vazia em vez de None
    elif isinstance(obj, (str, int, float, bool)):
        return obj
    elif isinstance(obj, (list, tuple)):
        serialized_list = [serialize_for_pinecone(item, max_depth-1) for item in obj]
        # Remover valores None da lista
        return [item for item in serialized_list if item is not None]
    elif isinstance(obj, dict):
        # Se for um dict, converter para string JSON
        try:
            return json.dumps(obj, ensure_ascii=False)
        except (TypeError, ValueError):
            # Se não conseguir serializar como JSON, converter para string
            return str(obj)
    else:
        return str(obj) if obj is not None else ""


def prepare_data_for_upload(descriptions: List[Dict[str, Any]], 
                            embeddings: List[Optional[List[float]]]) -> List[Dict[str, Any]]:
    """Prepara dados finais para upload no Pinecone."""
    data = []

    logger.info("Preparando dados para upload no Pinecone...")

    for i, (desc, embedding) in enumerate(zip(descriptions, embeddings)):
        if embedding is None:
            logger.debug(f"Pulando item {i} - embedding não disponível")
            continue

        try:
            object_type = desc['metadata']['type']
            name = desc['metadata']['name']
            source_data = desc['metadata']['source_data']

            # Preparar metadados otimizados
            metadata = prepare_metadata(source_data, object_type, name)

            # ID único
            item_id = f"{object_type}_{name}_{i}"[:512]  # Limitar tamanho do ID

            data.append({
                'id': item_id,
                'values': embedding,
                'metadata': metadata
            })

        except Exception as e:
            logger.warning(f"Erro ao preparar item {i} para upload: {e}")
            continue

    logger.info(f"Preparados {len(data)} itens válidos para upload")
    return data


def prepare_enhanced_data_for_upload(schema, embeddings):
    """
    Prepara dados com metadados ricos para Pinecone.
    """
    data = []
    embedding_index = 0

    logger.info("Preparando dados enriquecidos para upload...")
    logger.info(f"Schema contém: {len(schema.get('tables', {}))} tabelas, "
                f"{len(schema.get('views', {}))} views, "
                f"{len(schema.get('procedures', []))} procedures, "
                f"{len(schema.get('triggers', []))} triggers, "
                f"{len(schema.get('relationships', []))} relacionamentos")
    logger.info(f"Recebemos {len(embeddings)} embeddings")

    # Preparar tabelas com metadados ricos
    for table_name, table_data in schema.get('tables', {}).items():
        if isinstance(table_data, dict):
            metadata = {
                'type': 'table',
                'name': table_name,
            }
            
            # Adicionar todos os metadados da tabela
            for key, value in table_data.items():
                if key != 'columns':  # Colunas serão serializadas separadamente
                    serialized_value = serialize_for_pinecone(value)
                    # Verificar se o valor serializado é de um tipo aceito pelo Pinecone
                    if (isinstance(serialized_value, (str, int, float, bool)) or 
                        (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                        metadata[key] = serialized_value
            
            # Serializar colunas
            columns = table_data.get('columns', [])
            if columns:
                serialized_columns = serialize_for_pinecone(columns)
                if (isinstance(serialized_columns, (str, int, float, bool)) or 
                    (isinstance(serialized_columns, list) and all(isinstance(item, str) for item in serialized_columns))):
                    metadata['columns'] = serialized_columns

            if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
                data.append({
                    'id': f"table_{table_name}",
                    'values': embeddings[embedding_index],
                    'metadata': metadata
                })
                logger.debug(f"Adicionado tabela {table_name} com embedding {embedding_index}")
            else:
                logger.warning(f"Tabela {table_name}: sem embedding válido (índice {embedding_index})")
            embedding_index += 1

    # Preparar views
    for view_name, view_data in schema.get('views', {}).items():
        if isinstance(view_data, dict):
            metadata = {
                'type': 'view',
                'name': view_name,
            }
            
            # Adicionar todos os metadados da view
            for key, value in view_data.items():
                serialized_value = serialize_for_pinecone(value)
                # Verificar se o valor serializado é de um tipo aceito pelo Pinecone
                if (isinstance(serialized_value, (str, int, float, bool)) or 
                    (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                    metadata[key] = serialized_value

            if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
                data.append({
                    'id': f"view_{view_name}",
                    'values': embeddings[embedding_index],
                    'metadata': metadata
                })
                logger.debug(f"Adicionado view {view_name} com embedding {embedding_index}")
            else:
                logger.warning(f"View {view_name}: sem embedding válido (índice {embedding_index})")
            embedding_index += 1

    # Processar procedures
    procedures = schema.get('procedures', [])
    if procedures:
        for i, procedure in enumerate(procedures):
            if procedure is None:
                embedding_index += 1
                continue
                
            if isinstance(procedure, dict):
                proc_name = procedure.get('name', f'procedure_{i}')
                metadata = {
                    'type': 'procedure',
                    'name': proc_name,
                }
                
                # Adicionar todos os metadados da procedure
                for key, value in procedure.items():
                    serialized_value = serialize_for_pinecone(value)
                    # Verificar se o valor serializado é de um tipo aceito pelo Pinecone
                    if (isinstance(serialized_value, (str, int, float, bool)) or 
                        (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                        metadata[key] = serialized_value
                
                if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
                    data.append({
                        'id': f"procedure_{proc_name}",
                        'values': embeddings[embedding_index],
                        'metadata': metadata
                    })
                    logger.debug(f"Adicionado procedure {proc_name} com embedding {embedding_index}")
                else:
                    logger.warning(f"Procedure {proc_name}: sem embedding válido (índice {embedding_index})")
            embedding_index += 1

    # Processar triggers
    triggers = schema.get('triggers', [])
    if triggers:
        for i, trigger in enumerate(triggers):
            if trigger is None:
                embedding_index += 1
                continue
                
            if isinstance(trigger, dict):
                trigger_name = trigger.get('name', f'trigger_{i}')
                metadata = {
                    'type': 'trigger',
                    'name': trigger_name,
                }
                
                # Adicionar todos os metadados do trigger
                for key, value in trigger.items():
                    serialized_value = serialize_for_pinecone(value)
                    # Verificar se o valor serializado é de um tipo aceito pelo Pinecone
                    if (isinstance(serialized_value, (str, int, float, bool)) or 
                        (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                        metadata[key] = serialized_value
                
                if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
                    data.append({
                        'id': f"trigger_{trigger_name}",
                    'values': embeddings[embedding_index],
                        'metadata': metadata
                    })
                    logger.debug(f"Adicionado trigger {trigger_name} com embedding {embedding_index}")
                else:
                    logger.warning(f"Trigger {trigger_name}: sem embedding válido (índice {embedding_index})")
            embedding_index += 1

    # Processar relacionamentos
    relationships = schema.get('relationships', [])
    if relationships:
        for i, relationship in enumerate(relationships):
            if relationship is None:
                embedding_index += 1
                continue
                
            if isinstance(relationship, dict):
                rel_name = relationship.get('constraint_name', f'relationship_{i}')
                metadata = {
                    'type': 'relationship',
                    'name': rel_name,
                }
                
                # Adicionar todos os metadados do relacionamento
                for key, value in relationship.items():
                    serialized_value = serialize_for_pinecone(value)
                    # Verificar se o valor serializado é de um tipo aceito pelo Pinecone
                    if (isinstance(serialized_value, (str, int, float, bool)) or 
                        (isinstance(serialized_value, list) and all(isinstance(item, str) for item in serialized_value))):
                        metadata[key] = serialized_value
                
                if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
                    data.append({
                        'id': f"relationship_{rel_name}",
                        'values': embeddings[embedding_index],
                        'metadata': metadata
                    })
                    logger.debug(f"Adicionado relacionamento {rel_name} com embedding {embedding_index}")
                else:
                    logger.warning(f"Relacionamento {rel_name}: sem embedding válido (índice {embedding_index})")
            embedding_index += 1

    valid_data = [item for item in data if item['values'] is not None]
    logger.info(f"Dados preparados para upload: {len(valid_data)}/{len(data)} itens válidos")
    
    # Verificar dimensões dos embeddings
    valid_embeddings = [item for item in valid_data if len(item.get('values', [])) == EMBEDDING_DIMENSION]
    logger.info(f"Embeddings com dimensões corretas ({EMBEDDING_DIMENSION}): {len(valid_embeddings)}/{len(valid_data)}")
    
    if len(valid_embeddings) != len(valid_data):
        logger.warning("Alguns embeddings possuem dimensões incorretas")
        for item in valid_data:
            if len(item.get('values', [])) != EMBEDDING_DIMENSION:
                logger.warning(f"Item {item.get('id')} possui {len(item.get('values', []))} dimensões, esperado {EMBEDDING_DIMENSION}")

    return valid_data


def create_pinecone_index(pc, index_name: str, dimension: int = EMBEDDING_DIMENSION) -> bool:
    """Cria índice Pinecone se não existir."""
    try:
        existing_indexes = [idx.name for idx in pc.list_indexes()]

        if index_name in existing_indexes:
            logger.info(f"Índice '{index_name}' já existe")
            return True

        logger.info(f"Criando índice '{index_name}'...")

        if ServerlessSpec:
            spec = ServerlessSpec(cloud="aws", region="us-west-2")
        else:
            # Fallback para versões mais antigas
            spec = {"serverless": {"cloud": "aws", "region": "us-west-2"}}

        pc.create_index(
            name=index_name,
            dimension=dimension,
            metric='cosine',
            spec=spec
        )

        # Aguardar criação do índice
        logger.info("Aguardando criação do índice...")
        max_wait = 60  # segundos
        for _ in range(max_wait):
            if index_name in [idx.name for idx in pc.list_indexes()]:
                logger.info(f"Índice '{index_name}' criado com sucesso")
                return True
            time.sleep(1)

        logger.error(f"Timeout ao criar índice '{index_name}'")
        return False

    except Exception as e:
        logger.error(f"Erro ao criar índice: {e}")
        return False


def upload_to_pinecone(pc, index_name: str, data: List[Dict[str, Any]],
                       batch_size: int = DEFAULT_UPLOAD_BATCH_SIZE) -> bool:
    """Upload para Pinecone com tratamento robusto de erros."""

    try:
        logger.info(f"Iniciando upload para o índice '{index_name}' com {len(data)} itens")
        
        # Criar índice se necessário
        if not create_pinecone_index(pc, index_name):
            raise PineconeUploadError("Falha ao criar/verificar índice")

        # Conectar ao índice
        logger.info("Conectando ao índice...")
        index = pc.Index(index_name)

        # Verificar stats do índice
        try:
            stats = index.describe_index_stats()
            logger.info(f"Stats do índice antes do upload: {stats}")
        except Exception as e:
            logger.warning(f"Não foi possível obter stats do índice: {e}")

        # Upload em lotes
        successful_uploads = 0
        failed_uploads = 0

        logger.info(f"Iniciando upload de {len(data)} itens em lotes de {batch_size}")
        for i in tqdm(range(0, len(data), batch_size), desc="Carregando no Pinecone"):
            batch = data[i:i + batch_size]
            batch_num = i // batch_size + 1
            total_batches = (len(data) + batch_size - 1) // batch_size
            
            logger.debug(f"Processando lote {batch_num}/{total_batches} com {len(batch)} itens")
            
            for attempt in range(MAX_RETRIES):
                try:
                    if batch:
                        # Validar batch antes do upload
                        valid_batch = []
                        invalid_items = []
                        for item in batch:
                            if (isinstance(item.get('id'), str) and
                                    isinstance(item.get('values'), list) and
                                    len(item['values']) == EMBEDDING_DIMENSION and
                                    isinstance(item.get('metadata'), dict)):
                                valid_batch.append(item)
                            else:
                                invalid_items.append({
                                    'id': item.get('id', 'unknown'),
                                    'has_valid_id': isinstance(item.get('id'), str),
                                    'has_valid_values': isinstance(item.get('values'), list) and len(item.get('values', [])) == EMBEDDING_DIMENSION,
                                    'has_valid_metadata': isinstance(item.get('metadata'), dict)
                                })
                                logger.warning(f"Item inválido ignorado: {item.get('id', 'unknown')}")

                        if invalid_items:
                            logger.warning(f"Lote {batch_num}: {len(invalid_items)} itens inválidos encontrados")
                            for invalid_item in invalid_items:
                                logger.debug(f"Item inválido detalhe: {invalid_item}")

                        if valid_batch:
                            logger.debug(f"Enviando lote {batch_num} com {len(valid_batch)} itens válidos")
                            result = index.upsert(valid_batch)
                            successful_uploads += len(valid_batch)
                            logger.debug(f"Lote {batch_num} carregado: {result}")
                        else:
                            logger.warning(f"Lote {batch_num}: nenhum item válido para enviar")

                    time.sleep(RETRY_DELAY)
                    break

                except Exception as e:
                    if attempt < MAX_RETRIES - 1:
                        delay = RETRY_DELAY * (2 ** attempt)
                        logger.warning(f"Erro no lote {batch_num}, tentativa {attempt + 1}: {e}. "
                                       f"Tentando novamente em {delay}s...")
                        time.sleep(delay)
                    else:
                        logger.error(f"Falha final no lote {batch_num}: {e}")
                        failed_uploads += len(batch)

        # Stats finais
        logger.info(f"Upload concluído: {successful_uploads} sucessos, {failed_uploads} falhas")

        # Verificar stats finais do índice
        try:
            time.sleep(2)  # Aguardar propagação
            final_stats = index.describe_index_stats()
            logger.info(f"Stats finais do índice: {final_stats}")
        except Exception as e:
            logger.warning(f"Não foi possível obter stats finais: {e}")

        success = failed_uploads == 0
        if not success:
            logger.error(f"Upload falhou com {failed_uploads} falhas em {failed_uploads + successful_uploads} itens totais")
        else:
            logger.info(f"Upload bem-sucedido: {successful_uploads} itens carregados")

        return success

    except Exception as e:
        logger.error(f"Erro durante upload: {e}", exc_info=True)
        raise PineconeUploadError(f"Falha no upload: {e}")


def main():
    """Função principal."""
    parser = argparse.ArgumentParser(
        description="Enviar schema Firebird para Pinecone",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemplos de uso:
  python script.py schema.json
  python script.py schema.json --batch-size 10 --upload-batch-size 50
  python script.py schema.json --log-level DEBUG
        """
    )

    parser.add_argument("json_file", help="Caminho para o arquivo JSON do schema")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"Tamanho do lote para geração de embeddings (padrão: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--upload-batch-size", type=int, default=DEFAULT_UPLOAD_BATCH_SIZE,
                        help=f"Tamanho do lote para upload Pinecone (padrão: {DEFAULT_UPLOAD_BATCH_SIZE})")
    parser.add_argument("--log-level", choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'],
                        default='INFO', help="Nível de log (padrão: INFO)")
    parser.add_argument("--dry-run", action='store_true',
                        help="Executar sem fazer upload (apenas gerar embeddings)")

    args = parser.parse_args()

    # Reconfigurar logging com nível especificado
    global logger
    logger = setup_logging(args.log_level)

    try:
        logger.info("=" * 60)
        logger.info("INICIANDO PROCESSO DE UPLOAD PARA PINECONE")
        logger.info("=" * 60)

        # Validar ambiente
        env_vars = validate_environment()
        logger.info("✅ Variáveis de ambiente validadas")

        # Carregar schema
        schema = load_schema_from_json(args.json_file)
        logger.info("✅ Schema carregado com sucesso")

        # Inicializar clientes
        openai_client = initialize_openai(env_vars["OPENAI_API_KEY"])
        pc, index_name = initialize_pinecone(
            env_vars["PINECONE_API_KEY"],
            env_vars["PINECONE_ENVIRONMENT"],
            env_vars["PINECONE_INDEX_NAME"]
        )
        logger.info("✅ Clientes inicializados")

        # Gerar descrições
        logger.info("📝 Gerando descrições para vetorização...")
        descriptions = create_enriched_vector_descriptions(schema)
        if not descriptions:
            logger.error("❌ Nenhuma descrição foi gerada do schema")
            return 1

        logger.info("✅ Descrições geradas com sucesso")

        # Gerar embeddings
        logger.info("🔄 Gerando embeddings...")
        embeddings = generate_embeddings_batch(
            openai_client,
            descriptions,
            batch_size=args.batch_size
        )
        logger.info("✅ Embeddings gerados")

        # Preparar dados para upload
        logger.info("📊 Preparando dados para upload...")
        upload_data = prepare_enhanced_data_for_upload(schema, embeddings)

        if not upload_data:
            logger.warning("⚠️  Nenhum dado válido preparado para upload")
            return 1

        logger.info("✅ Dados preparados para upload")

        # Upload ou dry-run
        if args.dry_run:
            logger.info(f"🔍 DRY-RUN: {len(upload_data)} objetos seriam carregados no índice '{index_name}'")
            logger.info("✅ Dry-run concluído com sucesso")
        else:
            logger.info(f"⬆️  Carregando {len(upload_data)} objetos no Pinecone...")

            # Verificação adicional antes do upload
            logger.info("Verificando dados antes do upload:")
            logger.info(f"- Total de itens para upload: {len(upload_data)}")
            
            # Verificar itens com problemas
            invalid_items = []
            for i, item in enumerate(upload_data):
                issues = []
                if not isinstance(item.get('id'), str):
                    issues.append("ID inválido")
                if not isinstance(item.get('values'), list):
                    issues.append("Valores não são lista")
                elif len(item.get('values', [])) != EMBEDDING_DIMENSION:
                    issues.append(f"Dimensão incorreta: {len(item.get('values', []))}")
                if not isinstance(item.get('metadata'), dict):
                    issues.append("Metadados não são dict")
                
                if issues:
                    invalid_items.append((i, item.get('id'), issues))
            
            if invalid_items:
                logger.warning(f"Encontrados {len(invalid_items)} itens inválidos:")
                for idx, item_id, issues in invalid_items[:5]:  # Mostrar no máximo 5
                    logger.warning(f"  Item {idx} (ID: {item_id}): {', '.join(issues)}")
                if len(invalid_items) > 5:
                    logger.warning(f"  ... e mais {len(invalid_items) - 5} itens inválidos")
            
            logger.info(f"- Itens válidos: {len(upload_data) - len(invalid_items)}/{len(upload_data)}")
            
            if upload_data and len(upload_data) > 0:
                first_item = upload_data[0]
                logger.debug(f"- Exemplo de ID do primeiro item: {first_item.get('id', 'N/A')}")
                logger.debug(f"- Dimensões do embedding do primeiro item: {len(first_item.get('values', [])) if first_item.get('values') else 'N/A'}")
                logger.debug(f"- Chaves de metadados do primeiro item: {list(first_item.get('metadata', {}).keys()) if first_item.get('metadata') else 'N/A'}")
            
            success = upload_to_pinecone(
                pc,
                index_name,
                upload_data,
                batch_size=args.upload_batch_size
            )

            if success:
                logger.info(f"✅ Upload concluído com sucesso! {len(upload_data)} objetos no índice '{index_name}'")
            else:
                logger.error("❌ Upload concluído com falhas")
                logger.error(f"Detalhes do erro - Itens tentados: {len(upload_data)}")
                return 1

        logger.info("=" * 60)
        logger.info("PROCESSO CONCLUÍDO COM SUCESSO")
        logger.info("=" * 60)
        return 0

    except KeyboardInterrupt:
        logger.info("\n🛑 Processo interrompido pelo usuário")
        return 130
    except Exception as e:
        logger.error(f"❌ Erro durante execução: {e}", exc_info=True)
        return 1


if __name__ == "__main__":
    sys.exit(main())