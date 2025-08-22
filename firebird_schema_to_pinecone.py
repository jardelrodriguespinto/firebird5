#!/usr/bin/env python3
"""
Script APRIMORADO para extrair esquema de banco de dados Firebird 5 com:
- Extração de amostras de dados para enriquecimento
- Detecção melhorada de constraints (incluindo implícitas)
- Mais metadados das tabelas (estatísticas, índices detalhados)
- Análise de padrões de dados baseada em amostras reais
- Ordenação consistente (sempre ASC)
- Melhor estruturação para busca vetorial
"""

from typing import Dict, Any, List, Optional, Tuple
from io import StringIO
import pickle
import concurrent.futures
from functools import lru_cache
from decimal import Decimal
import sys

try:
    import fdb
except ImportError:
    fdb = None
    print("Aviso: Módulo fdb não disponível.")

import os
import time
import logging
from datetime import datetime, date

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None
    print("Aviso: Módulo dotenv não disponível.")

try:
    from pinecone import Pinecone
except ImportError:
    Pinecone = None
    print("Aviso: Módulo Pinecone não disponível.")

try:
    from mistralai import Mistral
except ImportError:
    Mistral = None
    print("Aviso: Módulo Mistral AI não disponível.")

import json
from tqdm import tqdm
import re
import statistics

# Configuração de logging melhorada
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'firebird_extraction_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log', encoding='utf-8'),
        logging.StreamHandler(sys.stdout)
    ]
)
logger = logging.getLogger(__name__)

# Constantes para checkpoints
CHECKPOINT_DIR = "checkpoints"
SCHEMA_CHECKPOINT = "schema_checkpoint.pkl"
EMBEDDINGS_CHECKPOINT = "embeddings_checkpoint.pkl"
PROGRESS_CHECKPOINT = "progress_checkpoint.json"

# Constantes para análise de dados
MAX_SAMPLE_ROWS = 10  # Máximo de linhas de amostra por tabela
MAX_SAMPLE_TABLES = 50  # Máximo de tabelas para extrair amostras
MAX_STRING_LENGTH = 200  # Máximo de caracteres para strings nas amostras


class CheckpointManager:
    """Gerencia checkpoints para evitar perda de progresso."""

    def __init__(self, checkpoint_dir=CHECKPOINT_DIR):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save_schema(self, schema, filename=None):
        """Salva checkpoint do schema."""
        if filename is None:
            filename = SCHEMA_CHECKPOINT
        filepath = os.path.join(self.checkpoint_dir, filename)
        with open(filepath, 'wb') as f:
            pickle.dump(schema, f)
        logger.info(f"Schema checkpoint salvo: {filepath}")

    def load_schema(self, filename=None):
        """Carrega checkpoint do schema."""
        if filename is None:
            filename = SCHEMA_CHECKPOINT
        filepath = os.path.join(self.checkpoint_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                schema = pickle.load(f)
            logger.info(f"Schema checkpoint carregado: {filepath}")
            return schema
        return None

    def save_embeddings(self, embeddings, descriptions, filename=None):
        """Salva checkpoint dos embeddings."""
        if filename is None:
            filename = EMBEDDINGS_CHECKPOINT
        filepath = os.path.join(self.checkpoint_dir, filename)
        data = {'embeddings': embeddings, 'descriptions': descriptions}
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Embeddings checkpoint salvo: {filepath}")

    def load_embeddings(self, filename=None):
        """Carrega checkpoint dos embeddings."""
        if filename is None:
            filename = EMBEDDINGS_CHECKPOINT
        filepath = os.path.join(self.checkpoint_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            logger.info(f"Embeddings checkpoint carregado: {filepath}")
            return data['embeddings'], data['descriptions']
        return None, None

    def save_progress(self, step, details):
        """Salva progresso atual."""
        filepath = os.path.join(self.checkpoint_dir, PROGRESS_CHECKPOINT)
        progress = {
            'step': step,
            'timestamp': datetime.now().isoformat(),
            'details': details
        }
        with open(filepath, 'w') as f:
            json.dump(progress, f, indent=2)

    def load_progress(self):
        """Carrega progresso atual."""
        filepath = os.path.join(self.checkpoint_dir, PROGRESS_CHECKPOINT)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                return json.load(f)
        return None


def connect_firebird():
    """Conecta ao banco de dados Firebird 5."""
    if fdb is None:
        raise ImportError("O módulo fdb não está disponível.")

    if load_dotenv is not None:
        load_dotenv()

    fb_host = os.getenv('FB_HOST')
    fb_port = os.getenv('FB_PORT', '3050')
    fb_user = os.getenv('FB_USER')
    fb_password = os.getenv('FB_PASSWORD')
    fb_database = os.getenv('FB_DATABASE')

    if not all([fb_host, fb_user, fb_password, fb_database]):
        raise ValueError("Configurações do Firebird incompletas nas variáveis de ambiente")

    dsn = f'{fb_host}/{fb_port}:{fb_database}'

    try:
        connection = fdb.connect(
            dsn=dsn,
            user=fb_user,
            password=fb_password
        )
        logger.info("Conexão com Firebird estabelecida com sucesso.")
        return connection
    except Exception as e:
        logger.error(f"Erro ao conectar ao Firebird: {e}")
        raise


def extract_enhanced_constraints(connection):
    """
    APRIMORADO: Extrai constraints com mais detalhes, incluindo constraints implícitas.
    """
    cursor = connection.cursor()
    all_constraints = {}

    logger.info("Extraindo constraints detalhadas...")

    # Query melhorada para constraints com detalhes das colunas
    constraints_query = """
                        SELECT rc.rdb$relation_name      as table_name, \
                               rc.rdb$constraint_name    as constraint_name, \
                               rc.rdb$constraint_type    as constraint_type, \
                               rc.rdb$index_name         as index_name, \
                               seg.rdb$field_name        as column_name, \
                               seg.rdb$field_position    as column_position, \
                               refc.rdb$update_rule      as update_rule, \
                               refc.rdb$delete_rule      as delete_rule, \
                               refc.rdb$match_option     as match_option, \
                               ref_rel.rdb$relation_name as referenced_table, \
                               ref_seg.rdb$field_name    as referenced_column
                        FROM rdb$relation_constraints rc
                                 LEFT JOIN rdb$index_segments seg ON rc.rdb$index_name = seg.rdb$index_name
                                 LEFT JOIN rdb$ref_constraints refc ON rc.rdb$constraint_name = refc.rdb$constraint_name
                                 LEFT JOIN rdb$relation_constraints ref_rc \
                                           ON refc.rdb$const_name_uq = ref_rc.rdb$constraint_name
                                 LEFT JOIN rdb$relations ref_rel ON ref_rc.rdb$relation_name = ref_rel.rdb$relation_name
                                 LEFT JOIN rdb$index_segments ref_seg ON ref_rc.rdb$index_name = ref_seg.rdb$index_name
                            AND seg.rdb$field_position = ref_seg.rdb$field_position
                        WHERE rc.rdb$constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY', 'UNIQUE', 'CHECK')
                        ORDER BY rc.rdb$relation_name ASC, rc.rdb$constraint_name ASC, seg.rdb$field_position ASC \
                        """

    try:
        cursor.execute(constraints_query)
        constraints_data = cursor.fetchall()

        for row in constraints_data:
            table_name = row[0].strip() if row[0] else ''
            constraint_name = row[1].strip() if row[1] else ''
            constraint_type = row[2].strip() if row[2] else ''
            index_name = row[3].strip() if row[3] else None
            column_name = row[4].strip() if row[4] else ''
            column_position = row[5] if row[5] else 0
            update_rule = row[6].strip() if row[6] else None
            delete_rule = row[7].strip() if row[7] else None
            match_option = row[8] if row[8] else None
            referenced_table = row[9].strip() if row[9] else None
            referenced_column = row[10].strip() if row[10] else None

            if table_name not in all_constraints:
                all_constraints[table_name] = {
                    'primary_keys': [],
                    'foreign_keys': [],
                    'unique_keys': [],
                    'check_constraints': []
                }

            # Processar constraint baseada no tipo
            if constraint_type == 'PRIMARY KEY':
                # Verificar se já existe esta PK
                existing_pk = None
                for pk in all_constraints[table_name]['primary_keys']:
                    if pk['constraint_name'] == constraint_name:
                        existing_pk = pk
                        break

                if existing_pk:
                    if column_name and column_name not in existing_pk['columns']:
                        existing_pk['columns'].append(column_name)
                else:
                    all_constraints[table_name]['primary_keys'].append({
                        'constraint_name': constraint_name,
                        'columns': [column_name] if column_name else [],
                        'index_name': index_name
                    })

            elif constraint_type == 'FOREIGN KEY':
                # Verificar se já existe esta FK
                existing_fk = None
                for fk in all_constraints[table_name]['foreign_keys']:
                    if fk['constraint_name'] == constraint_name:
                        existing_fk = fk
                        break

                if existing_fk:
                    if column_name and column_name not in existing_fk['columns']:
                        existing_fk['columns'].append(column_name)
                    if referenced_column and referenced_column not in existing_fk['referenced_columns']:
                        existing_fk['referenced_columns'].append(referenced_column)
                else:
                    all_constraints[table_name]['foreign_keys'].append({
                        'constraint_name': constraint_name,
                        'columns': [column_name] if column_name else [],
                        'referenced_table': referenced_table,
                        'referenced_columns': [referenced_column] if referenced_column else [],
                        'update_rule': update_rule,
                        'delete_rule': delete_rule,
                        'match_option': match_option
                    })

            elif constraint_type == 'UNIQUE':
                # Verificar se já existe esta UK
                existing_uk = None
                for uk in all_constraints[table_name]['unique_keys']:
                    if uk['constraint_name'] == constraint_name:
                        existing_uk = uk
                        break

                if existing_uk:
                    if column_name and column_name not in existing_uk['columns']:
                        existing_uk['columns'].append(column_name)
                else:
                    all_constraints[table_name]['unique_keys'].append({
                        'constraint_name': constraint_name,
                        'columns': [column_name] if column_name else [],
                        'index_name': index_name
                    })

            elif constraint_type == 'CHECK':
                # Para CHECK constraints, tentar obter a definição
                existing_check = None
                for chk in all_constraints[table_name]['check_constraints']:
                    if chk['constraint_name'] == constraint_name:
                        existing_check = chk
                        break

                if not existing_check:
                    all_constraints[table_name]['check_constraints'].append({
                        'constraint_name': constraint_name,
                        'definition': 'Check constraint definition not available'
                    })

    except Exception as e:
        logger.error(f"Erro ao extrair constraints: {e}")

    cursor.close()

    # Detectar constraints implícitas (campos que parecem chaves mas não têm constraint)
    logger.info("Detectando possíveis constraints implícitas...")
    detect_implicit_constraints(connection, all_constraints)

    return all_constraints


def detect_implicit_constraints(connection, all_constraints):
    """
    NOVO: Detecta constraints implícitas baseadas em padrões dos nomes das colunas.
    """
    cursor = connection.cursor()

    # Query para encontrar campos que podem ser chaves implícitas
    implicit_keys_query = """
                          SELECT rf.rdb$relation_name as table_name, \
                                 rf.rdb$field_name    as column_name, \
                                 f.rdb$field_type     as field_type, \
                                 rf.rdb$null_flag     as not_null
                          FROM rdb$relation_fields rf
                                   JOIN rdb$fields f ON f.rdb$field_name = rf.rdb$field_source
                                   JOIN rdb$relations r ON r.rdb$relation_name = rf.rdb$relation_name
                          WHERE r.rdb$view_blr IS NULL
                            AND rf.rdb$relation_name NOT LIKE 'RDB$%'
                            AND (
                              UPPER(rf.rdb$field_name) LIKE '%ID' OR
                              UPPER(rf.rdb$field_name) LIKE '%CODIGO%' OR
                              UPPER(rf.rdb$field_name) LIKE '%KEY%' OR
                              UPPER(rf.rdb$field_name) LIKE 'ID_%' OR
                              rf.rdb$field_name = 'ID'
                              )
                          ORDER BY rf.rdb$relation_name ASC, rf.rdb$field_name ASC \
                          """

    try:
        cursor.execute(implicit_keys_query)
        potential_keys = cursor.fetchall()

        for row in potential_keys:
            table_name = row[0].strip() if row[0] else ''
            column_name = row[1].strip() if row[1] else ''
            field_type = row[2] if row[2] else 0
            not_null = row[3] == 1 if row[3] else False

            if table_name in all_constraints:
                # Verificar se já existe uma PK formal para esta tabela
                has_formal_pk = len(all_constraints[table_name]['primary_keys']) > 0

                # Se não tem PK formal e o campo parece ser uma chave
                if not has_formal_pk and not_null and 'id' in column_name.lower():
                    if 'implicit_keys' not in all_constraints[table_name]:
                        all_constraints[table_name]['implicit_keys'] = []

                    all_constraints[table_name]['implicit_keys'].append({
                        'column_name': column_name,
                        'likely_primary_key': True,
                        'reason': 'ID field without formal constraint'
                    })

                # Detectar possíveis FKs implícitas
                if column_name.lower().endswith('_id') or column_name.lower().startswith('id_'):
                    # Verificar se não é uma FK formal
                    is_formal_fk = any(
                        column_name in fk['columns']
                        for fk in all_constraints[table_name]['foreign_keys']
                    )

                    if not is_formal_fk:
                        if 'implicit_keys' not in all_constraints[table_name]:
                            all_constraints[table_name]['implicit_keys'] = []

                        all_constraints[table_name]['implicit_keys'].append({
                            'column_name': column_name,
                            'likely_foreign_key': True,
                            'reason': 'ID field pattern suggests foreign key'
                        })

    except Exception as e:
        logger.warning(f"Erro ao detectar constraints implícitas: {e}")

    cursor.close()


def extract_enhanced_indexes(connection):
    """
    APRIMORADO: Extrai índices com informações detalhadas.
    """
    cursor = connection.cursor()
    all_indexes = {}

    logger.info("Extraindo índices detalhados...")

    indexes_query = """
                    SELECT i.rdb$relation_name    as table_name, \
                           i.rdb$index_name       as index_name, \
                           i.rdb$unique_flag      as is_unique, \
                           i.rdb$index_inactive   as is_inactive, \
                           i.rdb$index_type       as index_type, \
                           i.rdb$description      as description, \
                           seg.rdb$field_name     as column_name, \
                           seg.rdb$field_position as column_position
                    FROM rdb$indices i
                             LEFT JOIN rdb$index_segments seg ON i.rdb$index_name = seg.rdb$index_name
                    WHERE i.rdb$relation_name IS NOT NULL
                      AND i.rdb$relation_name NOT LIKE 'RDB$%'
                    ORDER BY i.rdb$relation_name ASC, i.rdb$index_name ASC, seg.rdb$field_position ASC \
                    """

    try:
        cursor.execute(indexes_query)

        for row in cursor.fetchall():
            table_name = row[0].strip() if row[0] else ''
            index_name = row[1].strip() if row[1] else ''
            is_unique = row[2] == 1 if row[2] is not None else False
            is_inactive = row[3] == 1 if row[3] is not None else False
            index_type = row[4] if row[4] else 0
            description = row[5].strip() if row[5] else ''
            column_name = row[6].strip() if row[6] else ''
            column_position = row[7] if row[7] else 0

            if table_name not in all_indexes:
                all_indexes[table_name] = []

            # Procurar se o índice já existe na lista
            existing_index = None
            for idx in all_indexes[table_name]:
                if idx['name'] == index_name:
                    existing_index = idx
                    break

            if existing_index:
                # Adicionar coluna ao índice existente
                if column_name and column_name not in existing_index['columns']:
                    existing_index['columns'].append(column_name)
            else:
                # Criar novo índice
                all_indexes[table_name].append({
                    'name': index_name,
                    'unique': is_unique,
                    'active': not is_inactive,
                    'type': index_type,
                    'description': description,
                    'columns': [column_name] if column_name else []
                })

    except Exception as e:
        logger.error(f"Erro ao extrair índices: {e}")

    cursor.close()
    return all_indexes


def extract_table_data_samples(connection, table_names, max_samples=MAX_SAMPLE_ROWS):
    """
    NOVO: Extrai amostras de dados das tabelas para análise enriquecida.
    """
    logger.info(f"Extraindo amostras de dados de {min(len(table_names), MAX_SAMPLE_TABLES)} tabelas...")

    table_samples = {}
    processed_tables = 0

    # Limitar o número de tabelas processadas para performance
    tables_to_process = table_names[:MAX_SAMPLE_TABLES]

    for table_name in tqdm(tables_to_process, desc="Coletando amostras de dados"):
        try:
            cursor = connection.cursor()

            # Tentar diferentes estratégias de amostragem
            sample_strategies = [
                f"SELECT FIRST {max_samples} * FROM {table_name} ORDER BY 1 ASC",
                f"SELECT * FROM {table_name} ROWS {max_samples}",
                f"SELECT * FROM {table_name}"
            ]

            samples = []
            columns_info = []

            for strategy in sample_strategies:
                try:
                    cursor.execute(strategy)

                    # Obter informações das colunas
                    columns_info = [
                        {
                            'name': desc[0],
                            'type_code': desc[1],
                            'display_size': desc[2] if desc[2] else None,
                            'internal_size': desc[3] if desc[3] else None,
                            'precision': desc[4] if desc[4] else None,
                            'scale': desc[5] if desc[5] else None,
                            'null_ok': desc[6] if desc[6] else None
                        }
                        for desc in cursor.description
                    ]

                    # Obter amostras limitadas
                    rows = cursor.fetchmany(max_samples)

                    for row in rows:
                        sample_row = {}
                        for i, value in enumerate(row):
                            col_name = columns_info[i]['name'] if i < len(columns_info) else f"col_{i}"
                            sample_row[col_name] = convert_sample_value(value)
                        samples.append(sample_row)

                    if samples:
                        break  # Sucesso, parar de tentar estratégias

                except Exception as strategy_error:
                    logger.debug(f"Estratégia falhou para {table_name}: {strategy} - {strategy_error}")
                    continue

            cursor.close()

            # Analisar as amostras coletadas
            if samples:
                analysis = analyze_sample_data(table_name, samples, columns_info)
                table_samples[table_name] = {
                    'samples': samples,
                    'columns_info': columns_info,
                    'analysis': analysis,
                    'sample_count': len(samples)
                }
            else:
                table_samples[table_name] = {
                    'samples': [],
                    'columns_info': [],
                    'analysis': {'error': 'No data available or access denied'},
                    'sample_count': 0
                }

            processed_tables += 1

            # Pequena pausa para não sobrecarregar o banco
            time.sleep(0.1)

        except Exception as e:
            logger.warning(f"Erro ao extrair amostras de {table_name}: {e}")
            table_samples[table_name] = {
                'samples': [],
                'columns_info': [],
                'analysis': {'error': str(e)},
                'sample_count': 0
            }

    logger.info(f"Amostras extraídas de {processed_tables} tabelas")
    return table_samples


def convert_sample_value(value):
    """
    NOVO: Converte valores das amostras para formatos JSON-serializáveis.
    """
    if value is None:
        return None
    elif isinstance(value, (datetime, date)):
        return value.isoformat()
    elif isinstance(value, Decimal):
        return float(value)
    elif isinstance(value, (bytes, bytearray)):
        return f"<BLOB:{len(value)} bytes>"
    elif isinstance(value, str):
        # Truncar strings muito longas
        return value[:MAX_STRING_LENGTH] + "..." if len(value) > MAX_STRING_LENGTH else value
    else:
        return str(value)


def analyze_sample_data(table_name, samples, columns_info):
    """
    NOVO: Analisa as amostras de dados para extrair insights.
    """
    if not samples:
        return {'error': 'No samples to analyze'}

    analysis = {
        'data_quality': {},
        'column_patterns': {},
        'business_insights': [],
        'data_relationships': [],
        'value_distributions': {}
    }

    # Análise por coluna
    for col_info in columns_info:
        col_name = col_info['name']
        values = [sample.get(col_name) for sample in samples]

        # Estatísticas básicas
        non_null_values = [v for v in values if v is not None]
        null_count = len(values) - len(non_null_values)
        null_percentage = (null_count / len(values)) * 100 if values else 0

        column_analysis = {
            'null_percentage': null_percentage,
            'unique_count': len(set(str(v) for v in non_null_values)),
            'sample_values': list(set(str(v) for v in non_null_values))[:5],  # Primeiros 5 valores únicos
        }

        # Análise de padrões específicos
        if non_null_values:
            # Detectar padrões em strings
            if all(isinstance(v, str) for v in non_null_values):
                # Email pattern
                if any('@' in str(v) for v in non_null_values):
                    column_analysis['pattern'] = 'email'
                    analysis['business_insights'].append(f"{col_name} contains email addresses")

                # Phone pattern
                elif any(re.search(r'\d{8,}', str(v)) for v in non_null_values):
                    column_analysis['pattern'] = 'phone_like'
                    analysis['business_insights'].append(f"{col_name} contains phone-like numbers")

                # CPF/CNPJ pattern
                elif any(re.search(r'\d{11}|\d{14}', str(v).replace('.', '').replace('-', '').replace('/', ''))
                         for v in non_null_values):
                    column_analysis['pattern'] = 'document'
                    analysis['business_insights'].append(f"{col_name} contains document numbers")

            # Análise numérica
            numeric_values = []
            for v in non_null_values:
                try:
                    if isinstance(v, (int, float)):
                        numeric_values.append(float(v))
                    elif isinstance(v, str) and v.replace('.', '').replace('-', '').isdigit():
                        numeric_values.append(float(v))
                except:
                    pass

            if numeric_values:
                column_analysis['numeric_stats'] = {
                    'min': min(numeric_values),
                    'max': max(numeric_values),
                    'avg': statistics.mean(numeric_values) if numeric_values else 0,
                    'has_negative': any(v < 0 for v in numeric_values),
                    'has_decimals': any(v != int(v) for v in numeric_values)
                }

        analysis['column_patterns'][col_name] = column_analysis

    # Análise de relacionamentos baseada em nomes de colunas
    column_names = [col['name'].lower() for col in columns_info]

    if any('id' in name for name in column_names):
        analysis['data_relationships'].append("Table has ID columns suggesting entity relationships")

    if any(name.endswith('_id') for name in column_names):
        fk_columns = [name for name in column_names if name.endswith('_id')]
        analysis['data_relationships'].append(f"Potential foreign keys: {', '.join(fk_columns)}")

    # Insights de negócio baseados no nome da tabela
    table_lower = table_name.lower()
    business_categories = {
        'cliente': 'Customer master data - Critical for CRM and sales',
        'produto': 'Product catalog - Essential for inventory management',
        'pedido': 'Order transactions - Key for business metrics',
        'fornecedor': 'Supplier data - Important for procurement',
        'usuario': 'User management - Security and access control',
        'pagamento': 'Payment transactions - Financial operations',
        'estoque': 'Inventory data - Stock management',
        'venda': 'Sales transactions - Revenue tracking'
    }

    for keyword, insight in business_categories.items():
        if keyword in table_lower:
            analysis['business_insights'].append(insight)
            break

    return analysis


def extract_enhanced_schema_with_samples(connection):
    """
    VERSÃO PRINCIPAL APRIMORADA: Extração completa com amostras de dados.
    """
    cursor = connection.cursor()
    schema = {
        'tables': {},
        'views': {},
        'procedures': [],
        'triggers': [],
        'relationships': [],
        'metadata': {
            'extraction_date': datetime.now().isoformat(),
            'total_objects': 0,
            'extraction_config': {
                'max_sample_rows': MAX_SAMPLE_ROWS,
                'max_sample_tables': MAX_SAMPLE_TABLES,
                'include_data_samples': True
            }
        }
    }

    logger.info("Extraindo estrutura básica das tabelas...")

    # Query aprimorada para tabelas e colunas
    table_query = """
                  SELECT rf.rdb$relation_name  as table_name, \
                         rf.rdb$field_name     as column_name, \
                         CASE f.rdb$field_type \
                             WHEN 7 THEN 'SMALLINT' \
                             WHEN 8 THEN 'INTEGER' \
                             WHEN 9 THEN 'QUAD' \
                             WHEN 10 THEN 'FLOAT' \
                             WHEN 11 THEN 'D_FLOAT' \
                             WHEN 12 THEN 'DATE' \
                             WHEN 13 THEN 'TIME' \
                             WHEN 14 THEN 'CHAR' \
                             WHEN 16 THEN 'BIGINT' \
                             WHEN 27 THEN 'DOUBLE' \
                             WHEN 35 THEN 'TIMESTAMP' \
                             WHEN 37 THEN 'VARCHAR' \
                             WHEN 261 THEN 'BLOB' \
                             ELSE 'UNKNOWN' \
                             END               as data_type, \
                         f.rdb$field_length    as field_length, \
                         f.rdb$field_scale     as field_scale, \
                         rf.rdb$description    as column_description, \
                         rf.rdb$null_flag      as not_null, \
                         rf.rdb$default_source as default_value, \
                         rf.rdb$field_position as field_position
                  FROM rdb$relation_fields rf
                           JOIN rdb$fields f ON f.rdb$field_name = rf.rdb$field_source
                           JOIN rdb$relations r ON r.rdb$relation_name = rf.rdb$relation_name
                  WHERE r.rdb$view_blr IS NULL
                    AND rf.rdb$relation_name NOT LIKE 'RDB$%'
                    AND rf.rdb$relation_name NOT LIKE 'MON$%'
                  ORDER BY rf.rdb$relation_name ASC, rf.rdb$field_position ASC \
                  """

    cursor.execute(table_query)

    # Processar resultados das tabelas
    for row in cursor.fetchall():
        table_name = row[0].strip() if row[0] else ''
        column_name = row[1].strip() if row[1] else ''
        data_type = row[2] if row[2] else 'UNKNOWN'
        field_length = row[3] if row[3] else None
        field_scale = row[4] if row[4] else None
        column_description = row[5].strip() if row[5] else None
        not_null = row[6] == 1 if row[6] is not None else False
        default_value = row[7].strip() if row[7] else None
        field_position = row[8] if row[8] else 0

        if table_name not in schema['tables']:
            schema['tables'][table_name] = {
                'columns': [],
                'constraints': {
                    'primary_keys': [],
                    'foreign_keys': [],
                    'unique_keys': [],
                    'check_constraints': [],
                    'implicit_keys': []
                },
                'indexes': [],
                'statistics': {
                    'estimated_rows': 0,
                    'table_size_kb': 0,
                    'has_data': False
                },
                'data_samples': {
                    'samples': [],
                    'analysis': {},
                    'sample_count': 0
                },
                'business_context': {
                    'category': 'unknown',
                    'purpose': '',
                    'importance_score': 0
                },
                'recommended_queries': []
            }

        # Adicionar informações da coluna
        column_info = {
            'name': column_name,
            'type': data_type,
            'length': field_length,
            'scale': field_scale,
            'description': column_description,
            'nullable': not not_null,
            'default_value': default_value,
            'position': field_position,
            'is_likely_key': 'id' in column_name.lower() or column_name.lower().endswith('_id')
        }

        schema['tables'][table_name]['columns'].append(column_info)

    cursor.close()

    # Extrair constraints aprimoradas
    logger.info("Extraindo constraints aprimoradas...")
    try:
        all_constraints = extract_enhanced_constraints(connection)
        for table_name in schema['tables']:
            if table_name in all_constraints:
                schema['tables'][table_name]['constraints'] = all_constraints[table_name]
    except Exception as e:
        logger.warning(f"Falha ao extrair constraints: {e}")

    # Extrair índices aprimorados
    logger.info("Extraindo índices aprimorados...")
    try:
        all_indexes = extract_enhanced_indexes(connection)
        for table_name in schema['tables']:
            if table_name in all_indexes:
                schema['tables'][table_name]['indexes'] = all_indexes[table_name]
    except Exception as e:
        logger.warning(f"Falha ao extrair índices: {e}")

    # Extrair estatísticas das tabelas
    logger.info("Extraindo estatísticas das tabelas...")
    try:
        table_names = list(schema['tables'].keys())
        table_stats = extract_table_statistics(connection, table_names)
        for table_name in schema['tables']:
            if table_name in table_stats:
                schema['tables'][table_name]['statistics'] = table_stats[table_name]
    except Exception as e:
        logger.warning(f"Falha ao extrair estatísticas: {e}")

    # NOVO: Extrair amostras de dados
    logger.info("Extraindo amostras de dados das tabelas...")
    try:
        table_names = list(schema['tables'].keys())
        table_samples = extract_table_data_samples(connection, table_names)
        for table_name in schema['tables']:
            if table_name in table_samples:
                schema['tables'][table_name]['data_samples'] = table_samples[table_name]
    except Exception as e:
        logger.warning(f"Falha ao extrair amostras de dados: {e}")

    # Extrair views
    logger.info("Extraindo views...")
    try:
        cursor = connection.cursor()
        view_query = """
                     SELECT r.rdb$relation_name as view_name, \
                            r.rdb$description   as description, \
                            r.rdb$view_source   as view_definition
                     FROM rdb$relations r
                     WHERE r.rdb$view_blr IS NOT NULL
                       AND r.rdb$relation_name NOT LIKE 'RDB$%'
                       AND r.rdb$relation_name NOT LIKE 'MON$%'
                     ORDER BY r.rdb$relation_name ASC \
                     """
        cursor.execute(view_query)

        for row in cursor.fetchall():
            view_name = row[0].strip() if row[0] else ''
            description = row[1].strip() if row[1] else None
            view_definition = row[2] if row[2] else 'Definition not available'

            schema['views'][view_name] = {
                'description': description,
                'definition': view_definition,
                'complexity_score': len(view_definition.split()) if view_definition else 0,
                'recommended_queries': [
                    f"SELECT * FROM {view_name} ORDER BY 1 ASC",
                    f"SELECT COUNT(*) as total_rows FROM {view_name}"
                ]
            }
        cursor.close()
        logger.info(f"Extraídas {len(schema['views'])} views")
    except Exception as e:
        logger.warning(f"Falha ao extrair views: {e}")

    # Extrair procedures com código completo
    logger.info("Extraindo procedures com código fonte...")
    try:
        schema['procedures'] = extract_procedures_with_complete_source(connection)
    except Exception as e:
        logger.warning(f"Falha ao extrair procedures: {e}")

    # Extrair triggers
    logger.info("Extraindo triggers...")
    try:
        cursor = connection.cursor()
        trigger_query = """
                        SELECT t.rdb$trigger_name     as trigger_name, \
                               t.rdb$relation_name    as table_name, \
                               t.rdb$trigger_source   as trigger_source, \
                               t.rdb$trigger_type     as trigger_type, \
                               t.rdb$trigger_sequence as trigger_sequence, \
                               t.rdb$trigger_inactive as is_inactive, \
                               t.rdb$description      as description
                        FROM rdb$triggers t
                        WHERE t.rdb$trigger_name NOT LIKE 'RDB$%'
                          AND t.rdb$trigger_name NOT LIKE 'CHECK_%'
                          AND t.rdb$trigger_name NOT LIKE 'INTEG_%'
                        ORDER BY t.rdb$relation_name ASC, t.rdb$trigger_name ASC \
                        """
        cursor.execute(trigger_query)

        for row in cursor.fetchall():
            trigger_name = row[0].strip() if row[0] else ''
            table_name = row[1].strip() if row[1] else None
            trigger_source = row[2] if row[2] else 'Source not available'
            trigger_type = row[3] if row[3] else None
            trigger_sequence = row[4] if row[4] else 0
            is_inactive = row[5] == 1 if row[5] else False
            description = row[6].strip() if row[6] else None

            # Determinar tipo do trigger
            trigger_timing = 'UNKNOWN'
            trigger_event = 'UNKNOWN'
            if trigger_type is not None:
                if trigger_type & 1:  # BEFORE
                    trigger_timing = 'BEFORE'
                elif trigger_type & 2:  # AFTER
                    trigger_timing = 'AFTER'

                if trigger_type & 4:  # INSERT
                    trigger_event = 'INSERT'
                elif trigger_type & 8:  # UPDATE
                    trigger_event = 'UPDATE'
                elif trigger_type & 16:  # DELETE
                    trigger_event = 'DELETE'

            schema['triggers'].append({
                'name': trigger_name,
                'table_name': table_name,
                'source': trigger_source,
                'timing': trigger_timing,
                'event': trigger_event,
                'sequence': trigger_sequence,
                'active': not is_inactive,
                'description': description,
                'complexity_score': len(trigger_source.split()) if trigger_source else 0
            })

        cursor.close()
        logger.info(f"Extraídos {len(schema['triggers'])} triggers")
    except Exception as e:
        logger.warning(f"Falha ao extrair triggers: {e}")

    # Análise de contexto de negócio aprimorada
    logger.info("Aplicando análise de contexto de negócio...")
    for table_name, table_data in tqdm(schema['tables'].items(), desc="Analisando contexto"):
        schema['tables'][table_name]['business_context'] = analyze_enhanced_business_context(
            table_name,
            table_data['columns'],
            table_data['constraints'],
            table_data['data_samples']
        )

        # Gerar queries recomendadas
        schema['tables'][table_name]['recommended_queries'] = generate_recommended_queries(
            table_name,
            table_data['columns'],
            table_data['constraints'],
            table_data['data_samples']
        )

    # Detectar relacionamentos entre tabelas
    logger.info("Detectando relacionamentos entre tabelas...")
    schema['relationships'] = detect_table_relationships(schema['tables'])

    # Atualizar metadados finais
    schema['metadata']['total_objects'] = (
            len(schema['tables']) +
            len(schema['views']) +
            len(schema['procedures']) +
            len(schema['triggers'])
    )

    tables_with_data = sum(1 for table in schema['tables'].values()
                           if table['statistics'].get('has_data', False))

    schema['metadata']['summary'] = {
        'tables_with_data': tables_with_data,
        'total_columns': sum(len(table['columns']) for table in schema['tables'].values()),
        'tables_with_constraints': sum(1 for table in schema['tables'].values()
                                       if (len(table['constraints']['primary_keys']) > 0 or
                                           len(table['constraints']['foreign_keys']) > 0)),
        'procedures_with_source': sum(1 for proc in schema['procedures']
                                      if proc.get('has_complete_source', False)),
        'active_triggers': sum(1 for trigger in schema['triggers']
                               if trigger.get('active', True))
    }

    return schema


def extract_table_statistics(connection, table_names):
    """
    APRIMORADO: Extrai estatísticas detalhadas das tabelas.
    """
    logger.info("Coletando estatísticas das tabelas...")

    statistics = {}

    for table_name in tqdm(table_names[:30], desc="Coletando estatísticas"):  # Limitar para performance
        try:
            cursor = connection.cursor()

            # Contar registros
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
                row_count = cursor.fetchone()[0] or 0
            except:
                row_count = 0

            # Tentar obter estatísticas do sistema (se disponível)
            table_size_kb = 0
            try:
                # Firebird 3.0+ system statistics
                size_query = """
                             SELECT COALESCE(SUM(MON$PAGE_SIZE * MON$PAGE_BUFFERS), 0) / 1024 as size_kb
                             FROM MON$IO_STATS
                             WHERE MON$STAT_GROUP = 1 \
                             """
                cursor.execute(size_query)
                result = cursor.fetchone()
                if result:
                    table_size_kb = result[0] or 0
            except:
                # Fallback: estimar baseado no número de registros
                table_size_kb = max(1, row_count * 0.1)  # Estimativa básica

            statistics[table_name] = {
                'estimated_rows': row_count,
                'table_size_kb': table_size_kb,
                'has_data': row_count > 0,
                'density_score': min(100, max(0, (row_count / 1000) * 10)) if row_count else 0  # Score 0-100
            }

            cursor.close()

        except Exception as e:
            logger.debug(f"Erro ao obter estatísticas de {table_name}: {e}")
            statistics[table_name] = {
                'estimated_rows': 0,
                'table_size_kb': 0,
                'has_data': False,
                'density_score': 0
            }

    return statistics


def extract_procedures_with_complete_source(connection):
    """
    APRIMORADO: Extrai procedures com análise completa do código fonte.
    """
    cursor = connection.cursor()
    procedures = []

    logger.info("Extraindo procedures com análise de código...")

    procedure_query = """
                      SELECT p.rdb$procedure_name    as procedure_name, \
                             p.rdb$procedure_source  as procedure_source, \
                             p.rdb$description       as description, \
                             p.rdb$procedure_inputs  as input_params, \
                             p.rdb$procedure_outputs as output_params
                      FROM rdb$procedures p
                      WHERE p.rdb$procedure_name NOT LIKE 'RDB$%'
                        AND p.rdb$procedure_name NOT LIKE 'MON$%'
                      ORDER BY p.rdb$procedure_name ASC \
                      """

    try:
        cursor.execute(procedure_query)

        for row in cursor.fetchall():
            proc_name = row[0].strip() if row[0] else 'UNNAMED'
            proc_source = row[1] if row[1] else None
            description = row[2].strip() if row[2] else None
            input_params = row[3] if row[3] else 0
            output_params = row[4] if row[4] else 0

            # Análise do código fonte
            source_analysis = analyze_procedure_source(proc_source) if proc_source else {}

            procedures.append({
                'name': proc_name,
                'source': proc_source,
                'description': description,
                'input_parameters': input_params,
                'output_parameters': output_params,
                'has_complete_source': proc_source is not None and len(proc_source.strip()) > 10,
                'source_analysis': source_analysis,
                'complexity_score': source_analysis.get('complexity_score', 0),
                'operations': source_analysis.get('operations', []),
                'tables_referenced': source_analysis.get('tables_referenced', [])
            })

        cursor.close()
        logger.info(f"Extraídas {len(procedures)} procedures com análise de código")

    except Exception as e:
        logger.error(f"Erro ao extrair procedures: {e}")
        cursor.close()

    return procedures


def analyze_procedure_source(source):
    """
    NOVO: Analisa o código fonte de uma procedure para extrair insights.
    """
    if not source:
        return {'error': 'No source code available'}

    source_upper = source.upper()
    source_lines = source.split('\n')

    analysis = {
        'complexity_score': 0,
        'operations': [],
        'tables_referenced': [],
        'has_loops': False,
        'has_conditions': False,
        'has_exceptions': False,
        'estimated_execution_complexity': 'LOW'
    }

    # Detectar operações SQL
    sql_operations = {
        'SELECT': source_upper.count('SELECT'),
        'INSERT': source_upper.count('INSERT'),
        'UPDATE': source_upper.count('UPDATE'),
        'DELETE': source_upper.count('DELETE'),
        'EXECUTE': source_upper.count('EXECUTE')
    }

    analysis['operations'] = [op for op, count in sql_operations.items() if count > 0]

    # Calcular score de complexidade
    complexity_score = len(source_lines)
    complexity_score += sum(sql_operations.values()) * 2

    # Detectar estruturas de controle
    control_structures = ['IF', 'WHILE', 'FOR', 'LOOP', 'CASE']
    for struct in control_structures:
        if struct in source_upper:
            complexity_score += 5
            if struct in ['WHILE', 'FOR', 'LOOP']:
                analysis['has_loops'] = True
            if struct in ['IF', 'CASE']:
                analysis['has_conditions'] = True

    # Detectar tratamento de exceções
    if 'EXCEPTION' in source_upper or 'WHEN' in source_upper:
        analysis['has_exceptions'] = True
        complexity_score += 3

    # Tentar extrair nomes de tabelas referenciadas
    # Regex simples para capturar tabelas após FROM, JOIN, UPDATE, INSERT INTO
    table_patterns = [
        r'FROM\s+([A-Za-z_][A-Za-z0-9_]*)',
        r'JOIN\s+([A-Za-z_][A-Za-z0-9_]*)',
        r'UPDATE\s+([A-Za-z_][A-Za-z0-9_]*)',
        r'INSERT\s+INTO\s+([A-Za-z_][A-Za-z0-9_]*)'
    ]

    tables_found = set()
    for pattern in table_patterns:
        matches = re.finditer(pattern, source_upper)
        for match in matches:
            table_name = match.group(1)
            if not table_name.startswith('RDB') and not table_name.startswith('MON'):
                tables_found.add(table_name)

    analysis['tables_referenced'] = list(tables_found)

    # Determinar complexidade estimada
    if complexity_score < 20:
        analysis['estimated_execution_complexity'] = 'LOW'
    elif complexity_score < 50:
        analysis['estimated_execution_complexity'] = 'MEDIUM'
    else:
        analysis['estimated_execution_complexity'] = 'HIGH'

    analysis['complexity_score'] = complexity_score

    return analysis


def analyze_enhanced_business_context(table_name, columns, constraints, data_samples):
    """
    APRIMORADO: Análise de contexto de negócio com base em dados reais.
    """
    context = {
        'category': 'unknown',
        'purpose': '',
        'importance_score': 0,
        'key_fields': [],
        'data_patterns': [],
        'business_rules': [],
        'data_quality_indicators': {}
    }

    table_lower = table_name.lower()
    column_names_lower = [col['name'].lower() for col in columns]

    # Categorização aprimorada
    business_categories = {
        'master_data': {
            'keywords': ['cliente', 'customer', 'produto', 'product', 'fornecedor', 'supplier',
                         'funcionario', 'employee', 'usuario', 'user', 'pessoa', 'person'],
            'score': 90,
            'purpose': 'Master data - Core business entities'
        },
        'transactional': {
            'keywords': ['pedido', 'order', 'venda', 'sale', 'compra', 'purchase', 'movimento',
                         'transaction', 'pagamento', 'payment', 'fatura', 'invoice'],
            'score': 95,
            'purpose': 'Transactional data - Business operations'
        },
        'financial': {
            'keywords': ['conta', 'account', 'financeiro', 'financial', 'titulo', 'receivable',
                         'receber', 'pagar', 'payable', 'caixa', 'cash'],
            'score': 85,
            'purpose': 'Financial data - Accounting and treasury'
        },
        'configuration': {
            'keywords': ['config', 'parametro', 'parameter', 'setup', 'opcao', 'option'],
            'score': 60,
            'purpose': 'Configuration data - System settings'
        },
        'audit': {
            'keywords': ['log', 'audit', 'historico', 'history', 'controle', 'control'],
            'score': 70,
            'purpose': 'Audit data - System monitoring'
        },
        'security': {
            'keywords': ['perfil', 'profile', 'permissao', 'permission', 'acesso', 'access'],
            'score': 80,
            'purpose': 'Security data - Access control'
        }
    }

    # Identificar categoria com maior pontuação
    best_category = 'unknown'
    best_score = 0

    for category, config in business_categories.items():
        score = 0
        for keyword in config['keywords']:
            if keyword in table_lower:
                score = config['score']
                break

        if score > best_score:
            best_score = score
            best_category = category
            context['purpose'] = config['purpose']

    context['category'] = best_category
    context['importance_score'] = best_score

    # Identificar campos-chave
    key_patterns = {
        'primary_keys': [col['name'] for col in columns if
                         col['name'].lower() in ['id', 'codigo', 'key'] or
                         col['name'].lower().endswith('_id') and not col['name'].lower().endswith('_fk')],
        'foreign_keys': [col['name'] for col in columns if
                         col['name'].lower().endswith('_id') or
                         col['name'].lower().startswith('id_')],
        'descriptive_fields': [col['name'] for col in columns if
                               any(desc in col['name'].lower() for desc in
                                   ['nome', 'name', 'descricao', 'description', 'titulo', 'title'])],
        'status_fields': [col['name'] for col in columns if
                          any(status in col['name'].lower() for status in
                              ['status', 'situacao', 'ativo', 'active', 'flag'])],
        'date_fields': [col['name'] for col in columns if
                        any(date_word in col['name'].lower() for date_word in
                            ['data', 'date', 'created', 'updated', 'dt_'])],
        'value_fields': [col['name'] for col in columns if
                         any(value in col['name'].lower() for value in
                             ['valor', 'value', 'preco', 'price', 'amount', 'total'])]
    }

    for pattern_name, fields in key_patterns.items():
        if fields:
            context['data_patterns'].append(f"{pattern_name}: {', '.join(fields[:3])}")
            context['key_fields'].extend(fields[:3])

    # Análise baseada em constraints
    # Ensure implicit_keys field exists
    if 'implicit_keys' not in constraints:
        constraints['implicit_keys'] = []
        
    if constraints['primary_keys']:
        context['business_rules'].append("Has formal primary key constraints")
        context['importance_score'] += 10
    elif constraints.get('implicit_keys'):
        context['business_rules'].append("Has implicit key fields")
        context['importance_score'] += 5


    if constraints['foreign_keys']:
        fk_count = len(constraints['foreign_keys'])
        context['business_rules'].append(f"References {fk_count} other table(s)")
        context['importance_score'] += min(20, fk_count * 5)

    # Análise baseada em amostras de dados
    if data_samples and data_samples.get('analysis'):
        analysis = data_samples['analysis']

        if 'business_insights' in analysis:
            context['business_rules'].extend(analysis['business_insights'])

        # Indicadores de qualidade dos dados
        if 'column_patterns' in analysis:
            total_columns = len(analysis['column_patterns'])
            null_percentages = []

            for col_name, col_analysis in analysis['column_patterns'].items():
                null_pct = col_analysis.get('null_percentage', 0)
                null_percentages.append(null_pct)

            avg_null_pct = statistics.mean(null_percentages) if null_percentages else 0

            context['data_quality_indicators'] = {
                'completeness_score': 100 - avg_null_pct,
                'has_data_samples': data_samples.get('sample_count', 0) > 0,
                'columns_analyzed': total_columns
            }

    return context


def generate_recommended_queries(table_name, columns, constraints, data_samples):
    """
    NOVO: Gera queries SQL recomendadas baseadas na estrutura e dados da tabela.
    """
    queries = []

    # Queries básicas
    main_columns = [col['name'] for col in columns[:5]]  # Primeiras 5 colunas

    queries.extend([
        {
            'name': 'Basic Selection',
            'sql': f"SELECT {', '.join(main_columns)} FROM {table_name} ORDER BY {main_columns[0]} ASC",
            'purpose': 'View basic table data'
        },
        {
            'name': 'Row Count',
            'sql': f"SELECT COUNT(*) as total_rows FROM {table_name}",
            'purpose': 'Get total number of records'
        }
    ])

    # Queries baseadas em constraints
    if constraints['primary_keys']:
        pk_columns = []
        for pk in constraints['primary_keys']:
            pk_columns.extend(pk.get('columns', []))

        if pk_columns:
            queries.append({
                'name': 'Primary Key Analysis',
                'sql': f"SELECT {', '.join(pk_columns)}, COUNT(*) as frequency FROM {table_name} GROUP BY {', '.join(pk_columns)} ORDER BY frequency DESC",
                'purpose': 'Analyze primary key distribution'
            })

    # Queries para campos de data
    date_columns = [col['name'] for col in columns
                    if col['type'] in ['DATE', 'TIMESTAMP'] or
                    any(date_word in col['name'].lower()
                        for date_word in ['data', 'date', 'dt_'])]

    if date_columns:
        date_col = date_columns[0]
        queries.extend([
            {
                'name': 'Recent Records',
                'sql': f"SELECT * FROM {table_name} WHERE {date_col} IS NOT NULL ORDER BY {date_col} DESC FIRST 10",
                'purpose': f'Show most recent records by {date_col}'
            },
            {
                'name': 'Date Range Analysis',
                'sql': f"SELECT MIN({date_col}) as earliest, MAX({date_col}) as latest, COUNT(*) as total FROM {table_name} WHERE {date_col} IS NOT NULL",
                'purpose': f'Analyze date range in {date_col}'
            }
        ])

    # Queries para campos de status
    status_columns = [col['name'] for col in columns
                      if any(status in col['name'].lower()
                             for status in ['status', 'situacao', 'ativo', 'active'])]

    if status_columns:
        status_col = status_columns[0]
        queries.append({
            'name': 'Status Distribution',
            'sql': f"SELECT {status_col}, COUNT(*) as quantity FROM {table_name} GROUP BY {status_col} ORDER BY quantity DESC",
            'purpose': f'Analyze distribution of {status_col}'
        })

    # Queries baseadas em amostras de dados
    if data_samples and data_samples.get('analysis', {}).get('column_patterns'):
        for col_name, col_analysis in data_samples['analysis']['column_patterns'].items():
            # Query para campos com alta variabilidade
            if col_analysis.get('unique_count', 0) > 1:
                queries.append({
                    'name': f'{col_name} Unique Values',
                    'sql': f"SELECT DISTINCT {col_name} FROM {table_name} WHERE {col_name} IS NOT NULL ORDER BY {col_name} ASC",
                    'purpose': f'List unique values in {col_name}'
                })

    # Query de qualidade dos dados
    nullable_columns = [col['name'] for col in columns if col.get('nullable', True)]
    if nullable_columns:
        null_checks = [f"SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) as {col}_nulls"
                       for col in nullable_columns[:5]]  # Limitar a 5 colunas
        queries.append({
            'name': 'Data Quality Check',
            'sql': f"SELECT COUNT(*) as total_rows, {', '.join(null_checks)} FROM {table_name}",
            'purpose': 'Check data completeness'
        })

    return queries[:8]  # Limitar a 8 queries recomendadas


def detect_table_relationships(tables_data):
    """
    NOVO: Detecta relacionamentos entre tabelas baseado em FKs e padrões.
    """
    relationships = []

    logger.info("Detectando relacionamentos entre tabelas...")

    for table_name, table_data in tables_data.items():
        # Relacionamentos via Foreign Keys formais
        for fk in table_data['constraints']['foreign_keys']:
            if fk.get('referenced_table'):
                relationships.append({
                    'type': 'foreign_key',
                    'from_table': table_name,
                    'to_table': fk['referenced_table'],
                    'from_columns': fk.get('columns', []),
                    'to_columns': fk.get('referenced_columns', []),
                    'constraint_name': fk.get('constraint_name'),
                    'update_rule': fk.get('update_rule'),
                    'delete_rule': fk.get('delete_rule'),
                    'confidence': 'HIGH'
                })

        # Relacionamentos implícitos baseados em nomes de colunas
        column_names = [col['name'].lower() for col in table_data['columns']]

        for col_name in column_names:
            if col_name.endswith('_id') and col_name != 'id':
                # Tentar encontrar tabela referenciada
                potential_table = col_name[:-3]  # Remove '_id'

                # Procurar tabela com nome similar
                for other_table in tables_data.keys():
                    if (potential_table in other_table.lower() or
                            other_table.lower() in potential_table):

                        # Verificar se não é um relacionamento já conhecido
                        existing = any(
                            rel['from_table'] == table_name and
                            rel['to_table'] == other_table and
                            col_name in [c.lower() for c in rel.get('from_columns', [])]
                            for rel in relationships
                        )

                        if not existing:
                            relationships.append({
                                'type': 'implicit_reference',
                                'from_table': table_name,
                                'to_table': other_table,
                                'from_columns': [col_name],
                                'to_columns': ['id'],  # Assumir coluna ID padrão
                                'confidence': 'MEDIUM',
                                'reason': f'Column {col_name} suggests reference to {other_table}'
                            })

    logger.info(f"Detectados {len(relationships)} relacionamentos")
    return relationships


def create_enriched_vector_descriptions(schema):
    """
    APRIMORADO: Cria descrições ricas para embedding vetorial com foco em searchabilidade.
    """
    descriptions = []

    logger.info("Gerando descrições enriquecidas para vetorização...")

    # Descrições detalhadas para tabelas
    for table_name, table_data in schema['tables'].items():
        desc_parts = []

        # Nome e categoria
        business_context = table_data.get('business_context', {})
        category = business_context.get('category', 'unknown')
        purpose = business_context.get('purpose', '')

        desc_parts.append(f"Table: {table_name}")
        desc_parts.append(f"Category: {category}")

        if purpose:
            desc_parts.append(f"Purpose: {purpose}")

        # Colunas principais com tipos
        columns = table_data.get('columns', [])[:8]  # Primeiras 8 colunas
        if columns:
            col_descriptions = []
            for col in columns:
                col_desc = f"{col['name']} ({col['type']}"
                if col.get('length'):
                    col_desc += f"({col['length']})"
                if not col.get('nullable', True):
                    col_desc += ", NOT NULL"
                col_desc += ")"
                col_descriptions.append(col_desc)

            desc_parts.append(f"Columns: {', '.join(col_descriptions)}")

        # Constraints
        constraints = table_data.get('constraints', {})
        constraint_info = []

        if constraints.get('primary_keys'):
            pk_cols = []
            for pk in constraints['primary_keys']:
                pk_cols.extend(pk.get('columns', []))
            if pk_cols:
                constraint_info.append(f"PRIMARY KEY({', '.join(pk_cols)})")

        if constraints.get('foreign_keys'):
            for fk in constraints['foreign_keys'][:3]:  # Primeiras 3 FKs
                fk_cols = ', '.join(fk.get('columns', []))
                ref_table = fk.get('referenced_table', 'unknown')
                ref_cols = ', '.join(fk.get('referenced_columns', []))
                constraint_info.append(f"FOREIGN KEY({fk_cols}) REFERENCES {ref_table}({ref_cols})")

        if constraints.get('implicit_keys'):
            implicit_info = []
            for imp in constraints['implicit_keys'][:2]:  # Primeiras 2
                if imp.get('likely_primary_key'):
                    implicit_info.append(f"{imp['column_name']} (likely PK)")
                elif imp.get('likely_foreign_key'):
                    implicit_info.append(f"{imp['column_name']} (likely FK)")
            if implicit_info:
                constraint_info.append(f"Implicit keys: {', '.join(implicit_info)}")

        if constraint_info:
            desc_parts.append(f"Constraints: {'; '.join(constraint_info)}")

        # Estatísticas dos dados
        statistics = table_data.get('statistics', {})
        if statistics.get('has_data'):
            stats_info = []
            if statistics.get('estimated_rows'):
                stats_info.append(f"{statistics['estimated_rows']:,} rows")
            if statistics.get('density_score'):
                stats_info.append(f"density score {statistics['density_score']}")
            if stats_info:
                desc_parts.append(f"Data: {', '.join(stats_info)}")

        # Insights dos dados reais
        data_samples = table_data.get('data_samples', {})
        if data_samples.get('analysis', {}).get('business_insights'):
            insights = data_samples['analysis']['business_insights'][:2]  # Primeiros 2 insights
            desc_parts.append(f"Business insights: {'; '.join(insights)}")

        # Padrões detectados
        data_patterns = business_context.get('data_patterns', [])
        if data_patterns:
            desc_parts.append(f"Data patterns: {'; '.join(data_patterns[:3])}")

        # Score de importância
        importance_score = business_context.get('importance_score', 0)
        if importance_score > 70:
            desc_parts.append(f"High importance (score: {importance_score})")

        # Relacionamentos
        related_tables = []
        for rel in schema.get('relationships', []):
            if rel['from_table'] == table_name:
                related_tables.append(f"→{rel['to_table']}")
            elif rel['to_table'] == table_name:
                related_tables.append(f"←{rel['from_table']}")

        if related_tables:
            desc_parts.append(f"Relations: {', '.join(related_tables[:5])}")

        descriptions.append(". ".join(desc_parts))

    # Descrições para views
    for view_name, view_data in schema['views'].items():
        desc_parts = [f"View: {view_name}"]

        if view_data.get('description'):
            desc_parts.append(f"Description: {view_data['description']}")

        complexity = view_data.get('complexity_score', 0)
        if complexity > 50:
            desc_parts.append(f"Complex view ({complexity} complexity score)")
        elif complexity > 20:
            desc_parts.append(f"Moderate complexity view")
        else:
            desc_parts.append("Simple view")

        desc_parts.append("Database view for complex queries and reporting")

        descriptions.append(". ".join(desc_parts))

    # Descrições para procedures
    for procedure in schema['procedures']:
        proc_name = procedure['name']
        desc_parts = [f"Stored Procedure: {proc_name}"]

        if procedure.get('description'):
            desc_parts.append(f"Description: {procedure['description']}")

        # Análise do código
        source_analysis = procedure.get('source_analysis', {})
        if source_analysis:
            operations = source_analysis.get('operations', [])
            if operations:
                desc_parts.append(f"Operations: {', '.join(operations)}")

            complexity = source_analysis.get('estimated_execution_complexity', 'UNKNOWN')
            desc_parts.append(f"{complexity.lower()} complexity")

            tables_ref = source_analysis.get('tables_referenced', [])
            if tables_ref:
                desc_parts.append(f"References tables: {', '.join(tables_ref[:5])}")

            if source_analysis.get('has_loops'):
                desc_parts.append("contains loops")
            if source_analysis.get('has_conditions'):
                desc_parts.append("contains conditional logic")
            if source_analysis.get('has_exceptions'):
                desc_parts.append("has exception handling")

        # Parâmetros
        input_params = procedure.get('input_parameters', 0)
        output_params = procedure.get('output_parameters', 0)
        if input_params or output_params:
            desc_parts.append(f"Parameters: {input_params} input, {output_params} output")

        descriptions.append(". ".join(desc_parts))

    # Descrições para triggers
    for trigger in schema['triggers']:
        desc_parts = [f"Trigger: {trigger['name']}"]

        if trigger.get('table_name'):
            desc_parts.append(f"on table {trigger['table_name']}")

        timing = trigger.get('timing', 'UNKNOWN')
        event = trigger.get('event', 'UNKNOWN')
        desc_parts.append(f"{timing} {event}")

        if not trigger.get('active', True):
            desc_parts.append("(INACTIVE)")

        complexity = trigger.get('complexity_score', 0)
        if complexity > 30:
            desc_parts.append("complex trigger logic")
        elif complexity > 10:
            desc_parts.append("moderate trigger logic")
        else:
            desc_parts.append("simple trigger")

        if trigger.get('description'):
            desc_parts.append(f"Description: {trigger['description']}")

        descriptions.append(". ".join(desc_parts))

    logger.info(f"Geradas {len(descriptions)} descrições para vetorização")
    return descriptions


def serialize_for_pinecone(obj):
    """
    MANTIDO: Serializa objetos complexos para formatos compatíveis com Pinecone.
    """
    if isinstance(obj, dict):
        return json.dumps(obj, ensure_ascii=False)
    elif isinstance(obj, list):
        if obj and isinstance(obj[0], dict):
            return [json.dumps(item, ensure_ascii=False) for item in obj]
        return obj
    elif isinstance(obj, (str, int, float, bool)):
        return obj
    elif obj is None:
        return ""
    else:
        return str(obj)


def prepare_enhanced_data_for_upload(schema, embeddings):
    """
    APRIMORADO: Prepara dados com metadados ricos para Pinecone.
    """
    data = []
    embedding_index = 0

    logger.info("Preparando dados enriquecidos para upload...")

    # Preparar tabelas com metadados ricos
    for table_name, table_data in schema['tables'].items():
        business_context = table_data.get('business_context', {})
        constraints = table_data.get('constraints', {})
        statistics = table_data.get('statistics', {})
        data_samples = table_data.get('data_samples', {})

        # Calcular scores e métricas
        data_quality_score = 0
        if data_samples.get('analysis', {}).get('column_patterns'):
            null_percentages = [
                col_analysis.get('null_percentage', 0)
                for col_analysis in data_samples['analysis']['column_patterns'].values()
            ]
            data_quality_score = 100 - (sum(null_percentages) / len(null_percentages) if null_percentages else 0)

        # Metadata rica para busca
        metadata = {
            'type': 'table',
            'name': table_name,
            'category': business_context.get('category', 'unknown'),
            'purpose': business_context.get('purpose', '')[:200],  # Limitar tamanho
            'importance_score': business_context.get('importance_score', 0),

            # Estrutura
            'column_count': len(table_data.get('columns', [])),
            'has_primary_key': len(constraints.get('primary_keys', [])) > 0,
            'foreign_key_count': len(constraints.get('foreign_keys', [])),
            'index_count': len(table_data.get('indexes', [])),
            'has_implicit_keys': len(constraints.get('implicit_keys', [])) > 0,

            # Dados
            'estimated_rows': statistics.get('estimated_rows', 0),
            'has_data': statistics.get('has_data', False),
            'table_size_kb': statistics.get('table_size_kb', 0),
            'density_score': statistics.get('density_score', 0),
            'data_quality_score': int(data_quality_score),

            # Amostras e padrões
            'has_data_samples': data_samples.get('sample_count', 0) > 0,
            'sample_count': data_samples.get('sample_count', 0),

            # Serializar listas complexas
            'key_fields': serialize_for_pinecone(business_context.get('key_fields', [])[:5]),
            'data_patterns': serialize_for_pinecone(business_context.get('data_patterns', [])[:5]),
            'column_types': serialize_for_pinecone(
                [f"{col['name']}:{col['type']}" for col in table_data.get('columns', [])[:10]]),

            # Queries recomendadas
            'query_templates_count': len(table_data.get('recommended_queries', [])),

            # Tags para busca
            'search_tags': ' '.join([
                table_name.lower(),
                business_context.get('category', ''),
                'has_data' if statistics.get('has_data') else 'empty',
                'high_importance' if business_context.get('importance_score', 0) > 80 else '',
                'master_data' if business_context.get('category') == 'master_data' else '',
                'transactional' if business_context.get('category') == 'transactional' else ''
            ]).strip()
        }

        if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
            data.append({
                'id': f"table_{table_name}",
                'values': embeddings[embedding_index],
                'metadata': metadata
            })
        embedding_index += 1

    # Preparar views
    for view_name, view_data in schema['views'].items():
        metadata = {
            'type': 'view',
            'name': view_name,
            'description': (view_data.get('description', '') or '')[:200],
            'complexity_score': view_data.get('complexity_score', 0),
            'has_definition': 'not available' not in view_data.get('definition', '').lower(),
            'search_tags': f"{view_name.lower()} view database_view"
        }

        if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
            data.append({
                'id': f"view_{view_name}",
                'values': embeddings[embedding_index],
                'metadata': metadata
            })
        embedding_index += 1

    # Preparar procedures
    for procedure in schema['procedures']:
        if procedure is None:
            embedding_index += 1
            continue
            
        proc_name = procedure['name']
        source_analysis = procedure.get('source_analysis', {})

        metadata = {
            'type': 'procedure',
            'name': proc_name,
            'definition': procedure.get('source', '')[:500],
            'complexity_score': source_analysis.get('complexity_score', 0),
            'execution_complexity': source_analysis.get('estimated_execution_complexity', 'UNKNOWN'),
            'input_parameters': procedure.get('input_parameters', 0),
            'output_parameters': procedure.get('output_parameters', 0),
            'operations': serialize_for_pinecone(source_analysis.get('operations', [])),
            'tables_referenced': serialize_for_pinecone(source_analysis.get('tables_referenced', [])[:10]),
            'has_loops': source_analysis.get('has_loops', False),
            'has_conditions': source_analysis.get('has_conditions', False),
            'has_exceptions': source_analysis.get('has_exceptions', False),
            'search_tags': f"{proc_name.lower()} procedure stored_procedure business_logic"
        }

        if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
            data.append({
                'id': f"procedure_{proc_name}",
                'values': embeddings[embedding_index],
                'metadata': metadata
            })
        embedding_index += 1

    # Preparar triggers
    for trigger in schema['triggers']:
        if trigger is None:
            embedding_index += 1
            continue
            
        metadata = {
            'type': 'trigger',
            'name': trigger['name'],
            'table_name': trigger.get('table_name', ''),
            'timing': trigger.get('timing', 'UNKNOWN'),
            'event': trigger.get('event', 'UNKNOWN'),
            'active': trigger.get('active', True),
            'complexity_score': trigger.get('complexity_score', 0),
            'description': (trigger.get('description', '') or '')[:200],
            'search_tags': f"{trigger['name'].lower()} trigger {trigger.get('timing', '').lower()} {trigger.get('event', '').lower()}"
        }

        if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
            data.append({
                'id': f"trigger_{trigger['name']}",
                'values': embeddings[embedding_index],
                'metadata': metadata
            })
        embedding_index += 1

    valid_data = [item for item in data if item['values'] is not None]
    logger.info(f"Dados preparados para upload: {len(valid_data)}/{len(data)}")

    return valid_data


def upload_to_pinecone(pc, index_name, data):
    """MANTIDO: Upload para Pinecone com batching."""
    existing_indexes = pc.list_indexes()
    if index_name not in [idx['name'] for idx in existing_indexes]:
        pc.create_index(
            name=index_name,
            dimension=1024,
            metric='cosine',
            spec={
                "serverless": {
                    "cloud": "aws",
                    "region": "us-west-2"
                }
            }
        )
        logger.info(f"Índice {index_name} criado.")

    index = pc.Index(index_name)

    # Upload em lotes
    batch_size = 50
    for i in tqdm(range(0, len(data), batch_size), desc="Carregando no Pinecone"):
        batch = data[i:i + batch_size]
        try:
            if batch:
                index.upsert(batch)
            time.sleep(1)
        except Exception as e:
            logger.error(f"Erro ao carregar lote {i // batch_size + 1}: {e}")

    logger.info(f"Total de {len(data)} objetos carregados no Pinecone.")


def generate_embeddings_batch(client, texts, batch_size=16):
    """MANTIDO: Geração de embeddings em lotes."""
    embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Gerando embeddings"):
        batch = texts[i:i + batch_size]
        retries = 3

        for attempt in range(retries):
            try:
                response = client.embeddings.create(model="mistral-embed", inputs=batch)
                batch_embeddings = [item.embedding for item in response.data]
                embeddings.extend(batch_embeddings)
                time.sleep(0.5)
                break
            except Exception as e:
                if attempt < retries - 1:
                    logger.warning(f"Erro no lote {i // batch_size + 1}, tentativa {attempt + 1}: {e}")
                    time.sleep(2 ** attempt)
                else:
                    logger.error(f"Falha final no lote {i // batch_size + 1}: {e}")
                    embeddings.extend([None] * len(batch))

    return embeddings


def initialize_mistral():
    """MANTIDO: Inicialização Mistral."""
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY não encontrada nas variáveis de ambiente")

    client = Mistral(api_key=api_key)
    logger.info("Cliente Mistral AI inicializado.")
    return client


def initialize_pinecone():
    """MANTIDO: Inicialização Pinecone."""
    if Pinecone is None:
        raise ImportError("O módulo Pinecone não está disponível.")

    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")

    if not api_key or not index_name:
        raise ValueError("Configurações do Pinecone incompletas nas variáveis de ambiente")

    pc = Pinecone(api_key=api_key)
    logger.info("Cliente Pinecone inicializado.")
    return pc, index_name


def print_enhanced_summary(schema):
    """
    APRIMORADO: Resumo detalhado da extração.
    """
    print("\n" + "=" * 100)
    print("RESUMO DA EXTRAÇÃO ENRIQUECIDA DO FIREBIRD")
    print("=" * 100)

    # Estatísticas básicas
    total_tables = len(schema['tables'])
    total_views = len(schema['views'])
    total_procedures = len(schema['procedures'])
    total_triggers = len(schema['triggers'])
    total_relationships = len(schema.get('relationships', []))

    print(f"📊 OBJETOS EXTRAÍDOS:")
    print(f"   • Tabelas: {total_tables}")
    print(f"   • Views: {total_views}")
    print(f"   • Procedures: {total_procedures}")
    print(f"   • Triggers: {total_triggers}")
    print(f"   • Relacionamentos detectados: {total_relationships}")

    # Análise de qualidade
    tables_with_data = sum(1 for table in schema['tables'].values()
                           if table.get('statistics', {}).get('has_data', False))

    tables_with_pk = sum(1 for table in schema['tables'].values()
                         if len(table.get('constraints', {}).get('primary_keys', [])) > 0)

    tables_with_fk = sum(1 for table in schema['tables'].values()
                         if len(table.get('constraints', {}).get('foreign_keys', [])) > 0)

    tables_with_samples = sum(1 for table in schema['tables'].values()
                              if table.get('data_samples', {}).get('sample_count', 0) > 0)

    procedures_with_source = sum(1 for proc in schema['procedures']
                                 if proc.get('has_complete_source', False))

    print(f"\n[INFO] ANALISE DE QUALIDADE:")
    print(f"   • Tabelas com dados: {tables_with_data}/{total_tables} ({tables_with_data / total_tables * 100:.1f}%)")
    print(f"   • Tabelas com Primary Key: {tables_with_pk}/{total_tables} ({tables_with_pk / total_tables * 100:.1f}%)")
    print(
        f"   • Tabelas com Foreign Keys: {tables_with_fk}/{total_tables} ({tables_with_fk / total_tables * 100:.1f}%)")
    print(
        f"   • Tabelas com amostras de dados: {tables_with_samples}/{total_tables} ({tables_with_samples / total_tables * 100:.1f}%)")
    print(
        f"   • Procedures com código fonte: {procedures_with_source}/{total_procedures} ({procedures_with_source / total_procedures * 100:.1f}%)")

    # Top 10 tabelas por importância
    table_importance = [(name, data.get('business_context', {}).get('importance_score', 0))
                        for name, data in schema['tables'].items()]
    table_importance.sort(key=lambda x: x[1], reverse=True)

    print(f"\n⭐ TOP 10 TABELAS POR IMPORTÂNCIA:")
    for i, (table_name, score) in enumerate(table_importance[:10], 1):
        category = schema['tables'][table_name].get('business_context', {}).get('category', 'unknown')
        row_count = schema['tables'][table_name].get('statistics', {}).get('estimated_rows', 0)
        print(f"   {i:2d}. {table_name:<30} | Score: {score:3d} | {category:<15} | {row_count:,} rows")

    # Categorias de negócio
    categories = {}
    for table in schema['tables'].values():
        cat = table.get('business_context', {}).get('category', 'unknown')
        categories[cat] = categories.get(cat, 0) + 1

    print(f"\n[INFO] CATEGORIAS DE NEGOCIO:")
    for category, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
        print(f"   • {category.replace('_', ' ').title()}: {count} tabelas")


    # Tabelas sem constraints (possível problema)
    tables_without_constraints = []
    for name, data in schema['tables'].items():
        constraints = data.get('constraints', {})
        has_constraints = (len(constraints.get('primary_keys', [])) > 0 or
                           len(constraints.get('foreign_keys', [])) > 0 or
                           len(constraints.get('unique_keys', [])) > 0)
        if not has_constraints:
            row_count = data.get('statistics', {}).get('estimated_rows', 0)
            tables_without_constraints.append((name, row_count))

    if tables_without_constraints:
        tables_without_constraints.sort(key=lambda x: x[1], reverse=True)
        print(f"\n[WARNING] TABELAS SEM CONSTRAINTS ({len(tables_without_constraints)} encontradas):")
        for name, rows in tables_without_constraints[:5]:  # Mostrar apenas as 5 primeiras
            print(f"   • {name:<40} | {rows:,} rows")

        if len(tables_without_constraints) > 5:
            print(f"   ... e mais {len(tables_without_constraints) - 5} tabelas")

    # Estatísticas de dados
    total_estimated_rows = sum(table.get('statistics', {}).get('estimated_rows', 0)
                               for table in schema['tables'].values())

    if total_estimated_rows > 0:
        print(f"\n📈 ESTATÍSTICAS DE DADOS:")
        print(f"   • Total estimado de registros: {total_estimated_rows:,}")

        # Top 5 tabelas com mais dados
        tables_by_size = [(name, data.get('statistics', {}).get('estimated_rows', 0))
                          for name, data in schema['tables'].items()]
        tables_by_size = [(name, size) for name, size in tables_by_size if size > 0]
        tables_by_size.sort(key=lambda x: x[1], reverse=True)

        if tables_by_size:
            print(f"   • Top 5 tabelas com mais dados:")
            for i, (name, size) in enumerate(tables_by_size[:5], 1):
                percentage = (size / total_estimated_rows) * 100
                print(f"     {i}. {name:<35} | {size:,} rows ({percentage:.1f}%)")

    print("=" * 100)
    print("=" * 100)
    print(f"[OK] Extração concluída em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)  # !/usr/bin/env python3


"""
Script APRIMORADO para extrair esquema de banco de dados Firebird 5 com:
- Extração de amostras de dados para enriquecimento
- Detecção melhorada de constraints (incluindo implícitas)
- Mais metadados das tabelas (estatísticas, índices detalhados)
- Análise de padrões de dados baseada em amostras reais
- Ordenação consistente (sempre ASC)
- Melhor estruturação para busca vetorial
"""

from typing import Dict, Any, List, Optional, Tuple
from io import StringIO
import pickle
import concurrent.futures
from functools import lru_cache
from decimal import Decimal

try:
    import fdb
except ImportError:
    fdb = None
    print("Aviso: Módulo fdb não disponível.")

import os
import time
import logging
from datetime import datetime, date

try:
    from dotenv import load_dotenv
except ImportError:
    load_dotenv = None
    print("Aviso: Módulo dotenv não disponível.")

try:
    from pinecone import Pinecone
except ImportError:
    Pinecone = None
    print("Aviso: Módulo Pinecone não disponível.")

try:
    from mistralai import Mistral
except ImportError:
    Mistral = None
    print("Aviso: Módulo Mistral AI não disponível.")

import json
from tqdm import tqdm
import re
import statistics
import sys

# Configuração de logging melhorada
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f'firebird_extraction_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
# Fix encoding issue on Windows
for handler in logging.getLogger().handlers:
    if isinstance(handler, logging.StreamHandler) and handler.stream == sys.stderr:
        handler.stream.reconfigure(encoding='utf-8')

logger = logging.getLogger(__name__)

# Configuração de logging melhorada
# (Configuration already defined above, just get the logger)
logger = logging.getLogger(__name__)

# Constantes para checkpoints
CHECKPOINT_DIR = "checkpoints"
SCHEMA_CHECKPOINT = "schema_checkpoint.pkl"
EMBEDDINGS_CHECKPOINT = "embeddings_checkpoint.pkl"
PROGRESS_CHECKPOINT = "progress_checkpoint.json"

# Constantes para análise de dados
MAX_SAMPLE_ROWS = 10  # Máximo de linhas de amostra por tabela
MAX_SAMPLE_TABLES = 50  # Máximo de tabelas para extrair amostras
MAX_STRING_LENGTH = 200  # Máximo de caracteres para strings nas amostras


class CheckpointManager:
    """Gerencia checkpoints para evitar perda de progresso."""

    def __init__(self, checkpoint_dir=CHECKPOINT_DIR):
        self.checkpoint_dir = checkpoint_dir
        os.makedirs(checkpoint_dir, exist_ok=True)

    def save_schema(self, schema, filename=None):
        """Salva checkpoint do schema."""
        if filename is None:
            filename = SCHEMA_CHECKPOINT
        filepath = os.path.join(self.checkpoint_dir, filename)
        with open(filepath, 'wb') as f:
            pickle.dump(schema, f)
        logger.info(f"Schema checkpoint salvo: {filepath}")

    def load_schema(self, filename=None):
        """Carrega checkpoint do schema."""
        if filename is None:
            filename = SCHEMA_CHECKPOINT
        filepath = os.path.join(self.checkpoint_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                schema = pickle.load(f)
            logger.info(f"Schema checkpoint carregado: {filepath}")
            return schema
        return None

    def save_embeddings(self, embeddings, descriptions, filename=None):
        """Salva checkpoint dos embeddings."""
        if filename is None:
            filename = EMBEDDINGS_CHECKPOINT
        filepath = os.path.join(self.checkpoint_dir, filename)
        data = {'embeddings': embeddings, 'descriptions': descriptions}
        with open(filepath, 'wb') as f:
            pickle.dump(data, f)
        logger.info(f"Embeddings checkpoint salvo: {filepath}")

    def load_embeddings(self, filename=None):
        """Carrega checkpoint dos embeddings."""
        if filename is None:
            filename = EMBEDDINGS_CHECKPOINT
        filepath = os.path.join(self.checkpoint_dir, filename)
        if os.path.exists(filepath):
            with open(filepath, 'rb') as f:
                data = pickle.load(f)
            logger.info(f"Embeddings checkpoint carregado: {filepath}")
            return data['embeddings'], data['descriptions']
        return None, None

    def save_progress(self, step, details):
        """Salva progresso atual."""
        filepath = os.path.join(self.checkpoint_dir, PROGRESS_CHECKPOINT)
        progress = {
            'step': step,
            'timestamp': datetime.now().isoformat(),
            'details': details
        }
        with open(filepath, 'w') as f:
            json.dump(progress, f, indent=2)

    def load_progress(self):
        """Carrega progresso atual."""
        filepath = os.path.join(self.checkpoint_dir, PROGRESS_CHECKPOINT)
        if os.path.exists(filepath):
            with open(filepath, 'r') as f:
                return json.load(f)
        return None


def connect_firebird():
    """Conecta ao banco de dados Firebird 5."""
    if fdb is None:
        raise ImportError("O módulo fdb não está disponível.")

    if load_dotenv is not None:
        load_dotenv()

    fb_host = os.getenv('FB_HOST')
    fb_port = os.getenv('FB_PORT', '3050')
    fb_user = os.getenv('FB_USER')
    fb_password = os.getenv('FB_PASSWORD')
    fb_database = os.getenv('FB_DATABASE')

    if not all([fb_host, fb_user, fb_password, fb_database]):
        raise ValueError("Configurações do Firebird incompletas nas variáveis de ambiente")

    dsn = f'{fb_host}/{fb_port}:{fb_database}'

    try:
        connection = fdb.connect(
            dsn=dsn,
            user=fb_user,
            password=fb_password
        )
        logger.info("Conexão com Firebird estabelecida com sucesso.")
        return connection
    except Exception as e:
        logger.error(f"Erro ao conectar ao Firebird: {e}")
        raise


def extract_enhanced_constraints(connection):
    """
    APRIMORADO: Extrai constraints com mais detalhes, incluindo constraints implícitas.
    """
    cursor = connection.cursor()
    all_constraints = {}

    logger.info("Extraindo constraints detalhadas...")

    # Query melhorada para constraints com detalhes das colunas
    constraints_query = """
                        SELECT rc.rdb$relation_name      as table_name, \
                               rc.rdb$constraint_name    as constraint_name, \
                               rc.rdb$constraint_type    as constraint_type, \
                               rc.rdb$index_name         as index_name, \
                               seg.rdb$field_name        as column_name, \
                               seg.rdb$field_position    as column_position, \
                               refc.rdb$update_rule      as update_rule, \
                               refc.rdb$delete_rule      as delete_rule, \
                               refc.rdb$match_option     as match_option, \
                               ref_rel.rdb$relation_name as referenced_table, \
                               ref_seg.rdb$field_name    as referenced_column
                        FROM rdb$relation_constraints rc
                                 LEFT JOIN rdb$index_segments seg ON rc.rdb$index_name = seg.rdb$index_name
                                 LEFT JOIN rdb$ref_constraints refc ON rc.rdb$constraint_name = refc.rdb$constraint_name
                                 LEFT JOIN rdb$relation_constraints ref_rc \
                                           ON refc.rdb$const_name_uq = ref_rc.rdb$constraint_name
                                 LEFT JOIN rdb$relations ref_rel ON ref_rc.rdb$relation_name = ref_rel.rdb$relation_name
                                 LEFT JOIN rdb$index_segments ref_seg ON ref_rc.rdb$index_name = ref_seg.rdb$index_name
                            AND seg.rdb$field_position = ref_seg.rdb$field_position
                        WHERE rc.rdb$constraint_type IN ('PRIMARY KEY', 'FOREIGN KEY', 'UNIQUE', 'CHECK')
                        ORDER BY rc.rdb$relation_name ASC, rc.rdb$constraint_name ASC, seg.rdb$field_position ASC \
                        """

    try:
        cursor.execute(constraints_query)
        constraints_data = cursor.fetchall()

        for row in constraints_data:
            table_name = row[0].strip() if row[0] else ''
            constraint_name = row[1].strip() if row[1] else ''
            constraint_type = row[2].strip() if row[2] else ''
            index_name = row[3].strip() if row[3] else None
            column_name = row[4].strip() if row[4] else ''
            column_position = row[5] if row[5] else 0
            update_rule = row[6].strip() if row[6] else None
            delete_rule = row[7].strip() if row[7] else None
            match_option = row[8] if row[8] else None
            referenced_table = row[9].strip() if row[9] else None
            referenced_column = row[10].strip() if row[10] else None

            if table_name not in all_constraints:
                all_constraints[table_name] = {
                    'primary_keys': [],
                    'foreign_keys': [],
                    'unique_keys': [],
                    'check_constraints': []
                }

            # Processar constraint baseada no tipo
            if constraint_type == 'PRIMARY KEY':
                # Verificar se já existe esta PK
                existing_pk = None
                for pk in all_constraints[table_name]['primary_keys']:
                    if pk['constraint_name'] == constraint_name:
                        existing_pk = pk
                        break

                if existing_pk:
                    if column_name and column_name not in existing_pk['columns']:
                        existing_pk['columns'].append(column_name)
                else:
                    all_constraints[table_name]['primary_keys'].append({
                        'constraint_name': constraint_name,
                        'columns': [column_name] if column_name else [],
                        'index_name': index_name
                    })

            elif constraint_type == 'FOREIGN KEY':
                # Verificar se já existe esta FK
                existing_fk = None
                for fk in all_constraints[table_name]['foreign_keys']:
                    if fk['constraint_name'] == constraint_name:
                        existing_fk = fk
                        break

                if existing_fk:
                    if column_name and column_name not in existing_fk['columns']:
                        existing_fk['columns'].append(column_name)
                    if referenced_column and referenced_column not in existing_fk['referenced_columns']:
                        existing_fk['referenced_columns'].append(referenced_column)
                else:
                    all_constraints[table_name]['foreign_keys'].append({
                        'constraint_name': constraint_name,
                        'columns': [column_name] if column_name else [],
                        'referenced_table': referenced_table,
                        'referenced_columns': [referenced_column] if referenced_column else [],
                        'update_rule': update_rule,
                        'delete_rule': delete_rule,
                        'match_option': match_option
                    })

            elif constraint_type == 'UNIQUE':
                # Verificar se já existe esta UK
                existing_uk = None
                for uk in all_constraints[table_name]['unique_keys']:
                    if uk['constraint_name'] == constraint_name:
                        existing_uk = uk
                        break

                if existing_uk:
                    if column_name and column_name not in existing_uk['columns']:
                        existing_uk['columns'].append(column_name)
                else:
                    all_constraints[table_name]['unique_keys'].append({
                        'constraint_name': constraint_name,
                        'columns': [column_name] if column_name else [],
                        'index_name': index_name
                    })

            elif constraint_type == 'CHECK':
                # Para CHECK constraints, tentar obter a definição
                existing_check = None
                for chk in all_constraints[table_name]['check_constraints']:
                    if chk['constraint_name'] == constraint_name:
                        existing_check = chk
                        break

                if not existing_check:
                    all_constraints[table_name]['check_constraints'].append({
                        'constraint_name': constraint_name,
                        'definition': 'Check constraint definition not available'
                    })

    except Exception as e:
        logger.error(f"Erro ao extrair constraints: {e}")

    cursor.close()

    # Detectar constraints implícitas (campos que parecem chaves mas não têm constraint)
    logger.info("Detectando possíveis constraints implícitas...")
    detect_implicit_constraints(connection, all_constraints)

    return all_constraints


def detect_implicit_constraints(connection, all_constraints):
    """
    NOVO: Detecta constraints implícitas baseadas em padrões dos nomes das colunas.
    """
    cursor = connection.cursor()

    # Query para encontrar campos que podem ser chaves implícitas
    implicit_keys_query = """
                          SELECT rf.rdb$relation_name as table_name, \
                                 rf.rdb$field_name    as column_name, \
                                 f.rdb$field_type     as field_type, \
                                 rf.rdb$null_flag     as not_null
                          FROM rdb$relation_fields rf
                                   JOIN rdb$fields f ON f.rdb$field_name = rf.rdb$field_source
                                   JOIN rdb$relations r ON r.rdb$relation_name = rf.rdb$relation_name
                          WHERE r.rdb$view_blr IS NULL
                            AND rf.rdb$relation_name NOT LIKE 'RDB$%'
                            AND (
                              UPPER(rf.rdb$field_name) LIKE '%ID' OR
                              UPPER(rf.rdb$field_name) LIKE '%CODIGO%' OR
                              UPPER(rf.rdb$field_name) LIKE '%KEY%' OR
                              UPPER(rf.rdb$field_name) LIKE 'ID_%' OR
                              rf.rdb$field_name = 'ID'
                              )
                          ORDER BY rf.rdb$relation_name ASC, rf.rdb$field_name ASC \
                          """

    try:
        cursor.execute(implicit_keys_query)
        potential_keys = cursor.fetchall()

        for row in potential_keys:
            table_name = row[0].strip() if row[0] else ''
            column_name = row[1].strip() if row[1] else ''
            field_type = row[2] if row[2] else 0
            not_null = row[3] == 1 if row[3] else False

            if table_name in all_constraints:
                # Verificar se já existe uma PK formal para esta tabela
                has_formal_pk = len(all_constraints[table_name]['primary_keys']) > 0

                # Se não tem PK formal e o campo parece ser uma chave
                if not has_formal_pk and not_null and 'id' in column_name.lower():
                    if 'implicit_keys' not in all_constraints[table_name]:
                        all_constraints[table_name]['implicit_keys'] = []

                    all_constraints[table_name]['implicit_keys'].append({
                        'column_name': column_name,
                        'likely_primary_key': True,
                        'reason': 'ID field without formal constraint'
                    })

                # Detectar possíveis FKs implícitas
                if column_name.lower().endswith('_id') or column_name.lower().startswith('id_'):
                    # Verificar se não é uma FK formal
                    is_formal_fk = any(
                        column_name in fk['columns']
                        for fk in all_constraints[table_name]['foreign_keys']
                    )

                    if not is_formal_fk:
                        if 'implicit_keys' not in all_constraints[table_name]:
                            all_constraints[table_name]['implicit_keys'] = []

                        all_constraints[table_name]['implicit_keys'].append({
                            'column_name': column_name,
                            'likely_foreign_key': True,
                            'reason': 'ID field pattern suggests foreign key'
                        })

    except Exception as e:
        logger.warning(f"Erro ao detectar constraints implícitas: {e}")

    cursor.close()


def extract_enhanced_indexes(connection):
    """
    APRIMORADO: Extrai índices com informações detalhadas.
    """
    cursor = connection.cursor()
    all_indexes = {}

    logger.info("Extraindo índices detalhados...")

    indexes_query = """
                    SELECT i.rdb$relation_name    as table_name, \
                           i.rdb$index_name       as index_name, \
                           i.rdb$unique_flag      as is_unique, \
                           i.rdb$index_inactive   as is_inactive, \
                           i.rdb$index_type       as index_type, \
                           i.rdb$description      as description, \
                           seg.rdb$field_name     as column_name, \
                           seg.rdb$field_position as column_position
                    FROM rdb$indices i
                             LEFT JOIN rdb$index_segments seg ON i.rdb$index_name = seg.rdb$index_name
                    WHERE i.rdb$relation_name IS NOT NULL
                      AND i.rdb$relation_name NOT LIKE 'RDB$%'
                    ORDER BY i.rdb$relation_name ASC, i.rdb$index_name ASC, seg.rdb$field_position ASC \
                    """

    try:
        cursor.execute(indexes_query)

        for row in cursor.fetchall():
            table_name = row[0].strip() if row[0] else ''
            index_name = row[1].strip() if row[1] else ''
            is_unique = row[2] == 1 if row[2] is not None else False
            is_inactive = row[3] == 1 if row[3] is not None else False
            index_type = row[4] if row[4] else 0
            description = row[5].strip() if row[5] else ''
            column_name = row[6].strip() if row[6] else ''
            column_position = row[7] if row[7] else 0

            if table_name not in all_indexes:
                all_indexes[table_name] = []

            # Procurar se o índice já existe na lista
            existing_index = None
            for idx in all_indexes[table_name]:
                if idx['name'] == index_name:
                    existing_index = idx
                    break

            if existing_index:
                # Adicionar coluna ao índice existente
                if column_name and column_name not in existing_index['columns']:
                    existing_index['columns'].append(column_name)
            else:
                # Criar novo índice
                all_indexes[table_name].append({
                    'name': index_name,
                    'unique': is_unique,
                    'active': not is_inactive,
                    'type': index_type,
                    'description': description,
                    'columns': [column_name] if column_name else []
                })

    except Exception as e:
        logger.error(f"Erro ao extrair índices: {e}")

    cursor.close()
    return all_indexes


def extract_table_data_samples(connection, table_names, max_samples=MAX_SAMPLE_ROWS):
    """
    NOVO: Extrai amostras de dados das tabelas para análise enriquecida.
    """
    logger.info(f"Extraindo amostras de dados de {min(len(table_names), MAX_SAMPLE_TABLES)} tabelas...")

    table_samples = {}
    processed_tables = 0

    # Limitar o número de tabelas processadas para performance
    tables_to_process = table_names[:MAX_SAMPLE_TABLES]

    for table_name in tqdm(tables_to_process, desc="Coletando amostras de dados"):
        try:
            cursor = connection.cursor()

            # Tentar diferentes estratégias de amostragem
            sample_strategies = [
                f"SELECT FIRST {max_samples} * FROM {table_name} ORDER BY 1 ASC",
                f"SELECT * FROM {table_name} ROWS {max_samples}",
                f"SELECT * FROM {table_name}"
            ]

            samples = []
            columns_info = []

            for strategy in sample_strategies:
                try:
                    cursor.execute(strategy)

                    # Obter informações das colunas
                    columns_info = [
                        {
                            'name': desc[0],
                            'type_code': desc[1],
                            'display_size': desc[2] if desc[2] else None,
                            'internal_size': desc[3] if desc[3] else None,
                            'precision': desc[4] if desc[4] else None,
                            'scale': desc[5] if desc[5] else None,
                            'null_ok': desc[6] if desc[6] else None
                        }
                        for desc in cursor.description
                    ]

                    # Obter amostras limitadas
                    rows = cursor.fetchmany(max_samples)

                    for row in rows:
                        sample_row = {}
                        for i, value in enumerate(row):
                            col_name = columns_info[i]['name'] if i < len(columns_info) else f"col_{i}"
                            sample_row[col_name] = convert_sample_value(value)
                        samples.append(sample_row)

                    if samples:
                        break  # Sucesso, parar de tentar estratégias

                except Exception as strategy_error:
                    logger.debug(f"Estratégia falhou para {table_name}: {strategy} - {strategy_error}")
                    continue

            cursor.close()

            # Analisar as amostras coletadas
            if samples:
                analysis = analyze_sample_data(table_name, samples, columns_info)
                table_samples[table_name] = {
                    'samples': samples,
                    'columns_info': columns_info,
                    'analysis': analysis,
                    'sample_count': len(samples)
                }
            else:
                table_samples[table_name] = {
                    'samples': [],
                    'columns_info': [],
                    'analysis': {'error': 'No data available or access denied'},
                    'sample_count': 0
                }

            processed_tables += 1

            # Pequena pausa para não sobrecarregar o banco
            time.sleep(0.1)

        except Exception as e:
            logger.warning(f"Erro ao extrair amostras de {table_name}: {e}")
            table_samples[table_name] = {
                'samples': [],
                'columns_info': [],
                'analysis': {'error': str(e)},
                'sample_count': 0
            }

    logger.info(f"Amostras extraídas de {processed_tables} tabelas")
    return table_samples


def convert_sample_value(value):
    """
    NOVO: Converte valores das amostras para formatos JSON-serializáveis.
    """
    if value is None:
        return None
    elif isinstance(value, (datetime, date)):
        return value.isoformat()
    elif isinstance(value, Decimal):
        return float(value)
    elif isinstance(value, (bytes, bytearray)):
        return f"<BLOB:{len(value)} bytes>"
    elif isinstance(value, str):
        # Truncar strings muito longas
        return value[:MAX_STRING_LENGTH] + "..." if len(value) > MAX_STRING_LENGTH else value
    else:
        return str(value)


def analyze_sample_data(table_name, samples, columns_info):
    """
    NOVO: Analisa as amostras de dados para extrair insights.
    """
    if not samples:
        return {'error': 'No samples to analyze'}

    analysis = {
        'data_quality': {},
        'column_patterns': {},
        'business_insights': [],
        'data_relationships': [],
        'value_distributions': {}
    }

    # Análise por coluna
    for col_info in columns_info:
        col_name = col_info['name']
        values = [sample.get(col_name) for sample in samples]

        # Estatísticas básicas
        non_null_values = [v for v in values if v is not None]
        null_count = len(values) - len(non_null_values)
        null_percentage = (null_count / len(values)) * 100 if values else 0

        column_analysis = {
            'null_percentage': null_percentage,
            'unique_count': len(set(str(v) for v in non_null_values)),
            'sample_values': list(set(str(v) for v in non_null_values))[:5],  # Primeiros 5 valores únicos
        }

        # Análise de padrões específicos
        if non_null_values:
            # Detectar padrões em strings
            if all(isinstance(v, str) for v in non_null_values):
                # Email pattern
                if any('@' in str(v) for v in non_null_values):
                    column_analysis['pattern'] = 'email'
                    analysis['business_insights'].append(f"{col_name} contains email addresses")

                # Phone pattern
                elif any(re.search(r'\d{8,}', str(v)) for v in non_null_values):
                    column_analysis['pattern'] = 'phone_like'
                    analysis['business_insights'].append(f"{col_name} contains phone-like numbers")

                # CPF/CNPJ pattern
                elif any(re.search(r'\d{11}|\d{14}', str(v).replace('.', '').replace('-', '').replace('/', ''))
                         for v in non_null_values):
                    column_analysis['pattern'] = 'document'
                    analysis['business_insights'].append(f"{col_name} contains document numbers")

            # Análise numérica
            numeric_values = []
            for v in non_null_values:
                try:
                    if isinstance(v, (int, float)):
                        numeric_values.append(float(v))
                    elif isinstance(v, str) and v.replace('.', '').replace('-', '').isdigit():
                        numeric_values.append(float(v))
                except:
                    pass

            if numeric_values:
                column_analysis['numeric_stats'] = {
                    'min': min(numeric_values),
                    'max': max(numeric_values),
                    'avg': statistics.mean(numeric_values) if numeric_values else 0,
                    'has_negative': any(v < 0 for v in numeric_values),
                    'has_decimals': any(v != int(v) for v in numeric_values)
                }

        analysis['column_patterns'][col_name] = column_analysis

    # Análise de relacionamentos baseada em nomes de colunas
    column_names = [col['name'].lower() for col in columns_info]

    if any('id' in name for name in column_names):
        analysis['data_relationships'].append("Table has ID columns suggesting entity relationships")

    if any(name.endswith('_id') for name in column_names):
        fk_columns = [name for name in column_names if name.endswith('_id')]
        analysis['data_relationships'].append(f"Potential foreign keys: {', '.join(fk_columns)}")

    # Insights de negócio baseados no nome da tabela
    table_lower = table_name.lower()
    business_categories = {
        'cliente': 'Customer master data - Critical for CRM and sales',
        'produto': 'Product catalog - Essential for inventory management',
        'pedido': 'Order transactions - Key for business metrics',
        'fornecedor': 'Supplier data - Important for procurement',
        'usuario': 'User management - Security and access control',
        'pagamento': 'Payment transactions - Financial operations',
        'estoque': 'Inventory data - Stock management',
        'venda': 'Sales transactions - Revenue tracking'
    }

    for keyword, insight in business_categories.items():
        if keyword in table_lower:
            analysis['business_insights'].append(insight)
            break

    return analysis


def extract_enhanced_schema_with_samples(connection):
    """
    VERSÃO PRINCIPAL APRIMORADA: Extração completa com amostras de dados.
    """
    cursor = connection.cursor()
    schema = {
        'tables': {},
        'views': {},
        'procedures': [],
        'triggers': [],
        'relationships': [],
        'metadata': {
            'extraction_date': datetime.now().isoformat(),
            'total_objects': 0,
            'extraction_config': {
                'max_sample_rows': MAX_SAMPLE_ROWS,
                'max_sample_tables': MAX_SAMPLE_TABLES,
                'include_data_samples': True
            }
        }
    }

    logger.info("Extraindo estrutura básica das tabelas...")

    # Query aprimorada para tabelas e colunas
    table_query = """
                  SELECT rf.rdb$relation_name  as table_name, \
                         rf.rdb$field_name     as column_name, \
                         CASE f.rdb$field_type \
                             WHEN 7 THEN 'SMALLINT' \
                             WHEN 8 THEN 'INTEGER' \
                             WHEN 9 THEN 'QUAD' \
                             WHEN 10 THEN 'FLOAT' \
                             WHEN 11 THEN 'D_FLOAT' \
                             WHEN 12 THEN 'DATE' \
                             WHEN 13 THEN 'TIME' \
                             WHEN 14 THEN 'CHAR' \
                             WHEN 16 THEN 'BIGINT' \
                             WHEN 27 THEN 'DOUBLE' \
                             WHEN 35 THEN 'TIMESTAMP' \
                             WHEN 37 THEN 'VARCHAR' \
                             WHEN 261 THEN 'BLOB' \
                             ELSE 'UNKNOWN' \
                             END               as data_type, \
                         f.rdb$field_length    as field_length, \
                         f.rdb$field_scale     as field_scale, \
                         rf.rdb$description    as column_description, \
                         rf.rdb$null_flag      as not_null, \
                         rf.rdb$default_source as default_value, \
                         rf.rdb$field_position as field_position
                  FROM rdb$relation_fields rf
                           JOIN rdb$fields f ON f.rdb$field_name = rf.rdb$field_source
                           JOIN rdb$relations r ON r.rdb$relation_name = rf.rdb$relation_name
                  WHERE r.rdb$view_blr IS NULL
                    AND rf.rdb$relation_name NOT LIKE 'RDB$%'
                    AND rf.rdb$relation_name NOT LIKE 'MON$%'
                  ORDER BY rf.rdb$relation_name ASC, rf.rdb$field_position ASC \
                  """

    cursor.execute(table_query)

    # Processar resultados das tabelas
    for row in cursor.fetchall():
        table_name = row[0].strip() if row[0] else ''
        column_name = row[1].strip() if row[1] else ''
        data_type = row[2] if row[2] else 'UNKNOWN'
        field_length = row[3] if row[3] else None
        field_scale = row[4] if row[4] else None
        column_description = row[5].strip() if row[5] else None
        not_null = row[6] == 1 if row[6] is not None else False
        default_value = row[7].strip() if row[7] else None
        field_position = row[8] if row[8] else 0

        if table_name not in schema['tables']:
            schema['tables'][table_name] = {
                'columns': [],
                'constraints': {
                    'primary_keys': [],
                    'foreign_keys': [],
                    'unique_keys': [],
                    'check_constraints': [],
                    'implicit_keys': []
                },
                'indexes': [],
                'statistics': {
                    'estimated_rows': 0,
                    'table_size_kb': 0,
                    'has_data': False
                },
                'data_samples': {
                    'samples': [],
                    'analysis': {},
                    'sample_count': 0
                },
                'business_context': {
                    'category': 'unknown',
                    'purpose': '',
                    'importance_score': 0
                },
                'recommended_queries': []
            }

        # Adicionar informações da coluna
        column_info = {
            'name': column_name,
            'type': data_type,
            'length': field_length,
            'scale': field_scale,
            'description': column_description,
            'nullable': not not_null,
            'default_value': default_value,
            'position': field_position,
            'is_likely_key': 'id' in column_name.lower() or column_name.lower().endswith('_id')
        }

        schema['tables'][table_name]['columns'].append(column_info)

    cursor.close()

    # Extrair constraints aprimoradas
    logger.info("Extraindo constraints aprimoradas...")
    try:
        all_constraints = extract_enhanced_constraints(connection)
        for table_name in schema['tables']:
            if table_name in all_constraints:
                schema['tables'][table_name]['constraints'] = all_constraints[table_name]
    except Exception as e:
        logger.warning(f"Falha ao extrair constraints: {e}")

    # Extrair índices aprimorados
    logger.info("Extraindo índices aprimorados...")
    try:
        all_indexes = extract_enhanced_indexes(connection)
        for table_name in schema['tables']:
            if table_name in all_indexes:
                schema['tables'][table_name]['indexes'] = all_indexes[table_name]
    except Exception as e:
        logger.warning(f"Falha ao extrair índices: {e}")

    # Extrair estatísticas das tabelas
    logger.info("Extraindo estatísticas das tabelas...")
    try:
        table_names = list(schema['tables'].keys())
        table_stats = extract_table_statistics(connection, table_names)
        for table_name in schema['tables']:
            if table_name in table_stats:
                schema['tables'][table_name]['statistics'] = table_stats[table_name]
    except Exception as e:
        logger.warning(f"Falha ao extrair estatísticas: {e}")

    # NOVO: Extrair amostras de dados
    logger.info("Extraindo amostras de dados das tabelas...")
    try:
        table_names = list(schema['tables'].keys())
        table_samples = extract_table_data_samples(connection, table_names)
        for table_name in schema['tables']:
            if table_name in table_samples:
                schema['tables'][table_name]['data_samples'] = table_samples[table_name]
    except Exception as e:
        logger.warning(f"Falha ao extrair amostras de dados: {e}")

    # Extrair views
    logger.info("Extraindo views...")
    try:
        cursor = connection.cursor()
        view_query = """
                     SELECT r.rdb$relation_name as view_name, \
                            r.rdb$description   as description, \
                            r.rdb$view_source   as view_definition
                     FROM rdb$relations r
                     WHERE r.rdb$view_blr IS NOT NULL
                       AND r.rdb$relation_name NOT LIKE 'RDB$%'
                       AND r.rdb$relation_name NOT LIKE 'MON$%'
                     ORDER BY r.rdb$relation_name ASC \
                     """
        cursor.execute(view_query)

        for row in cursor.fetchall():
            view_name = row[0].strip() if row[0] else ''
            description = row[1].strip() if row[1] else None
            view_definition = row[2] if row[2] else 'Definition not available'

            schema['views'][view_name] = {
                'description': description,
                'definition': view_definition,
                'complexity_score': len(view_definition.split()) if view_definition else 0,
                'recommended_queries': [
                    f"SELECT * FROM {view_name} ORDER BY 1 ASC",
                    f"SELECT COUNT(*) as total_rows FROM {view_name}"
                ]
            }
        cursor.close()
        logger.info(f"Extraídas {len(schema['views'])} views")
    except Exception as e:
        logger.warning(f"Falha ao extrair views: {e}")

    # Extrair procedures com código completo
    logger.info("Extraindo procedures com código fonte...")
    try:
        schema['procedures'] = extract_procedures_with_complete_source(connection)
    except Exception as e:
        logger.warning(f"Falha ao extrair procedures: {e}")

    # Extrair triggers
    logger.info("Extraindo triggers...")
    try:
        cursor = connection.cursor()
        trigger_query = """
                        SELECT t.rdb$trigger_name     as trigger_name, \
                               t.rdb$relation_name    as table_name, \
                               t.rdb$trigger_source   as trigger_source, \
                               t.rdb$trigger_type     as trigger_type, \
                               t.rdb$trigger_sequence as trigger_sequence, \
                               t.rdb$trigger_inactive as is_inactive, \
                               t.rdb$description      as description
                        FROM rdb$triggers t
                        WHERE t.rdb$trigger_name NOT LIKE 'RDB$%'
                          AND t.rdb$trigger_name NOT LIKE 'CHECK_%'
                          AND t.rdb$trigger_name NOT LIKE 'INTEG_%'
                        ORDER BY t.rdb$relation_name ASC, t.rdb$trigger_name ASC \
                        """
        cursor.execute(trigger_query)

        for row in cursor.fetchall():
            trigger_name = row[0].strip() if row[0] else ''
            table_name = row[1].strip() if row[1] else None
            trigger_source = row[2] if row[2] else 'Source not available'
            trigger_type = row[3] if row[3] else None
            trigger_sequence = row[4] if row[4] else 0
            is_inactive = row[5] == 1 if row[5] else False
            description = row[6].strip() if row[6] else None

            # Determinar tipo do trigger
            trigger_timing = 'UNKNOWN'
            trigger_event = 'UNKNOWN'
            if trigger_type is not None:
                if trigger_type & 1:  # BEFORE
                    trigger_timing = 'BEFORE'
                elif trigger_type & 2:  # AFTER
                    trigger_timing = 'AFTER'

                if trigger_type & 4:  # INSERT
                    trigger_event = 'INSERT'
                elif trigger_type & 8:  # UPDATE
                    trigger_event = 'UPDATE'
                elif trigger_type & 16:  # DELETE
                    trigger_event = 'DELETE'

            schema['triggers'].append({
                'name': trigger_name,
                'table_name': table_name,
                'source': trigger_source,
                'timing': trigger_timing,
                'event': trigger_event,
                'sequence': trigger_sequence,
                'active': not is_inactive,
                'description': description,
                'complexity_score': len(trigger_source.split()) if trigger_source else 0
            })

        cursor.close()
        logger.info(f"Extraídos {len(schema['triggers'])} triggers")
    except Exception as e:
        logger.warning(f"Falha ao extrair triggers: {e}")

    # Análise de contexto de negócio aprimorada
    logger.info("Aplicando análise de contexto de negócio...")
    for table_name, table_data in tqdm(schema['tables'].items(), desc="Analisando contexto"):
        schema['tables'][table_name]['business_context'] = analyze_enhanced_business_context(
            table_name,
            table_data['columns'],
            table_data['constraints'],
            table_data['data_samples']
        )

        # Gerar queries recomendadas
        schema['tables'][table_name]['recommended_queries'] = generate_recommended_queries(
            table_name,
            table_data['columns'],
            table_data['constraints'],
            table_data['data_samples']
        )

    # Detectar relacionamentos entre tabelas
    logger.info("Detectando relacionamentos entre tabelas...")
    schema['relationships'] = detect_table_relationships(schema['tables'])

    # Atualizar metadados finais
    schema['metadata']['total_objects'] = (
            len(schema['tables']) +
            len(schema['views']) +
            len(schema['procedures']) +
            len(schema['triggers'])
    )

    tables_with_data = sum(1 for table in schema['tables'].values()
                           if table['statistics'].get('has_data', False))

    schema['metadata']['summary'] = {
        'tables_with_data': tables_with_data,
        'total_columns': sum(len(table['columns']) for table in schema['tables'].values()),
        'tables_with_constraints': sum(1 for table in schema['tables'].values()
                                       if (len(table['constraints']['primary_keys']) > 0 or
                                           len(table['constraints']['foreign_keys']) > 0)),
        'procedures_with_source': sum(1 for proc in schema['procedures']
                                      if proc.get('has_complete_source', False)),
        'active_triggers': sum(1 for trigger in schema['triggers']
                               if trigger.get('active', True))
    }

    return schema


def extract_table_statistics(connection, table_names):
    """
    APRIMORADO: Extrai estatísticas detalhadas das tabelas.
    """
    logger.info("Coletando estatísticas das tabelas...")

    statistics = {}

    for table_name in tqdm(table_names[:30], desc="Coletando estatísticas"):  # Limitar para performance
        try:
            cursor = connection.cursor()

            # Contar registros
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
                row_count = cursor.fetchone()[0] or 0
            except:
                row_count = 0

            # Tentar obter estatísticas do sistema (se disponível)
            table_size_kb = 0
            try:
                # Firebird 3.0+ system statistics
                size_query = """
                             SELECT COALESCE(SUM(MON$PAGE_SIZE * MON$PAGE_BUFFERS), 0) / 1024 as size_kb
                             FROM MON$IO_STATS
                             WHERE MON$STAT_GROUP = 1 \
                             """
                cursor.execute(size_query)
                result = cursor.fetchone()
                if result:
                    table_size_kb = result[0] or 0
            except:
                # Fallback: estimar baseado no número de registros
                table_size_kb = max(1, row_count * 0.1)  # Estimativa básica

            statistics[table_name] = {
                'estimated_rows': row_count,
                'table_size_kb': table_size_kb,
                'has_data': row_count > 0,
                'density_score': min(100, max(0, (row_count / 1000) * 10)) if row_count else 0  # Score 0-100
            }

            cursor.close()

        except Exception as e:
            logger.debug(f"Erro ao obter estatísticas de {table_name}: {e}")
            statistics[table_name] = {
                'estimated_rows': 0,
                'table_size_kb': 0,
                'has_data': False,
                'density_score': 0
            }

    return statistics


def extract_procedures_with_complete_source(connection):
    """
    APRIMORADO: Extrai procedures com análise completa do código fonte.
    """
    cursor = connection.cursor()
    procedures = []

    logger.info("Extraindo procedures com análise de código...")

    procedure_query = """
                      SELECT p.rdb$procedure_name    as procedure_name, \
                             p.rdb$procedure_source  as procedure_source, \
                             p.rdb$description       as description, \
                             p.rdb$procedure_inputs  as input_params, \
                             p.rdb$procedure_outputs as output_params
                      FROM rdb$procedures p
                      WHERE p.rdb$procedure_name NOT LIKE 'RDB$%'
                        AND p.rdb$procedure_name NOT LIKE 'MON$%'
                      ORDER BY p.rdb$procedure_name ASC \
                      """

    try:
        cursor.execute(procedure_query)

        for row in cursor.fetchall():
            proc_name = row[0].strip() if row[0] else 'UNNAMED'
            proc_source = row[1] if row[1] else None
            description = row[2].strip() if row[2] else None
            input_params = row[3] if row[3] else 0
            output_params = row[4] if row[4] else 0

            # Análise do código fonte
            source_analysis = analyze_procedure_source(proc_source) if proc_source else {}

            procedures.append({
                'name': proc_name,
                'source': proc_source,
                'description': description,
                'input_parameters': input_params,
                'output_parameters': output_params,
                'has_complete_source': proc_source is not None and len(proc_source.strip()) > 10,
                'source_analysis': source_analysis,
                'complexity_score': source_analysis.get('complexity_score', 0),
                'operations': source_analysis.get('operations', []),
                'tables_referenced': source_analysis.get('tables_referenced', [])
            })

        cursor.close()
        logger.info(f"Extraídas {len(procedures)} procedures com análise de código")

    except Exception as e:
        logger.error(f"Erro ao extrair procedures: {e}")
        cursor.close()

    return procedures


def analyze_procedure_source(source):
    """
    NOVO: Analisa o código fonte de uma procedure para extrair insights.
    """
    if not source:
        return {'error': 'No source code available'}

    source_upper = source.upper()
    source_lines = source.split('\n')

    analysis = {
        'complexity_score': 0,
        'operations': [],
        'tables_referenced': [],
        'has_loops': False,
        'has_conditions': False,
        'has_exceptions': False,
        'estimated_execution_complexity': 'LOW'
    }

    # Detectar operações SQL
    sql_operations = {
        'SELECT': source_upper.count('SELECT'),
        'INSERT': source_upper.count('INSERT'),
        'UPDATE': source_upper.count('UPDATE'),
        'DELETE': source_upper.count('DELETE'),
        'EXECUTE': source_upper.count('EXECUTE')
    }

    analysis['operations'] = [op for op, count in sql_operations.items() if count > 0]

    # Calcular score de complexidade
    complexity_score = len(source_lines)
    complexity_score += sum(sql_operations.values()) * 2

    # Detectar estruturas de controle
    control_structures = ['IF', 'WHILE', 'FOR', 'LOOP', 'CASE']
    for struct in control_structures:
        if struct in source_upper:
            complexity_score += 5
            if struct in ['WHILE', 'FOR', 'LOOP']:
                analysis['has_loops'] = True
            if struct in ['IF', 'CASE']:
                analysis['has_conditions'] = True

    # Detectar tratamento de exceções
    if 'EXCEPTION' in source_upper or 'WHEN' in source_upper:
        analysis['has_exceptions'] = True
        complexity_score += 3

    # Tentar extrair nomes de tabelas referenciadas
    # Regex simples para capturar tabelas após FROM, JOIN, UPDATE, INSERT INTO
    table_patterns = [
        r'FROM\s+([A-Za-z_][A-Za-z0-9_]*)',
        r'JOIN\s+([A-Za-z_][A-Za-z0-9_]*)',
        r'UPDATE\s+([A-Za-z_][A-Za-z0-9_]*)',
        r'INSERT\s+INTO\s+([A-Za-z_][A-Za-z0-9_]*)'
    ]

    tables_found = set()
    for pattern in table_patterns:
        matches = re.finditer(pattern, source_upper)
        for match in matches:
            table_name = match.group(1)
            if not table_name.startswith('RDB') and not table_name.startswith('MON'):
                tables_found.add(table_name)

    analysis['tables_referenced'] = list(tables_found)

    # Determinar complexidade estimada
    if complexity_score < 20:
        analysis['estimated_execution_complexity'] = 'LOW'
    elif complexity_score < 50:
        analysis['estimated_execution_complexity'] = 'MEDIUM'
    else:
        analysis['estimated_execution_complexity'] = 'HIGH'

    analysis['complexity_score'] = complexity_score

    return analysis


def analyze_enhanced_business_context(table_name, columns, constraints, data_samples):
    """
    APRIMORADO: Análise de contexto de negócio com base em dados reais.
    """
    context = {
        'category': 'unknown',
        'purpose': '',
        'importance_score': 0,
        'key_fields': [],
        'data_patterns': [],
        'business_rules': [],
        'data_quality_indicators': {}
    }

    table_lower = table_name.lower()
    column_names_lower = [col['name'].lower() for col in columns]

    # Categorização aprimorada
    business_categories = {
        'master_data': {
            'keywords': ['cliente', 'customer', 'produto', 'product', 'fornecedor', 'supplier',
                         'funcionario', 'employee', 'usuario', 'user', 'pessoa', 'person'],
            'score': 90,
            'purpose': 'Master data - Core business entities'
        },
        'transactional': {
            'keywords': ['pedido', 'order', 'venda', 'sale', 'compra', 'purchase', 'movimento',
                         'transaction', 'pagamento', 'payment', 'fatura', 'invoice'],
            'score': 95,
            'purpose': 'Transactional data - Business operations'
        },
        'financial': {
            'keywords': ['conta', 'account', 'financeiro', 'financial', 'titulo', 'receivable',
                         'receber', 'pagar', 'payable', 'caixa', 'cash'],
            'score': 85,
            'purpose': 'Financial data - Accounting and treasury'
        },
        'configuration': {
            'keywords': ['config', 'parametro', 'parameter', 'setup', 'opcao', 'option'],
            'score': 60,
            'purpose': 'Configuration data - System settings'
        },
        'audit': {
            'keywords': ['log', 'audit', 'historico', 'history', 'controle', 'control'],
            'score': 70,
            'purpose': 'Audit data - System monitoring'
        },
        'security': {
            'keywords': ['perfil', 'profile', 'permissao', 'permission', 'acesso', 'access'],
            'score': 80,
            'purpose': 'Security data - Access control'
        }
    }

    # Identificar categoria com maior pontuação
    best_category = 'unknown'
    best_score = 0

    for category, config in business_categories.items():
        score = 0
        for keyword in config['keywords']:
            if keyword in table_lower:
                score = config['score']
                break

        if score > best_score:
            best_score = score
            best_category = category
            context['purpose'] = config['purpose']

    context['category'] = best_category
    context['importance_score'] = best_score

    # Identificar campos-chave
    key_patterns = {
        'primary_keys': [col['name'] for col in columns if
                         col['name'].lower() in ['id', 'codigo', 'key'] or
                         col['name'].lower().endswith('_id') and not col['name'].lower().endswith('_fk')],
        'foreign_keys': [col['name'] for col in columns if
                         col['name'].lower().endswith('_id') or
                         col['name'].lower().startswith('id_')],
        'descriptive_fields': [col['name'] for col in columns if
                               any(desc in col['name'].lower() for desc in
                                   ['nome', 'name', 'descricao', 'description', 'titulo', 'title'])],
        'status_fields': [col['name'] for col in columns if
                          any(status in col['name'].lower() for status in
                              ['status', 'situacao', 'ativo', 'active', 'flag'])],
        'date_fields': [col['name'] for col in columns if
                        any(date_word in col['name'].lower() for date_word in
                            ['data', 'date', 'created', 'updated', 'dt_'])],
        'value_fields': [col['name'] for col in columns if
                         any(value in col['name'].lower() for value in
                             ['valor', 'value', 'preco', 'price', 'amount', 'total'])]
    }

    for pattern_name, fields in key_patterns.items():
        if fields:
            context['data_patterns'].append(f"{pattern_name}: {', '.join(fields[:3])}")
            context['key_fields'].extend(fields[:3])

    # Análise baseada em constraints
    if constraints['primary_keys']:
        context['business_rules'].append("Has formal primary key constraints")
        context['importance_score'] += 10
    elif constraints.get('implicit_keys'):
        context['business_rules'].append("Has implicit key fields")
        context['importance_score'] += 5

    if constraints['foreign_keys']:
        fk_count = len(constraints['foreign_keys'])
        context['business_rules'].append(f"References {fk_count} other table(s)")
        context['importance_score'] += min(20, fk_count * 5)

    # Análise baseada em amostras de dados
    if data_samples and data_samples.get('analysis'):
        analysis = data_samples['analysis']

        if 'business_insights' in analysis:
            context['business_rules'].extend(analysis['business_insights'])

        # Indicadores de qualidade dos dados
        if 'column_patterns' in analysis:
            total_columns = len(analysis['column_patterns'])
            null_percentages = []

            for col_name, col_analysis in analysis['column_patterns'].items():
                null_pct = col_analysis.get('null_percentage', 0)
                null_percentages.append(null_pct)

            avg_null_pct = statistics.mean(null_percentages) if null_percentages else 0

            context['data_quality_indicators'] = {
                'completeness_score': 100 - avg_null_pct,
                'has_data_samples': data_samples.get('sample_count', 0) > 0,
                'columns_analyzed': total_columns
            }

    return context


def generate_recommended_queries(table_name, columns, constraints, data_samples):
    """
    NOVO: Gera queries SQL recomendadas baseadas na estrutura e dados da tabela.
    """
    queries = []

    # Queries básicas
    main_columns = [col['name'] for col in columns[:5]]  # Primeiras 5 colunas

    queries.extend([
        {
            'name': 'Basic Selection',
            'sql': f"SELECT {', '.join(main_columns)} FROM {table_name} ORDER BY {main_columns[0]} ASC",
            'purpose': 'View basic table data'
        },
        {
            'name': 'Row Count',
            'sql': f"SELECT COUNT(*) as total_rows FROM {table_name}",
            'purpose': 'Get total number of records'
        }
    ])

    # Queries baseadas em constraints
    if constraints['primary_keys']:
        pk_columns = []
        for pk in constraints['primary_keys']:
            pk_columns.extend(pk.get('columns', []))

        if pk_columns:
            queries.append({
                'name': 'Primary Key Analysis',
                'sql': f"SELECT {', '.join(pk_columns)}, COUNT(*) as frequency FROM {table_name} GROUP BY {', '.join(pk_columns)} ORDER BY frequency DESC",
                'purpose': 'Analyze primary key distribution'
            })

    # Queries para campos de data
    date_columns = [col['name'] for col in columns
                    if col['type'] in ['DATE', 'TIMESTAMP'] or
                    any(date_word in col['name'].lower()
                        for date_word in ['data', 'date', 'dt_'])]

    if date_columns:
        date_col = date_columns[0]
        queries.extend([
            {
                'name': 'Recent Records',
                'sql': f"SELECT * FROM {table_name} WHERE {date_col} IS NOT NULL ORDER BY {date_col} DESC FIRST 10",
                'purpose': f'Show most recent records by {date_col}'
            },
            {
                'name': 'Date Range Analysis',
                'sql': f"SELECT MIN({date_col}) as earliest, MAX({date_col}) as latest, COUNT(*) as total FROM {table_name} WHERE {date_col} IS NOT NULL",
                'purpose': f'Analyze date range in {date_col}'
            }
        ])

    # Queries para campos de status
    status_columns = [col['name'] for col in columns
                      if any(status in col['name'].lower()
                             for status in ['status', 'situacao', 'ativo', 'active'])]

    if status_columns:
        status_col = status_columns[0]
        queries.append({
            'name': 'Status Distribution',
            'sql': f"SELECT {status_col}, COUNT(*) as quantity FROM {table_name} GROUP BY {status_col} ORDER BY quantity DESC",
            'purpose': f'Analyze distribution of {status_col}'
        })

    # Queries baseadas em amostras de dados
    if data_samples and data_samples.get('analysis', {}).get('column_patterns'):
        for col_name, col_analysis in data_samples['analysis']['column_patterns'].items():
            # Query para campos com alta variabilidade
            if col_analysis.get('unique_count', 0) > 1:
                queries.append({
                    'name': f'{col_name} Unique Values',
                    'sql': f"SELECT DISTINCT {col_name} FROM {table_name} WHERE {col_name} IS NOT NULL ORDER BY {col_name} ASC",
                    'purpose': f'List unique values in {col_name}'
                })

    # Query de qualidade dos dados
    nullable_columns = [col['name'] for col in columns if col.get('nullable', True)]
    if nullable_columns:
        null_checks = [f"SUM(CASE WHEN {col} IS NULL THEN 1 ELSE 0 END) as {col}_nulls"
                       for col in nullable_columns[:5]]  # Limitar a 5 colunas
        queries.append({
            'name': 'Data Quality Check',
            'sql': f"SELECT COUNT(*) as total_rows, {', '.join(null_checks)} FROM {table_name}",
            'purpose': 'Check data completeness'
        })

    return queries[:8]  # Limitar a 8 queries recomendadas


def detect_table_relationships(tables_data):
    """
    NOVO: Detecta relacionamentos entre tabelas baseado em FKs e padrões.
    """
    relationships = []

    logger.info("Detectando relacionamentos entre tabelas...")

    for table_name, table_data in tables_data.items():
        # Relacionamentos via Foreign Keys formais
        for fk in table_data['constraints']['foreign_keys']:
            if fk.get('referenced_table'):
                relationships.append({
                    'type': 'foreign_key',
                    'from_table': table_name,
                    'to_table': fk['referenced_table'],
                    'from_columns': fk.get('columns', []),
                    'to_columns': fk.get('referenced_columns', []),
                    'constraint_name': fk.get('constraint_name'),
                    'update_rule': fk.get('update_rule'),
                    'delete_rule': fk.get('delete_rule'),
                    'confidence': 'HIGH'
                })

        # Relacionamentos implícitos baseados em nomes de colunas
        column_names = [col['name'].lower() for col in table_data['columns']]

        for col_name in column_names:
            if col_name.endswith('_id') and col_name != 'id':
                # Tentar encontrar tabela referenciada
                potential_table = col_name[:-3]  # Remove '_id'

                # Procurar tabela com nome similar
                for other_table in tables_data.keys():
                    if (potential_table in other_table.lower() or
                            other_table.lower() in potential_table):

                        # Verificar se não é um relacionamento já conhecido
                        existing = any(
                            rel['from_table'] == table_name and
                            rel['to_table'] == other_table and
                            col_name in [c.lower() for c in rel.get('from_columns', [])]
                            for rel in relationships
                        )

                        if not existing:
                            relationships.append({
                                'type': 'implicit_reference',
                                'from_table': table_name,
                                'to_table': other_table,
                                'from_columns': [col_name],
                                'to_columns': ['id'],  # Assumir coluna ID padrão
                                'confidence': 'MEDIUM',
                                'reason': f'Column {col_name} suggests reference to {other_table}'
                            })

    logger.info(f"Detectados {len(relationships)} relacionamentos")
    return relationships


def create_enriched_vector_descriptions(schema):
    """
    APRIMORADO: Cria descrições ricas para embedding vetorial com foco em searchabilidade.
    """
    descriptions = []

    logger.info("Gerando descrições enriquecidas para vetorização...")

    # Descrições detalhadas para tabelas
    for table_name, table_data in schema['tables'].items():
        desc_parts = []

        # Nome e categoria
        business_context = table_data.get('business_context', {})
        category = business_context.get('category', 'unknown')
        purpose = business_context.get('purpose', '')

        desc_parts.append(f"Table: {table_name}")
        desc_parts.append(f"Category: {category}")

        if purpose:
            desc_parts.append(f"Purpose: {purpose}")

        # Colunas principais com tipos
        columns = table_data.get('columns', [])[:8]  # Primeiras 8 colunas
        if columns:
            col_descriptions = []
            for col in columns:
                col_desc = f"{col['name']} ({col['type']}"
                if col.get('length'):
                    col_desc += f"({col['length']})"
                if not col.get('nullable', True):
                    col_desc += ", NOT NULL"
                col_desc += ")"
                col_descriptions.append(col_desc)

            desc_parts.append(f"Columns: {', '.join(col_descriptions)}")

        # Constraints
        constraints = table_data.get('constraints', {})
        constraint_info = []

        if constraints.get('primary_keys'):
            pk_cols = []
            for pk in constraints['primary_keys']:
                pk_cols.extend(pk.get('columns', []))
            if pk_cols:
                constraint_info.append(f"PRIMARY KEY({', '.join(pk_cols)})")

        if constraints.get('foreign_keys'):
            for fk in constraints['foreign_keys'][:3]:  # Primeiras 3 FKs
                fk_cols = ', '.join(fk.get('columns', []))
                ref_table = fk.get('referenced_table', 'unknown')
                ref_cols = ', '.join(fk.get('referenced_columns', []))
                constraint_info.append(f"FOREIGN KEY({fk_cols}) REFERENCES {ref_table}({ref_cols})")

        if constraints.get('implicit_keys'):
            implicit_info = []
            for imp in constraints['implicit_keys'][:2]:  # Primeiras 2
                if imp.get('likely_primary_key'):
                    implicit_info.append(f"{imp['column_name']} (likely PK)")
                elif imp.get('likely_foreign_key'):
                    implicit_info.append(f"{imp['column_name']} (likely FK)")
            if implicit_info:
                constraint_info.append(f"Implicit keys: {', '.join(implicit_info)}")

        if constraint_info:
            desc_parts.append(f"Constraints: {'; '.join(constraint_info)}")

        # Estatísticas dos dados
        statistics = table_data.get('statistics', {})
        if statistics.get('has_data'):
            stats_info = []
            if statistics.get('estimated_rows'):
                stats_info.append(f"{statistics['estimated_rows']:,} rows")
            if statistics.get('density_score'):
                stats_info.append(f"density score {statistics['density_score']}")
            if stats_info:
                desc_parts.append(f"Data: {', '.join(stats_info)}")

        # Insights dos dados reais
        data_samples = table_data.get('data_samples', {})
        if data_samples.get('analysis', {}).get('business_insights'):
            insights = data_samples['analysis']['business_insights'][:2]  # Primeiros 2 insights
            desc_parts.append(f"Business insights: {'; '.join(insights)}")

        # Padrões detectados
        data_patterns = business_context.get('data_patterns', [])
        if data_patterns:
            desc_parts.append(f"Data patterns: {'; '.join(data_patterns[:3])}")

        # Score de importância
        importance_score = business_context.get('importance_score', 0)
        if importance_score > 70:
            desc_parts.append(f"High importance (score: {importance_score})")

        # Relacionamentos
        related_tables = []
        for rel in schema.get('relationships', []):
            if rel['from_table'] == table_name:
                related_tables.append(f"→{rel['to_table']}")
            elif rel['to_table'] == table_name:
                related_tables.append(f"←{rel['from_table']}")

        if related_tables:
            desc_parts.append(f"Relations: {', '.join(related_tables[:5])}")

        descriptions.append(". ".join(desc_parts))

    # Descrições para views
    for view_name, view_data in schema['views'].items():
        desc_parts = [f"View: {view_name}"]

        if view_data.get('description'):
            desc_parts.append(f"Description: {view_data['description']}")

        complexity = view_data.get('complexity_score', 0)
        if complexity > 50:
            desc_parts.append(f"Complex view ({complexity} complexity score)")
        elif complexity > 20:
            desc_parts.append(f"Moderate complexity view")
        else:
            desc_parts.append("Simple view")

        desc_parts.append("Database view for complex queries and reporting")

        descriptions.append(". ".join(desc_parts))

    # Descrições para procedures
    for procedure in schema['procedures']:
        proc_name = procedure['name']
        desc_parts = [f"Stored Procedure: {proc_name}"]

        if procedure.get('description'):
            desc_parts.append(f"Description: {procedure['description']}")

        # Análise do código
        source_analysis = procedure.get('source_analysis', {})
        if source_analysis:
            operations = source_analysis.get('operations', [])
            if operations:
                desc_parts.append(f"Operations: {', '.join(operations)}")

            complexity = source_analysis.get('estimated_execution_complexity', 'UNKNOWN')
            desc_parts.append(f"{complexity.lower()} complexity")

            tables_ref = source_analysis.get('tables_referenced', [])
            if tables_ref:
                desc_parts.append(f"References tables: {', '.join(tables_ref[:5])}")

            if source_analysis.get('has_loops'):
                desc_parts.append("contains loops")
            if source_analysis.get('has_conditions'):
                desc_parts.append("contains conditional logic")
            if source_analysis.get('has_exceptions'):
                desc_parts.append("has exception handling")

        # Parâmetros
        input_params = procedure.get('input_parameters', 0)
        output_params = procedure.get('output_parameters', 0)
        if input_params or output_params:
            desc_parts.append(f"Parameters: {input_params} input, {output_params} output")

        descriptions.append(". ".join(desc_parts))

    # Descrições para triggers
    for trigger in schema['triggers']:
        desc_parts = [f"Trigger: {trigger['name']}"]

        if trigger.get('table_name'):
            desc_parts.append(f"on table {trigger['table_name']}")

        timing = trigger.get('timing', 'UNKNOWN')
        event = trigger.get('event', 'UNKNOWN')
        desc_parts.append(f"{timing} {event}")

        if not trigger.get('active', True):
            desc_parts.append("(INACTIVE)")

        complexity = trigger.get('complexity_score', 0)
        if complexity > 30:
            desc_parts.append("complex trigger logic")
        elif complexity > 10:
            desc_parts.append("moderate trigger logic")
        else:
            desc_parts.append("simple trigger")

        if trigger.get('description'):
            desc_parts.append(f"Description: {trigger['description']}")

        descriptions.append(". ".join(desc_parts))

    logger.info(f"Geradas {len(descriptions)} descrições para vetorização")
    return descriptions


def serialize_for_pinecone(obj):
    """
    MANTIDO: Serializa objetos complexos para formatos compatíveis com Pinecone.
    """
    if isinstance(obj, dict):
        return json.dumps(obj, ensure_ascii=False)
    elif isinstance(obj, list):
        if obj and isinstance(obj[0], dict):
            return [json.dumps(item, ensure_ascii=False) for item in obj]
        return obj
    elif isinstance(obj, (str, int, float, bool)):
        return obj
    elif obj is None:
        return ""
    else:
        return str(obj)


def prepare_enhanced_data_for_upload(schema, embeddings):
    """
    APRIMORADO: Prepara dados com metadados ricos para Pinecone.
    """
    data = []
    embedding_index = 0

    logger.info("Preparando dados enriquecidos para upload...")

    # Preparar tabelas com metadados ricos
    for table_name, table_data in schema['tables'].items():
        business_context = table_data.get('business_context', {})
        constraints = table_data.get('constraints', {})
        statistics = table_data.get('statistics', {})
        data_samples = table_data.get('data_samples', {})

        # Calcular scores e métricas
        data_quality_score = 0
        if data_samples.get('analysis', {}).get('column_patterns'):
            null_percentages = [
                col_analysis.get('null_percentage', 0)
                for col_analysis in data_samples['analysis']['column_patterns'].values()
            ]
            data_quality_score = 100 - (sum(null_percentages) / len(null_percentages) if null_percentages else 0)

        # Metadata rica para busca
        metadata = {
            'type': 'table',
            'name': table_name,
            'category': business_context.get('category', 'unknown'),
            'purpose': business_context.get('purpose', '')[:200],  # Limitar tamanho
            'importance_score': business_context.get('importance_score', 0),

            # Estrutura
            'column_count': len(table_data.get('columns', [])),
            'has_primary_key': len(constraints.get('primary_keys', [])) > 0,
            'foreign_key_count': len(constraints.get('foreign_keys', [])),
            'index_count': len(table_data.get('indexes', [])),
            'has_implicit_keys': len(constraints.get('implicit_keys', [])) > 0,

            # Dados
            'estimated_rows': statistics.get('estimated_rows', 0),
            'has_data': statistics.get('has_data', False),
            'table_size_kb': statistics.get('table_size_kb', 0),
            'density_score': statistics.get('density_score', 0),
            'data_quality_score': int(data_quality_score),

            # Amostras e padrões
            'has_data_samples': data_samples.get('sample_count', 0) > 0,
            'sample_count': data_samples.get('sample_count', 0),

            # Serializar listas complexas
            'key_fields': serialize_for_pinecone(business_context.get('key_fields', [])[:5]),
            'data_patterns': serialize_for_pinecone(business_context.get('data_patterns', [])[:5]),
            'column_types': serialize_for_pinecone(
                [f"{col['name']}:{col['type']}" for col in table_data.get('columns', [])[:10]]),

            # Queries recomendadas
            'query_templates_count': len(table_data.get('recommended_queries', [])),

            # Tags para busca
            'search_tags': ' '.join([
                table_name.lower(),
                business_context.get('category', ''),
                'has_data' if statistics.get('has_data') else 'empty',
                'high_importance' if business_context.get('importance_score', 0) > 80 else '',
                'master_data' if business_context.get('category') == 'master_data' else '',
                'transactional' if business_context.get('category') == 'transactional' else ''
            ]).strip()
        }

        if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
            data.append({
                'id': f"table_{table_name}",
                'values': embeddings[embedding_index],
                'metadata': metadata
            })
        embedding_index += 1

    # Preparar views
    for view_name, view_data in schema['views'].items():
        metadata = {
            'type': 'view',
            'name': view_name,
            'description': (view_data.get('description', '') or '')[:200],
            'complexity_score': view_data.get('complexity_score', 0),
            'has_definition': 'not available' not in view_data.get('definition', '').lower(),
            'search_tags': f"{view_name.lower()} view database_view"
        }

        if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
            data.append({
                'id': f"view_{view_name}",
                'values': embeddings[embedding_index],
                'metadata': metadata
            })
        embedding_index += 1

    # Preparar procedures
    for procedure in schema['procedures']:
        proc_name = procedure['name']
        source_analysis = procedure.get('source_analysis', {})

        metadata = {
            'type': 'procedure',
            'name': proc_name,
            'description': (procedure.get('description', '') or '')[:200],
            'has_source_code': procedure.get('has_complete_source', False),
            'complexity_score': source_analysis.get('complexity_score', 0),
            'execution_complexity': source_analysis.get('estimated_execution_complexity', 'UNKNOWN'),
            'input_parameters': procedure.get('input_parameters', 0),
            'output_parameters': procedure.get('output_parameters', 0),
            'operations': serialize_for_pinecone(source_analysis.get('operations', [])),
            'tables_referenced': serialize_for_pinecone(source_analysis.get('tables_referenced', [])[:10]),
            'has_loops': source_analysis.get('has_loops', False),
            'has_conditions': source_analysis.get('has_conditions', False),
            'has_exceptions': source_analysis.get('has_exceptions', False),
            'search_tags': f"{proc_name.lower()} procedure stored_procedure business_logic"
        }

        if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
            data.append({
                'id': f"procedure_{proc_name}",
                'values': embeddings[embedding_index],
                'metadata': metadata
            })
        embedding_index += 1

    # Preparar triggers
    for trigger in schema['triggers']:
        if trigger is None:
            embedding_index += 1
            continue
            
        metadata = {
            'type': 'trigger',
            'name': trigger['name'],
            'table_name': trigger.get('table_name', ''),
            'timing': trigger.get('timing', 'UNKNOWN'),
            'event': trigger.get('event', 'UNKNOWN'),
            'active': trigger.get('active', True),
            'complexity_score': trigger.get('complexity_score', 0),
            'description': (trigger.get('description', '') or '')[:200],
            'search_tags': f"{trigger['name'].lower()} trigger {trigger.get('timing', '').lower()} {trigger.get('event', '').lower()}"
        }

        if embedding_index < len(embeddings) and embeddings[embedding_index] is not None:
            data.append({
                'id': f"trigger_{trigger['name']}",
                'values': embeddings[embedding_index],
                'metadata': metadata
            })
        embedding_index += 1

    valid_data = [item for item in data if item['values'] is not None]
    logger.info(f"Dados preparados para upload: {len(valid_data)}/{len(data)}")

    return valid_data


def upload_to_pinecone(pc, index_name, data):
    """MANTIDO: Upload para Pinecone com batching."""
    existing_indexes = pc.list_indexes()
    if index_name not in [idx['name'] for idx in existing_indexes]:
        pc.create_index(
            name=index_name,
            dimension=1024,
            metric='cosine',
            spec={
                "serverless": {
                    "cloud": "aws",
                    "region": "us-west-2"
                }
            }
        )
        logger.info(f"Índice {index_name} criado.")

    index = pc.Index(index_name)

    # Upload em lotes
    batch_size = 50
    for i in tqdm(range(0, len(data), batch_size), desc="Carregando no Pinecone"):
        batch = data[i:i + batch_size]
        try:
            if batch:
                index.upsert(batch)
            time.sleep(1)
        except Exception as e:
            logger.error(f"Erro ao carregar lote {i // batch_size + 1}: {e}")

    logger.info(f"Total de {len(data)} objetos carregados no Pinecone.")


def generate_embeddings_batch(client, texts, batch_size=16):
    """MANTIDO: Geração de embeddings em lotes."""
    embeddings = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Gerando embeddings"):
        batch = texts[i:i + batch_size]
        retries = 3

        for attempt in range(retries):
            try:
                response = client.embeddings.create(model="mistral-embed", inputs=batch)
                batch_embeddings = [item.embedding for item in response.data]
                embeddings.extend(batch_embeddings)
                time.sleep(0.5)
                break
            except Exception as e:
                if attempt < retries - 1:
                    logger.warning(f"Erro no lote {i // batch_size + 1}, tentativa {attempt + 1}: {e}")
                    time.sleep(2 ** attempt)
                else:
                    logger.error(f"Falha final no lote {i // batch_size + 1}: {e}")
                    embeddings.extend([None] * len(batch))

    return embeddings


def initialize_mistral():
    """MANTIDO: Inicialização Mistral."""
    api_key = os.getenv("MISTRAL_API_KEY")
    if not api_key:
        raise ValueError("MISTRAL_API_KEY não encontrada nas variáveis de ambiente")

    client = Mistral(api_key=api_key)
    logger.info("Cliente Mistral AI inicializado.")
    return client


def initialize_pinecone():
    """MANTIDO: Inicialização Pinecone."""
    if Pinecone is None:
        raise ImportError("O módulo Pinecone não está disponível.")

    api_key = os.getenv("PINECONE_API_KEY")
    index_name = os.getenv("PINECONE_INDEX_NAME")

    if not api_key or not index_name:
        raise ValueError("Configurações do Pinecone incompletas nas variáveis de ambiente")

    pc = Pinecone(api_key=api_key)
    logger.info("Cliente Pinecone inicializado.")
    return pc, index_name


def print_enhanced_summary(schema):
    """
    APRIMORADO: Resumo detalhado da extração.
    """
    print("\n" + "=" * 100)
    print("RESUMO DA EXTRAÇÃO ENRIQUECIDA DO FIREBIRD")
    print("=" * 100)

    # Estatísticas básicas
    total_tables = len(schema['tables'])
    total_views = len(schema['views'])
    total_procedures = len(schema['procedures'])
    total_triggers = len(schema['triggers'])
    total_relationships = len(schema.get('relationships', []))

    print(f"📊 OBJETOS EXTRAÍDOS:")
    print(f"   • Tabelas: {total_tables}")
    print(f"   • Views: {total_views}")
    print(f"   • Procedures: {total_procedures}")
    print(f"   • Triggers: {total_triggers}")
    print(f"   • Relacionamentos detectados: {total_relationships}")

    # Análise de qualidade
    tables_with_data = sum(1 for table in schema['tables'].values()
                           if table.get('statistics', {}).get('has_data', False))

    tables_with_pk = sum(1 for table in schema['tables'].values()
                         if len(table.get('constraints', {}).get('primary_keys', [])) > 0)

    tables_with_fk = sum(1 for table in schema['tables'].values()
                         if len(table.get('constraints', {}).get('foreign_keys', [])) > 0)

    tables_with_samples = sum(1 for table in schema['tables'].values()
                              if table.get('data_samples', {}).get('sample_count', 0) > 0)

    procedures_with_source = sum(1 for proc in schema['procedures']
                                 if proc.get('has_complete_source', False))

    print(f"\n🔍 ANÁLISE DE QUALIDADE:")
    print(f"   • Tabelas com dados: {tables_with_data}/{total_tables} ({tables_with_data / total_tables * 100:.1f}%)")
    print(f"   • Tabelas com Primary Key: {tables_with_pk}/{total_tables} ({tables_with_pk / total_tables * 100:.1f}%)")
    print(
        f"   • Tabelas com Foreign Keys: {tables_with_fk}/{total_tables} ({tables_with_fk / total_tables * 100:.1f}%)")
    print(
        f"   • Tabelas com amostras de dados: {tables_with_samples}/{total_tables} ({tables_with_samples / total_tables * 100:.1f}%)")
    print(
        f"   • Procedures com código fonte: {procedures_with_source}/{total_procedures} ({procedures_with_source / total_procedures * 100:.1f}%)")

    # Top 10 tabelas por importância
    table_importance = [(name, data.get('business_context', {}).get('importance_score', 0))
                        for name, data in schema['tables'].items()]
    table_importance.sort(key=lambda x: x[1], reverse=True)

    print(f"\n⭐ TOP 10 TABELAS POR IMPORTÂNCIA:")
    for i, (table_name, score) in enumerate(table_importance[:10], 1):
        category = schema['tables'][table_name].get('business_context', {}).get('category', 'unknown')
        row_count = schema['tables'][table_name].get('statistics', {}).get('estimated_rows', 0)
        print(f"   {i:2d}. {table_name:<30} | Score: {score:3d} | {category:<15} | {row_count:,} rows")

    # Categorias de negócio
    categories = {}
    for table in schema['tables'].values():
        cat = table.get('business_context', {}).get('category', 'unknown')
        categories[cat] = categories.get(cat, 0) + 1

    print(f"\n📋 CATEGORIAS DE NEGÓCIO:")
    for category, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
        print(f"   • {category.replace('_', ' ').title()}: {count} tabelas")

    # Tabelas sem constraints (possível problema)
    tables_without_constraints = []
    for name, data in schema['tables'].items():
        constraints = data.get('constraints', {})
        has_constraints = (len(constraints.get('primary_keys', [])) > 0 or
                           len(constraints.get('foreign_keys', [])) > 0 or
                           len(constraints.get('unique_keys', [])) > 0)
        if not has_constraints:
            row_count = data.get('statistics', {}).get('estimated_rows', 0)
            tables_without_constraints.append((name, row_count))

    if tables_without_constraints:
        tables_without_constraints.sort(key=lambda x: x[1], reverse=True)
        print(f"\n⚠️  TABELAS SEM CONSTRAINTS ({len(tables_without_constraints)} encontradas):")
        for name, rows in tables_without_constraints[:5]:  # Mostrar apenas as 5 primeiras
            print(f"   • {name:<40} | {rows:,} rows")
        if len(tables_without_constraints) > 5:
            print(f"   ... e mais {len(tables_without_constraints) - 5} tabelas")

    # Estatísticas de dados
    total_estimated_rows = sum(table.get('statistics', {}).get('estimated_rows', 0)
                               for table in schema['tables'].values())

    if total_estimated_rows > 0:
        print(f"\n📈 ESTATÍSTICAS DE DADOS:")
        print(f"   • Total estimado de registros: {total_estimated_rows:,}")

        # Top 5 tabelas com mais dados
        tables_by_size = [(name, data.get('statistics', {}).get('estimated_rows', 0))
                          for name, data in schema['tables'].items()]
        tables_by_size = [(name, size) for name, size in tables_by_size if size > 0]
        tables_by_size.sort(key=lambda x: x[1], reverse=True)

        if tables_by_size:
            print(f"   • Top 5 tabelas com mais dados:")
            for i, (name, size) in enumerate(tables_by_size[:5], 1):
                percentage = (size / total_estimated_rows) * 100
                print(f"     {i}. {name:<35} | {size:,} rows ({percentage:.1f}%)")

    print("=" * 100)
    print(f"✅ Extração concluída em {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 100)


def main_enhanced_extraction():
    """
    FUNÇÃO PRINCIPAL APRIMORADA: Execução completa com análise de amostras.
    """
    checkpoint_mgr = CheckpointManager()

    progress = checkpoint_mgr.load_progress()
    if progress:
        logger.info(f"Progresso anterior encontrado: {progress['step']} em {progress['timestamp']}")

    try:
        # PASSO 1: Conectar ao banco
        checkpoint_mgr.save_progress("connecting", {"message": "Connecting to Firebird"})
        logger.info("🔌 Conectando ao Firebird...")
        connection = connect_firebird()

        # PASSO 2: Verificar checkpoint do schema
        schema = checkpoint_mgr.load_schema()
        if schema:
            logger.info("[DATA] Schema encontrado em checkpoint, carregando...")
            checkpoint_mgr.save_progress("schema_loaded", {"tables": len(schema.get('tables', {}))})
        else:
            # PASSO 3: Extrair schema completo
            checkpoint_mgr.save_progress("extracting_schema", {"message": "Starting schema extraction"})
            logger.info("[DATA] Extraindo schema enriquecido com amostras...")
            schema = extract_enhanced_schema_with_samples(connection)

            # Salvar checkpoint do schema
            checkpoint_mgr.save_schema(schema)
            checkpoint_mgr.save_progress("schema_extracted", {
                "tables": len(schema['tables']),
                "views": len(schema['views']),
                "procedures": len(schema['procedures']),
                "triggers": len(schema['triggers'])
            })

        connection.close()

        # PASSO 4: Mostrar resumo
        print_enhanced_summary(schema)

        # PASSO 5: Salvar schema em arquivo JSON
        schema_filename = f"firebird_schema_enhanced_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(schema_filename, 'w', encoding='utf-8') as f:
            json.dump(schema, f, indent=2, ensure_ascii=False, default=str)
        logger.info(f"💾 Schema salvo em: {schema_filename}")

        # PASSO 6: Verificar se deve processar embeddings
        process_embeddings = True
        try:
            # Verificar se as APIs estão disponíveis
            if Mistral is None or Pinecone is None:
                logger.warning("[WARNING] APIs de embedding não disponíveis, pulando vetorização")
                process_embeddings = False
            elif not os.getenv("MISTRAL_API_KEY") or not os.getenv("PINECONE_API_KEY"):
                logger.warning("[WARNING] Chaves de API não configuradas, pulando vetorização")
                process_embeddings = False
        except Exception as e:
            logger.warning(f"⚠️  Erro ao verificar APIs: {e}")
            process_embeddings = False

        if process_embeddings:
            # PASSO 7: Verificar checkpoint de embeddings
            embeddings, descriptions = checkpoint_mgr.load_embeddings()

            if embeddings and descriptions:
                logger.info("[DATA] Embeddings encontrados em checkpoint, carregando...")
                checkpoint_mgr.save_progress("embeddings_loaded", {"count": len(embeddings)})
            else:
                # PASSO 8: Gerar descrições e embeddings
                checkpoint_mgr.save_progress("generating_descriptions", {"message": "Creating vector descriptions"})
                logger.info("📝 Gerando descrições para vetorização...")
                descriptions = create_enriched_vector_descriptions(schema)

                checkpoint_mgr.save_progress("generating_embeddings", {"descriptions": len(descriptions)})
                logger.info("🧠 Inicializando Mistral AI para embeddings...")
                mistral_client = initialize_mistral()

                logger.info("[PROCESS] Gerando embeddings...")
                embeddings = generate_embeddings_batch(mistral_client, descriptions)

                # Salvar checkpoint dos embeddings
                checkpoint_mgr.save_embeddings(embeddings, descriptions)
                checkpoint_mgr.save_progress("embeddings_generated", {"count": len(embeddings)})

            # PASSO 9: Upload para Pinecone
            if embeddings and any(emb is not None for emb in embeddings):
                checkpoint_mgr.save_progress("preparing_upload", {"message": "Preparing Pinecone upload"})
                logger.info("[DATABASE] Inicializando Pinecone...")
                pc, index_name = initialize_pinecone()

                logger.info("📊 Preparando dados para upload...")
                upload_data = prepare_enhanced_data_for_upload(schema, embeddings)

                if upload_data:
                    checkpoint_mgr.save_progress("uploading", {"records": len(upload_data)})
                    logger.info(f"⬆️  Carregando {len(upload_data)} objetos no Pinecone...")
                    upload_to_pinecone(pc, index_name, upload_data)

                    checkpoint_mgr.save_progress("upload_complete", {
                        "records_uploaded": len(upload_data),
                        "index_name": index_name
                    })
                    logger.info(f"✅ Upload concluído! {len(upload_data)} objetos carregados no índice '{index_name}'")
                else:
                    logger.warning("[WARNING] Nenhum dado válido preparado para upload")
            else:
                logger.warning("[WARNING] Nenhum embedding válido encontrado")

        # PASSO 10: Salvar relatório final
        report = generate_extraction_report(schema, embeddings if process_embeddings else None)
        report_filename = f"firebird_extraction_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"

        with open(report_filename, 'w', encoding='utf-8') as f:
            f.write(report)

        logger.info(f"📋 Relatório final salvo em: {report_filename}")

        checkpoint_mgr.save_progress("completed", {
            "message": "Extraction completed successfully",
            "schema_file": schema_filename,
            "report_file": report_filename,
            "total_objects": schema['metadata']['total_objects']
        })

        print("\n🎉 EXTRAÇÃO CONCLUÍDA COM SUCESSO!")
        print(f"   • Schema: {schema_filename}")
        print(f"   • Relatório: {report_filename}")
        if process_embeddings:
            print(f"   • Dados vetorizados carregados no Pinecone")
        print("   • Checkpoints salvos para possível continuação")

    except Exception as e:
        logger.error(f"❌ Erro durante extração: {e}")
        checkpoint_mgr.save_progress("error", {"error": str(e), "timestamp": datetime.now().isoformat()})
        raise

    finally:
        # Cleanup se necessário
        logger.info("🧹 Finalizando extração...")


def generate_extraction_report(schema, embeddings=None):
    """
    NOVO: Gera um relatório detalhado da extração em formato Markdown.
    """
    report = StringIO()

    # Cabeçalho
    report.write("# Relatório de Extração - Firebird Database\n\n")
    report.write(f"**Data da Extração:** {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}\n\n")

    # Resumo executivo
    report.write("## 📊 Resumo Executivo\n\n")

    total_tables = len(schema['tables'])
    total_views = len(schema['views'])
    total_procedures = len(schema['procedures'])
    total_triggers = len(schema['triggers'])

    tables_with_data = sum(1 for table in schema['tables'].values()
                           if table.get('statistics', {}).get('has_data', False))

    total_estimated_rows = sum(table.get('statistics', {}).get('estimated_rows', 0)
                               for table in schema['tables'].values())

    report.write(f"- **Total de Objetos:** {total_tables + total_views + total_procedures + total_triggers}\n")
    report.write(f"  - Tabelas: {total_tables} ({tables_with_data} com dados)\n")
    report.write(f"  - Views: {total_views}\n")
    report.write(f"  - Stored Procedures: {total_procedures}\n")
    report.write(f"  - Triggers: {total_triggers}\n")
    report.write(f"- **Registros Estimados:** {total_estimated_rows:,}\n")

    if embeddings:
        valid_embeddings = sum(1 for emb in embeddings if emb is not None)
        report.write(f"- **Embeddings Gerados:** {valid_embeddings}/{len(embeddings)}\n")

    report.write("\n")

    # Categorias de negócio
    report.write("## 📋 Categorias de Negócio\n\n")
    categories = {}
    for table in schema['tables'].values():
        cat = table.get('business_context', {}).get('category', 'unknown')
        categories[cat] = categories.get(cat, 0) + 1

    for category, count in sorted(categories.items(), key=lambda x: x[1], reverse=True):
        report.write(f"- **{category.replace('_', ' ').title()}:** {count} tabelas\n")

    report.write("\n")

    # Tabelas mais importantes
    report.write("## ⭐ Tabelas por Importância\n\n")
    table_importance = [(name, data.get('business_context', {}).get('importance_score', 0))
                        for name, data in schema['tables'].items()]
    table_importance.sort(key=lambda x: x[1], reverse=True)

    report.write("| Ranking | Tabela | Score | Categoria | Registros |\n")
    report.write("|---------|--------|-------|-----------|----------|\n")

    for i, (table_name, score) in enumerate(table_importance[:15], 1):
        table_data = schema['tables'][table_name]
        category = table_data.get('business_context', {}).get('category', 'unknown')
        row_count = table_data.get('statistics', {}).get('estimated_rows', 0)
        report.write(f"| {i} | `{table_name}` | {score} | {category} | {row_count:,} |\n")

    report.write("\n")

    # Análise de qualidade dos dados
    report.write("## 🔍 Análise de Qualidade\n\n")

    tables_with_pk = sum(1 for table in schema['tables'].values()
                         if len(table.get('constraints', {}).get('primary_keys', [])) > 0)

    tables_with_fk = sum(1 for table in schema['tables'].values()
                         if len(table.get('constraints', {}).get('foreign_keys', [])) > 0)

    tables_with_samples = sum(1 for table in schema['tables'].values()
                              if table.get('data_samples', {}).get('sample_count', 0) > 0)

    report.write(f"- **Integridade Referencial:**\n")
    report.write(
        f"  - Tabelas com Primary Key: {tables_with_pk}/{total_tables} ({tables_with_pk / total_tables * 100:.1f}%)\n")
    report.write(
        f"  - Tabelas com Foreign Keys: {tables_with_fk}/{total_tables} ({tables_with_fk / total_tables * 100:.1f}%)\n")
    report.write(f"- **Análise de Dados:**\n")
    report.write(
        f"  - Tabelas com amostras coletadas: {tables_with_samples}/{total_tables} ({tables_with_samples / total_tables * 100:.1f}%)\n")

    report.write("\n")

    # Relacionamentos detectados
    if 'relationships' in schema and schema['relationships']:
        report.write("## 🔗 Relacionamentos Detectados\n\n")

        formal_rels = [rel for rel in schema['relationships'] if rel['type'] == 'foreign_key']
        implicit_rels = [rel for rel in schema['relationships'] if rel['type'] == 'implicit_reference']

        report.write(f"- **Relacionamentos Formais (FK):** {len(formal_rels)}\n")
        report.write(f"- **Relacionamentos Implícitos:** {len(implicit_rels)}\n\n")

        if formal_rels:
            report.write("### Principais Relacionamentos Formais\n\n")
            for rel in formal_rels[:10]:  # Top 10
                from_cols = ', '.join(rel.get('from_columns', []))
                to_cols = ', '.join(rel.get('to_columns', []))
                report.write(f"- `{rel['from_table']}({from_cols})` → `{rel['to_table']}({to_cols})`\n")
            report.write("\n")

    # Tabelas problemáticas
    report.write("## ⚠️ Tabelas que Necessitam Atenção\n\n")

    # Tabelas sem constraints
    tables_without_constraints = []
    for name, data in schema['tables'].items():
        constraints = data.get('constraints', {})
        has_constraints = (len(constraints.get('primary_keys', [])) > 0 or
                           len(constraints.get('foreign_keys', [])) > 0 or
                           len(constraints.get('unique_keys', [])) > 0)
        if not has_constraints:
            row_count = data.get('statistics', {}).get('estimated_rows', 0)
            tables_without_constraints.append((name, row_count))

    if tables_without_constraints:
        tables_without_constraints.sort(key=lambda x: x[1], reverse=True)
        report.write("### Tabelas Sem Constraints\n\n")
        report.write("| Tabela | Registros |\n")
        report.write("|--------|----------|\n")
        for name, rows in tables_without_constraints[:10]:
            report.write(f"| `{name}` | {rows:,} |\n")
        report.write("\n")

    # Tabelas vazias importantes
    empty_important_tables = []
    for name, data in schema['tables'].items():
        if (not data.get('statistics', {}).get('has_data', False) and
                data.get('business_context', {}).get('importance_score', 0) > 70):
            empty_important_tables.append(name)

    if empty_important_tables:
        report.write("### Tabelas Importantes Sem Dados\n\n")
        for table_name in empty_important_tables[:10]:
            category = schema['tables'][table_name].get('business_context', {}).get('category', '')
            report.write(f"- `{table_name}` ({category})\n")
        report.write("\n")

    # Procedures e Triggers
    if total_procedures > 0 or total_triggers > 0:
        report.write("## ⚙️ Lógica de Negócio\n\n")

        if total_procedures > 0:
            procedures_with_source = sum(1 for proc in schema['procedures']
                                         if proc.get('has_complete_source', False))
            report.write(f"- **Stored Procedures:** {total_procedures} ({procedures_with_source} com código fonte)\n")

            # Procedures mais complexas
            complex_procs = [(proc['name'], proc.get('complexity_score', 0))
                             for proc in schema['procedures']]
            complex_procs.sort(key=lambda x: x[1], reverse=True)

            if complex_procs:
                report.write("  - **Mais Complexas:**\n")
                for name, score in complex_procs[:5]:
                    report.write(f"    - `{name}` (score: {score})\n")

        if total_triggers > 0:
            active_triggers = sum(1 for trigger in schema['triggers']
                                  if trigger.get('active', True))
            report.write(f"- **Triggers:** {total_triggers} ({active_triggers} ativos)\n")

        report.write("\n")

    # Queries recomendadas por categoria
    report.write("## 💡 Queries Recomendadas por Categoria\n\n")

    for category in ['master_data', 'transactional', 'financial']:
        category_tables = [(name, data) for name, data in schema['tables'].items()
                           if data.get('business_context', {}).get('category') == category]

        if category_tables:
            report.write(f"### {category.replace('_', ' ').title()}\n\n")
            for table_name, table_data in category_tables[:3]:  # Top 3 de cada categoria
                queries = table_data.get('recommended_queries', [])
                if queries:
                    report.write(f"**{table_name}:**\n")
                    for query in queries[:2]:  # 2 queries por tabela
                        report.write(f"```sql\n{query['sql']}\n```\n")
                        report.write(f"*{query['purpose']}*\n\n")

    # Configurações da extração
    report.write("## ⚙️ Configurações da Extração\n\n")
    config = schema.get('metadata', {}).get('extraction_config', {})
    report.write(f"- **Amostras por tabela:** {config.get('max_sample_rows', 'N/A')}\n")
    report.write(f"- **Tabelas amostradas:** {config.get('max_sample_tables', 'N/A')}\n")
    report.write(f"- **Inclusão de amostras:** {'Sim' if config.get('include_data_samples') else 'Não'}\n")

    extraction_date = schema.get('metadata', {}).get('extraction_date', 'N/A')
    report.write(f"- **Data/Hora da extração:** {extraction_date}\n")

    report.write("\n---\n\n")
    report.write("*Relatório gerado automaticamente pelo script de extração Firebird*\n")

    return report.getvalue()


def show_usage_examples():
    """
    NOVO: Mostra exemplos de uso do script.
    """
    print("\n" + "=" * 80)
    print("EXEMPLOS DE USO - SCRIPT EXTRAÇÃO FIREBIRD")
    print("=" * 80)

    print("\n1. CONFIGURAÇÃO INICIAL:")
    print("   Crie um arquivo .env com as seguintes variáveis:")
    print("   ```")
    print("   FB_HOST=localhost")
    print("   FB_PORT=3050")
    print("   FB_USER=SYSDBA")
    print("   FB_PASSWORD=masterkey")
    print("   FB_DATABASE=/path/to/database.fdb")
    print("   ")
    print("   # Para vetorização (opcional)")
    print("   MISTRAL_API_KEY=your_mistral_key")
    print("   PINECONE_API_KEY=your_pinecone_key")
    print("   PINECONE_INDEX_NAME=firebird-schema")
    print("   ```")

    print("\n2. EXECUÇÃO BÁSICA:")
    print("   python firebird_extractor.py")

    print("\n3. SAÍDAS GERADAS:")
    print("   • firebird_schema_enhanced_YYYYMMDD_HHMMSS.json")
    print("   • firebird_extraction_report_YYYYMMDD_HHMMSS.md")
    print("   • firebird_extraction_YYYYMMDD_HHMMSS.log")
    print("   • checkpoints/ (pasta com pontos de recuperação)")

    print("\n4. RECURSOS INCLUÍDOS:")
    print("   ✓ Extração completa do schema (tabelas, views, procedures, triggers)")
    print("   ✓ Análise de constraints formais e implícitas")
    print("   ✓ Coleta de amostras de dados para análise")
    print("   ✓ Categorização automática por contexto de negócio")
    print("   ✓ Geração de embeddings para busca vetorial")
    print("   ✓ Upload automatizado para Pinecone")
    print("   ✓ Sistema de checkpoints para continuação")
    print("   ✓ Relatório detalhado em Markdown")

    print("\n5. CONTINUAÇÃO APÓS FALHA:")
    print("   Execute novamente - o script detectará checkpoints e continuará")
    print("   de onde parou.")

    print("=" * 80)
import sys

if __name__ == "__main__":
    print("EXTRATOR AVANÇADO DE SCHEMA FIREBIRD 5")
    print("   Versão: 2.0 - Análise Enriquecida com Amostras de Dados")
    print("   Recursos: Schema + Amostras + Análise de Negócio + Vetorização")

    import sys

    if len(sys.argv) > 1 and sys.argv[1] in ['--help', '-h', 'help']:
        show_usage_examples()
        sys.exit(0)

    try:
        main_enhanced_extraction()
    except KeyboardInterrupt:
        print("\n[ERROR] Extração cancelada pelo usuário")
        logger.info("Extração cancelada pelo usuário")
    except Exception as e:
        print(f"\n[ERROR] Erro durante execução: {e}")
        logger.error(f"Erro durante execução: {e}", exc_info=True)
        sys.exit(1)