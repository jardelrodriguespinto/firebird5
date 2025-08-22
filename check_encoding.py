import chardet

with open('firebird_schema_to_pinecone.py', 'rb') as f:
    result = chardet.detect(f.read())
    print(result)