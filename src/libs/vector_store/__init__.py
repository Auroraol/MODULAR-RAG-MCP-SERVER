"""
Vector Store 模块。

本包包含 Vector Store 抽象与实现：
- Vector Store 基类
- Vector Store 工厂
- 具体实现（Chroma 等）
"""

from src.libs.vector_store.base_vector_store import BaseVectorStore
from src.libs.vector_store.vector_store_factory import VectorStoreFactory

# 自动注册 ChromaStore provider
try:
    from src.libs.vector_store.chroma_store import ChromaStore
    VectorStoreFactory.register_provider('chroma', ChromaStore)
except ImportError:
    # 未安装 ChromaDB，跳过注册
    pass

# 自动注册 PgVectorStore / MilvusStore provider（驱动均为可选依赖，实例化时才要求）
try:
    from src.libs.vector_store.pgvector_store import PgVectorStore
    VectorStoreFactory.register_provider('pgvector', PgVectorStore)
except ImportError:
    pass

try:
    from src.libs.vector_store.milvus_store import MilvusStore
    VectorStoreFactory.register_provider('milvus', MilvusStore)
except ImportError:
    pass

__all__ = [
    'BaseVectorStore',
    'VectorStoreFactory',
    'ChromaStore',
    'PgVectorStore',
    'MilvusStore',
]
