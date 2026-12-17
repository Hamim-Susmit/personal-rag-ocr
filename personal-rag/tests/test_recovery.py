from unittest.mock import patch
import pytest
from rag.core.config import Settings
from rag.rag_pipeline.indexer import Indexer


def test_failed_update_keeps_old_content_and_retries(tmp_path):
    docs = tmp_path / 'docs'
    docs.mkdir()
    source = docs / 'a.txt'
    source.write_text('original content')
    service = Indexer(Settings(docs_dir=docs, index_dir=tmp_path / 'index', sqlite_path=tmp_path / 'docs.db'))
    try:
        assert service.index_path(docs)['reindexed'] == 1
        source.write_text('revised content')
        with patch.object(service.metadata_store, 'insert_chunks', side_effect=RuntimeError('failed insert')):
            assert service.index_path(docs)['failed'] == 1
        assert service.metadata_store.all_chunks()[0]['text'] == 'original content'
        with pytest.raises(FileNotFoundError):
            service.index_path(tmp_path / 'missing')
        assert service.index_path(docs)['reindexed'] == 1
        assert service.metadata_store.all_chunks()[0]['text'] == 'revised content'
        assert service.index_path(docs)['skipped'] == 1
    finally:
        service.close()
