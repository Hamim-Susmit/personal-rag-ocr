import pytest
from rag.processing.chunking import chunk_pages

@pytest.mark.parametrize('size,overlap', [(0,0),(5,5),(5,-1)])
def test_invalid_configuration(size, overlap):
    with pytest.raises(ValueError):
        chunk_pages([], size, overlap)
