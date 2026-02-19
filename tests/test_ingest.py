from unittest.mock import patch, MagicMock
import pytest
from src.ingest import SourceDocument, compress_and_cite

def test_source_document_validation():
    """Test that SourceDocument validates correct data."""
    doc = SourceDocument(
        title="Test Title",
        urls=["http://example.com"],
        content="Test content",
        citation_metadata={"key": "value"}
    )
    assert doc.title == "Test Title"
    assert doc.urls == ["http://example.com"]
    assert doc.content == "Test content"
    assert doc.citation_metadata == {"key": "value"}

def test_source_document_missing_fields():
    """Test that SourceDocument raises error for missing required fields."""
    with pytest.raises(ValueError):
        SourceDocument(
            title="Test Title",
            # urls is missing
            content="Test content",
            citation_metadata={}
        )

@patch("src.ingest.PromptCompressor")
@patch("src.ingest.TextCleaner")
def test_compress_and_cite(mock_cleaner_cls, mock_compressor_cls):
    """Test compress_and_cite with mocked LLMLingua and TextCleaner."""
    # Setup mock compressor
    mock_compressor = MagicMock()
    mock_compressor.compress_prompt.return_value = "Compressed content"
    mock_compressor_cls.return_value = mock_compressor
    
    # Setup mock cleaner
    mock_cleaner = MagicMock()
    mock_cleaner.clean.return_value = "Cleaned content"
    mock_cleaner_cls.return_value = mock_cleaner
    
    doc = SourceDocument(
        title="Test Title",
        urls=["http://example.com"],
        author="Test Author",
        published_date="2023-01-01",
        content="Original content that should be compressed",
        citation_metadata={"extra": "data"}
    )
    
    result = compress_and_cite(doc)
    
    # Verify compressor and cleaner were called
    mock_cleaner.clean.assert_called_once()
    
    # Verify output format
    assert "title: Test Title" in result
    assert "urls:" in result
    assert "http://example.com" in result
    assert "author: Test Author" in result
    # Match potential YAML quoting for dates
    assert "published_date: '2023-01-01'" in result or "published_date: 2023-01-01" in result
    assert "extra: data" in result
    assert "Compressed content" in result
    assert "Original content" not in result

@patch("src.ingest.PromptCompressor")
@patch("src.ingest.TextCleaner")
def test_compress_and_cite_failure(mock_cleaner_cls, mock_compressor_cls):
    """Test compress_and_cite fallback when compression fails."""
    # Setup mock to raise exception
    mock_compressor = MagicMock()
    mock_compressor.compress_prompt.side_effect = Exception("Compression failed")
    mock_compressor_cls.return_value = mock_compressor
    
    doc = SourceDocument(
        title="Test Title",
        urls=["http://example.com"],
        content="Original content",
        citation_metadata={}
    )
    
    result = compress_and_cite(doc)
    
    # Verify fallback to original content
    assert "Original content" in result
