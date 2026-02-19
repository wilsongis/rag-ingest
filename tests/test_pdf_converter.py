import pytest
from unittest.mock import MagicMock, patch
from src.ingest import PDFConverter

@patch("src.ingest.fitz.open")
def test_to_markdown_metadata_extraction(mock_fitz_open):
    """Test that metadata is correctly extracted from PDF."""
    mock_doc = MagicMock()
    mock_doc.metadata = {
        'title': 'Test PDF Title',
        'author': 'Test Author',
        'subject': 'Test Subject',
        'keywords': 'key1, key2'
    }
    
    # Mock page with text but no links
    mock_page = MagicMock()
    mock_page.get_text.return_value = "Page content"
    mock_page.get_links.return_value = []
    
    mock_doc.__iter__.return_value = [mock_page]
    mock_doc.__getitem__.return_value = mock_page # transform to list access for doc[0]
    
    # Setup the mock content for iteration
    mock_fitz_open.return_value = mock_doc
    
    converter = PDFConverter()
    content, metadata = converter.to_markdown("dummy.pdf")
    
    assert "Page content" in content
    assert metadata['title'] == 'Test PDF Title'
    assert metadata['author'] == 'Test Author'
    assert metadata['subject'] == 'Test Subject'

@patch("src.ingest.fitz.open")
def test_to_markdown_link_extraction(mock_fitz_open):
    """Test that links (DOI/JSTOR) are extracted from the first page."""
    mock_doc = MagicMock()
    mock_doc.metadata = {}
    
    # Mock page with a DOI link
    mock_page = MagicMock()
    mock_page.get_text.return_value = "Page content"
    mock_page.get_links.return_value = [
        {'uri': 'https://other-link.com'},
        {'uri': 'https://doi.org/10.1234/test'}
    ]
    
    mock_doc.__iter__.return_value = [mock_page]
    mock_doc.__getitem__.return_value = mock_page # transform to list access for doc[0]
    
    mock_fitz_open.return_value = mock_doc
    
    converter = PDFConverter()
    _, metadata = converter.to_markdown("dummy.pdf")
    
    assert metadata.get('web_url') == 'https://doi.org/10.1234/test'
