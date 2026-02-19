from unittest.mock import patch, MagicMock
import pytest
import pandas as pd
from src.ingest import perform_deep_search

@patch("src.ingest.paperscraper.arxiv.get_arxiv_papers_api")
@patch("src.ingest.paperscraper.pubmed.get_pubmed_papers")
def test_perform_deep_search_success(mock_pubmed, mock_arxiv):
    """Test deep search with successful results from both sources."""
    # Mock Arxiv results
    mock_arxiv.return_value = pd.DataFrame([
        {"title": "Arxiv Paper 1", "authors": ["Auth A"], "doi": "10.123/arxiv"}
    ])
    
    # Mock PubMed results
    mock_pubmed.return_value = pd.DataFrame([
        {"title": "PubMed Paper 1", "authors": ["Auth B"], "date": "2023"}
    ])
    
    results = perform_deep_search("QUERY")
    
    assert len(results) == 2
    assert results[0]["source"] == "Arxiv"
    assert results[0]["title"] == "Arxiv Paper 1"
    assert results[1]["source"] == "PubMed"
    assert results[1]["title"] == "PubMed Paper 1"

@patch("src.ingest.paperscraper.arxiv.get_arxiv_papers_api")
@patch("src.ingest.paperscraper.pubmed.get_pubmed_papers")
def test_perform_deep_search_failure(mock_pubmed, mock_arxiv):
    """Test deep search handles failures gracefully."""
    mock_arxiv.side_effect = Exception("Arxiv Down")
    mock_pubmed.return_value = pd.DataFrame()
    
    results = perform_deep_search("QUERY")
    
    # Should perform gracefully and return empty list or partial results (here empty since pubmed empty)
    assert results == []

@patch("src.ingest.paperscraper.arxiv.get_arxiv_papers_api")
@patch("src.ingest.paperscraper.pubmed.get_pubmed_papers")
def test_perform_deep_search_empty(mock_pubmed, mock_arxiv):
    """Test deep search with empty results."""
    mock_arxiv.return_value = pd.DataFrame()
    mock_pubmed.return_value = pd.DataFrame()
    
    results = perform_deep_search("QUERY")
    
    assert results == []

@patch("src.ingest.paperscraper.arxiv.get_arxiv_papers_api")
def test_find_web_url_success(mock_arxiv):
    """Test find_web_url returns a DOI link when found."""
    # Mock return with a DOI
    mock_arxiv.return_value = pd.DataFrame([
        {"title": "Paper Title", "doi": "10.1234/test"}
    ])
    
    from src.ingest import find_web_url
    url = find_web_url("Paper Title")
    assert url == "https://doi.org/10.1234/test"

def test_find_web_url_none():
    """Test find_web_url returns None when no results."""
    with patch("src.ingest.paperscraper.arxiv.get_arxiv_papers_api") as mock_arxiv:
        mock_arxiv.return_value = pd.DataFrame()
        from src.ingest import find_web_url
        url = find_web_url("Nonexistent Paper")
        assert url is None
