import sys
import os
import logging

# Configure logging to suppress noisy libraries - MUST BE BEFORE IMPORTS
logging.getLogger("httpx").setLevel(logging.ERROR)
logging.getLogger("paperscraper").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)

import json
import typer
import yaml
import string
import nltk
from nltk.corpus import stopwords
from typing import Optional, Dict, Any, List
from pydantic import BaseModel
from llmlingua import PromptCompressor
from trafilatura import fetch_url, extract
import fitz  # PyMuPDF
import pytesseract
from PIL import Image
import io
import paperscraper.arxiv
import paperscraper.pubmed
import pandas as pd

app = typer.Typer()

class SourceDocument(BaseModel):
    title: str
    urls: List[str]  # Changed from single url to list of urls
    author: Optional[str] = None
    published_date: Optional[str] = None
    content: str
    citation_metadata: Dict[str, Any]

def find_web_url(title: str) -> Optional[str]:
    """
    Attempts to find a web URL for the document title using paperscraper/arxiv/pubmed.
    """
    try:
        # Try Arxiv first
        arxiv_df = paperscraper.arxiv.get_arxiv_papers_api(title, max_results=1)
        if not arxiv_df.empty:
            # Construct Arxiv URL from ID if possible, or use DOI
            # Arxiv ID is usually in the index or specific columns, but paperscraper returns a DF.
            # Usually paperscraper arxiv output has 'doi' or 'id'.
            # verified fields in previous turn: title, authors, doi, ...
            # Let's check if we can get a link. Arxiv links are normally http://arxiv.org/abs/<id>
            # But the df might not have 'id' explicit in default fields. 
            # We asked for default fields in deep search: title, authors, date, abstract, journal, doi.
            # Let's try to get 'doi' and resolve it, or just return top result's doi if it looks like a url?
            # Actually paperscraper arxiv 'id' is often the arxiv id.
            pass

        # For now, let's use perform_deep_search logic but just return the first URL-like thing we find
        # Or simply rely on the 'deep_search' we already have, but specifically extracting a URL.
        
        # Simpler approach: Use the existing perform_deep_search to find matches, 
        # and if a match has a DOI or URL, use it.
        results = perform_deep_search(title)
        for res in results:
            if 'doi' in res and res['doi']:
                if res['doi'].startswith('http'):
                    return res['doi']
                return f"https://doi.org/{res['doi']}"
            # If it's pure paperscraper output it might vary. 
            
    except Exception:
        pass
    return None

class TextCleaner:
    """
    Cleans text by removing low-semantic-value tokens (stopwords, punctuation).
    Ported from m3dp-docdistill.
    """
    def __init__(self):
        self._ensure_resources()
        self.stop_words = set(stopwords.words('english'))

    def _ensure_resources(self):
        try:
            nltk.data.find('corpora/stopwords')
        except LookupError:
            nltk.download('stopwords', quiet=True)
        try:
            nltk.data.find('tokenizers/punkt')
        except LookupError:
            nltk.download('punkt', quiet=True)
        try:
            nltk.data.find('tokenizers/punkt_tab')
        except LookupError:
            nltk.download('punkt_tab', quiet=True)

    def clean(self, text: str) -> str:
        # 1. Remove punctuation
        translator = str.maketrans(string.punctuation, ' ' * len(string.punctuation))
        cleaned_text = text.translate(translator)
        
        # 2. Tokenize and filter stopwords
        words = cleaned_text.split()
        filtered_words = [word for word in words if word.lower() not in self.stop_words]
        
        return " ".join(filtered_words)

class PDFConverter:
    """
    Handles PDF conversion with OCR fallback.
    Ported from m3dp-docdistill.
    """
    def __init__(self, ocr_enabled: bool = False):
        self.ocr_enabled = ocr_enabled

    def to_markdown(self, file_path: str) -> tuple[str, Dict[str, Any]]:
        doc = fitz.open(file_path)
        markdown_output = []
        extracted_metadata = {}
        
        # 1. Extract Metadata from PDF properties
        if doc.metadata:
            for key in ['title', 'author', 'subject', 'keywords']:
                if doc.metadata.get(key):
                    extracted_metadata[key] = doc.metadata[key]

        # 2. Extract Links from the first page (likely to contain DOI/URL)
        # Prioritize DOI links or known academic domains
        try:
            first_page = doc[0]
            links = first_page.get_links()
            found_urls = []
            for link in links:
                if 'uri' in link:
                    uri = link['uri']
                    found_urls.append(uri)
                    # Heuristic: Check for DOI or stable links
                    if "doi.org" in uri or "jstor.org" in uri or "arxiv.org" in uri:
                        extracted_metadata['web_url'] = uri
                        break # Found a high-confidence link
            
            if 'web_url' not in extracted_metadata and found_urls:
                # Fallback to first link if no academic link found
                extracted_metadata['web_url'] = found_urls[0]
                
        except Exception as e:
            print(f"Link extraction warning: {e}", file=sys.stderr)

        for page_num, page in enumerate(doc):
            text = page.get_text()
            
            # OCR Fallback if text is sparse
            if self.ocr_enabled and len(text.strip()) < 50:
                try:
                    text = self._perform_ocr(page)
                except Exception as e:
                    print(f"OCR warning on page {page_num+1}: {e}", file=sys.stderr)

            markdown_output.append(f"\n## Page {page_num + 1}\n\n{text}")

        return "\n".join(markdown_output), extracted_metadata

    def _perform_ocr(self, page) -> str:
        mat = fitz.Matrix(2, 2)
        pix = page.get_pixmap(matrix=mat)
        img_data = pix.tobytes("png")
        image = Image.open(io.BytesIO(img_data))
        return pytesseract.image_to_string(image)

def compress_and_cite(doc: SourceDocument) -> str:
    """
    Separates metadata/citation from body text and compresses body using llmlingua.
    Reassembles into Markdown with YAML Frontmatter.
    """
    print("Initializing LLMLingua compressor...", file=sys.stderr)
    try:
        compressor = PromptCompressor(
            model_name="microsoft/llmlingua-2-bert-base-multilingual-cased-meetingbank",
            use_llmlingua2=True,
            device_map="cpu" 
        )

        cleaner = TextCleaner()
        
        # Chunking for BERT 512 token limit logic ON RAW CONTENT (preserving punctuation for splitting)
        # Approx 4 chars per token -> 512 tokens ~= 2048 chars. 
        # Being conservative with 1500 chars to account for special tokens and density.
        max_chunk_chars = 1500
        
        # Use sent_tokenize on the original content which has punctuation
        sentences = nltk.sent_tokenize(doc.content)
        chunks = []
        current_chunk = []
        current_length = 0
        
        for sentence in sentences:
            if current_length + len(sentence) > max_chunk_chars:
                chunks.append(" ".join(current_chunk))
                current_chunk = [sentence]
                current_length = len(sentence)
            else:
                current_chunk.append(sentence)
                current_length += len(sentence)
        if current_chunk:
            chunks.append(" ".join(current_chunk))
            
        print(f"Compressing {len(chunks)} chunks (Total length: {len(doc.content)} chars)...", file=sys.stderr)
        
        compressed_chunks = []
        for i, chunk in enumerate(chunks):
            try:
                # Clean the chunk individually before compression
                cleaned_chunk = cleaner.clean(chunk)
                
                # Check if cleaned chunk is empty
                if not cleaned_chunk.strip():
                    continue

                result = compressor.compress_prompt(
                    cleaned_chunk,
                    rate=0.5, 
                    force_tokens=['\n', '.', '?']
                )
                if isinstance(result, dict):
                    compressed_chunks.append(result.get('compressed_prompt', ''))
                else:
                    compressed_chunks.append(str(result))
            except Exception as e:
                print(f"Warning: Chunk {i+1}/{len(chunks)} compression failed ({e}). Keeping original.", file=sys.stderr)
                compressed_chunks.append(chunk)

        compressed_text = " ".join(compressed_chunks)
            
    except Exception as e:
        print(f"Warning: Compression failed ({e}). Returning original content.", file=sys.stderr)
        compressed_text = doc.content
    
    frontmatter = doc.citation_metadata.copy()
    frontmatter['title'] = doc.title
    frontmatter['urls'] = doc.urls
    if doc.author:
        frontmatter['author'] = doc.author
    if doc.published_date:
        frontmatter['published_date'] = doc.published_date

    yaml_frontmatter = yaml.dump(frontmatter, sort_keys=False)
    
    return f"---\n{yaml_frontmatter}---\n\n{compressed_text}"

def perform_deep_search(query: str) -> List[Dict[str, Any]]:
    """
    Uses paperscraper to find related papers from Arxiv and PubMed.
    """
    results = []
    
    # Arxiv
    try:
        print(f"Searching Arxiv for '{query}'...", file=sys.stderr)
        arxiv_df = paperscraper.arxiv.get_arxiv_papers_api(query, max_results=3)
        if not arxiv_df.empty:
            for _, row in arxiv_df.iterrows():
                results.append({
                    "title": row.get('title'),
                    "authors": row.get('authors'),
                    "source": "Arxiv",
                    "doi": row.get('doi')
                })
    except Exception as e:
        print(f"Arxiv search warning: {e}", file=sys.stderr)

    # PubMed
    try:
        print(f"Searching PubMed for '{query}'...", file=sys.stderr)
        # Note: PubMed might require more strict query formatting or fail on general terms
        pubmed_df = paperscraper.pubmed.get_pubmed_papers(query, max_results=3)
        if not pubmed_df.empty:
            for _, row in pubmed_df.iterrows():
                results.append({
                    "title": row.get('title'),
                    "authors": row.get('authors'),
                    "source": "PubMed",
                    "date": row.get('date')
                })
    except Exception as e:
         print(f"PubMed search warning: {e}", file=sys.stderr)

    return results

@app.command()
def ingest(
    source: str = typer.Argument(..., help="URL or path to PDF file"),
    deep_search: bool = typer.Option(False, "--deep-search", help="Enable deep search for academic sources"),
    enable_ocr: bool = typer.Option(False, "--ocr", help="Enable OCR for scanned PDFs"),
    output: Optional[str] = typer.Option(None, "--output", "-o", help="Specific output filename (ignoring folder structure) or directory.")
):
    """
    Ingest a document from a URL or PDF, clean, cite, and compress it.
    Outputs raw markdown to 'markdown/' and compressed content to 'compressed/'.
    """
    doc = None
    input_dir = os.getcwd() # Default
    
    # 1. Determine source type and extract
    if source.lower().startswith("http"):
        try:
            downloaded = fetch_url(source)
            if not downloaded:
                print(f"Error: Failed to fetch {source}", file=sys.stderr)
                raise typer.Exit(1)
            
            json_output = extract(downloaded, output_format='json')
            if json_output:
                meta = json.loads(json_output)
                doc = SourceDocument(
                    title=meta.get('title', 'Unknown Title'),
                    urls=[source],
                    author=meta.get('author'),
                    published_date=meta.get('date'),
                    content=meta.get('text', ''),
                    citation_metadata={}
                )
            else:
                text = extract(downloaded)
                doc = SourceDocument(
                    title="Unknown Title",
                    urls=[source],
                    content=text if text else "",
                    citation_metadata={}
                )
        except Exception as e:
            print(f"Error processing URL: {e}", file=sys.stderr)
            raise typer.Exit(1)

    elif os.path.exists(source) and source.lower().endswith(".pdf"):
        # Set input_dir to the PDF's directory to create sibling folders
        input_dir = os.path.dirname(os.path.abspath(source))
        if not input_dir:
            input_dir = os.getcwd()
            
        try:
            converter = PDFConverter(ocr_enabled=enable_ocr)
            content, extracted_meta = converter.to_markdown(source)
            
            file_url = f"file://{os.path.abspath(source)}"
            urls = [file_url]
            
            # Add extracted web URL if found
            if 'web_url' in extracted_meta:
                 urls.append(extracted_meta['web_url'])
                 print(f"Found URL in PDF: {extracted_meta['web_url']}", file=sys.stderr)

            doc = SourceDocument(
                title=extracted_meta.get('title', os.path.basename(source)), # Use extracted title if available
                urls=urls,
                author=extracted_meta.get('author'),
                content=content,
                citation_metadata=extracted_meta # Pass all extracted metadata
            )
            
            # Attempt URL discovery for local PDFs ONLY if we didn't find one in the PDF
            if 'web_url' not in extracted_meta:
                web_url = find_web_url(doc.title)
                if web_url:
                    doc.urls.append(web_url)
                    print(f"Discovered web URL: {web_url}", file=sys.stderr)
            
        except Exception as e:
            print(f"Error processing PDF: {e}", file=sys.stderr)
            raise typer.Exit(1)
    else:
        print("Error: Unsupported source type. Please provide a valid URL or a PDF file path.", file=sys.stderr)
        raise typer.Exit(1)

    if not doc or not doc.content:
        print("Error: No content extracted.", file=sys.stderr)
        raise typer.Exit(1)

    # 2. Deep Search (Optional)
    if deep_search:
        print(f"Performing deep search for related papers to '{doc.title}'...", file=sys.stderr)
        related = perform_deep_search(doc.title)
        if related:
            doc.citation_metadata['related_papers'] = related

    # 3. Compress and Cite
    final_output = compress_and_cite(doc)
    
    # 4. Save to Dual Folders
    # Define folder paths
    raw_md_dir = os.path.join(input_dir, "markdown")
    compressed_dir = os.path.join(input_dir, "compressed")
    
    os.makedirs(raw_md_dir, exist_ok=True)
    os.makedirs(compressed_dir, exist_ok=True)

    # Determine base filename
    if source.lower().startswith("http"):
        slug = source.split("//")[-1].replace("/", "_").replace(".", "_")
        base_filename = f"{slug}.md"
    else:
        base_filename = f"{os.path.splitext(os.path.basename(source))[0]}.md"
    
    # Override logic: If user provided specific output path (file or dir)
    # We will stick to the requested structure primarily, but 'output' flag complicates dual output.
    # PROPOSAL: If --output is provided, treat it as the COMPRESSED output path specifically, 
    # but still try to save raw markdown if possible, or just respect strict user intent?
    # Context: User asked for "create markdown folder... and place non-compressed... create compressed folder... place compressed"
    # So I will prioritize that structure. --output can override the compressed file location/name if absolutely needed,
    # or just serve as the base name. 
    # Let's keep it simple: Use base_filename derived from source, unless output is explicitly a filename.
    
    if output and not os.path.isdir(output):
        # If output is a file path, we use that for the compressed file
        # And infer the raw file path? Or just ignore raw saving?
        # Let's adhere to the new requirement of dual folders.
        # If user passes --output, we might assume they want that specific file. 
        # But the user SPECIFICALLY asked for the folder structure in their last prompt.
        # So I will assume the prompt overrides the previous flag implementation detail.
        # I'll use the flag to determine the *basename* if provided.
        base_filename = os.path.basename(output)
        if os.path.dirname(output):
             # If path provided, maybe change input_dir?
             # Let's fallback to the automatic structure as strictly requested.
             pass

    # Save Uncompressed Raw Markdown
    raw_path = os.path.join(raw_md_dir, base_filename)
    try:
        # Construct raw output with metadata but NO compression
        # We need YAML frontmatter for raw too? usually yes.
        frontmatter = doc.citation_metadata.copy()
        frontmatter['title'] = doc.title
        frontmatter['urls'] = doc.urls
        if doc.author:
            frontmatter['author'] = doc.author
        if doc.published_date:
            frontmatter['published_date'] = doc.published_date
        
        raw_yaml = yaml.dump(frontmatter, sort_keys=False)
        raw_content = f"---\n{raw_yaml}---\n\n{doc.content}"
        
        with open(raw_path, "w", encoding="utf-8") as f:
            f.write(raw_content)
        print(f"Saved raw markdown to '{raw_path}'")
    except Exception as e:
        print(f"Error writing raw markdown: {e}", file=sys.stderr)

    # Save Compressed Markdown
    compressed_path = os.path.join(compressed_dir, base_filename)
    try:
        with open(compressed_path, "w", encoding="utf-8") as f:
            f.write(final_output)
        print(f"Saved compressed markdown to '{compressed_path}'")
    except Exception as e:
        print(f"Error writing compressed file: {e}", file=sys.stderr)
        print(final_output) # Fallback

if __name__ == "__main__":
    app()
