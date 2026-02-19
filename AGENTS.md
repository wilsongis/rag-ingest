# AGENTS.md

## Overview
`rag-ingest` is a utility for ingesting, cleaning, citing, and compressing external research materials.

## Usage
Run the CLI using `just run`.

### Commands
- `ingest`: Ingest a document from a URL or local file.

### Flags
- `--deep-search`: Enable deep research using `scholarly`.

## Output
The tool outputs a Markdown file with a YAML frontmatter block containing citation metadata.
