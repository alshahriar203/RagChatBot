"""CLI subcommands. Each command is a thin shell that wires core services
(ingestion / retrieval / graph / vectorstore) to Typer + Rich. The core packages
must never import anything from here."""
