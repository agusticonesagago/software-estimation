"""Session 10 — full-text search column on chunks (lexical hybrid branch).

Revision ID: 0002_session10_fts
Revises: 0001_initial_schema
Create Date: 2026-12-12

Adds a STORED generated ``content_tsv`` column derived from ``content`` plus a
GIN index so hybrid retrieval can run a keyword (``ts_rank_cd``) branch beside
the vector branch and fuse both with RRF.

Text-search configuration is ``spanish`` per the Session 10 exercise brief.
The ``plainto_tsquery`` call in the lexical retriever MUST use the same
regconfig or the GIN index is bypassed.

The column is GENERATED ALWAYS … STORED: Postgres recomputes the tsvector on
every insert/update of ``content`` (no trigger to maintain).
"""

from __future__ import annotations

from typing import Sequence, Union

from alembic import op

revision: str = "0002_session10_fts"
down_revision: Union[str, None] = "0001_initial_schema"
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    """Add ``content_tsv`` STORED generated column and GIN index.

    :return: None.
    :raises: Propagates DDL errors from the database.
    """
    op.execute(
        "ALTER TABLE chunks ADD COLUMN content_tsv tsvector "
        "GENERATED ALWAYS AS (to_tsvector('spanish', content)) STORED"
    )
    op.create_index(
        "ix_chunks_content_tsv",
        "chunks",
        ["content_tsv"],
        postgresql_using="gin",
    )


def downgrade() -> None:
    """Drop the FTS index and generated column.

    :return: None.
    :raises: Propagates DDL errors from the database.
    """
    op.drop_index("ix_chunks_content_tsv", table_name="chunks")
    op.drop_column("chunks", "content_tsv")
