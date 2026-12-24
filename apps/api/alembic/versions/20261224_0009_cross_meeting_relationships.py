"""Enable cross-meeting temporal relationships.

Revision ID: 20261224_0009
Revises: 20260914_0008
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op


revision: str = "20261224_0009"
down_revision: str | None = "20260914_0008"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.drop_index(
        "ix_event_relationships_meeting",
        table_name="event_relationships",
    )

    op.drop_column(
        "event_relationships",
        "meeting_id",
    )


def downgrade() -> None:
    connection = op.get_bind()

    cross_meeting_count = connection.execute(
        sa.text(
            """
            SELECT COUNT(*)
            FROM event_relationships AS r
            JOIN events AS source
                ON source.id = r.source_event_id
            JOIN events AS target
                ON target.id = r.target_event_id
            WHERE source.meeting_id <> target.meeting_id
            """
        )
    ).scalar_one()

    if cross_meeting_count:
        raise RuntimeError(
            "Cannot downgrade while cross-meeting "
            "relationships exist."
        )

    op.add_column(
        "event_relationships",
        sa.Column(
            "meeting_id",
            sa.String(length=36),
            nullable=True,
        ),
    )

    op.execute(
        sa.text(
            """
            UPDATE event_relationships AS r
            SET meeting_id = e.meeting_id
            FROM events AS e
            WHERE e.id = r.source_event_id
            """
        )
    )

    op.alter_column(
        "event_relationships",
        "meeting_id",
        existing_type=sa.String(length=36),
        nullable=False,
    )

    op.create_foreign_key(
        "fk_event_relationships_meeting_id",
        "event_relationships",
        "meetings",
        ["meeting_id"],
        ["id"],
        ondelete="CASCADE",
    )

    op.create_index(
        "ix_event_relationships_meeting",
        "event_relationships",
        ["meeting_id"],
    )