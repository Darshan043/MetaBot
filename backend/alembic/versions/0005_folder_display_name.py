"""folder display names

Revision ID: 0005
Revises: 0004
"""
from alembic import op
import sqlalchemy as sa

revision = "0005"
down_revision = "0004"
branch_labels = None
depends_on = None


def upgrade() -> None:
    with op.batch_alter_table("creative_folders") as batch:
        batch.add_column(sa.Column("name", sa.String(length=80), server_default="", nullable=False))
    op.execute("UPDATE creative_folders SET name = code WHERE name = ''")


def downgrade() -> None:
    with op.batch_alter_table("creative_folders") as batch:
        batch.drop_column("name")
