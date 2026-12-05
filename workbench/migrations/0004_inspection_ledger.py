from django.db import migrations


class Migration(migrations.Migration):
    dependencies = [("workbench", "0003_upload_runattempt_cancel_requested_and_more")]
    operations = [migrations.RunSQL("""
        CREATE TABLE simpilot_inspections (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            dataset text NOT NULL, split text NOT NULL, spec text NOT NULL,
            histories text NOT NULL, attempt text NOT NULL, time text NOT NULL,
            legacy_key text UNIQUE
        );
        CREATE INDEX simpilot_inspections_dataset ON simpilot_inspections(dataset);
    """)]
