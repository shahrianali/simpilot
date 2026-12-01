from django.db import migrations

TABLES = ("datasetversion", "experimentspec", "run")
FORWARD = """
CREATE FUNCTION workbench_reject_update() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    RAISE EXCEPTION 'Frozen SimPilot records cannot be updated';
END; $$;
""" + "".join(f"""
CREATE TRIGGER reject_update BEFORE UPDATE ON workbench_{table}
FOR EACH ROW EXECUTE FUNCTION workbench_reject_update();
""" for table in TABLES)
REVERSE = "".join(f"DROP TRIGGER reject_update ON workbench_{t};" for t in TABLES)
REVERSE += "DROP FUNCTION workbench_reject_update();"


class Migration(migrations.Migration):
    dependencies = [("workbench", "0001_initial")]
    operations = [migrations.RunSQL(FORWARD, REVERSE)]
