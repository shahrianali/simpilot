import tempfile
from pathlib import Path
from django.test import TestCase
from django.core.files.uploadedfile import SimpleUploadedFile
from .models import Upload, ExperimentSpec


class GuidedImportTests(TestCase):
    def test_synthetic_mapping_and_custom_default(self):
        with tempfile.TemporaryDirectory() as tmp, self.settings(STORE=Path(tmp)):
            self.assertContains(self.client.get("/guide/"), "Map each column")
            response = self.client.post("/datasets/example/", follow=True)
            self.assertEqual([col["role"] for col in response.context["mapping"]],
                             ["id", "features", "categorical", "target"])
            item = Upload.objects.get()
            self.assertEqual(item.rows, 240)
            response = self.client.post("/experiments/", dict(dataset=item.pk, role_0="id",
                role_1="features", role_2="categorical", role_3="target", initial=20, batch=10,
                total=100, paired_seeds="11,29,47", units="MPa"))
            self.assertEqual(response.status_code, 302)
            self.assertEqual(ExperimentSpec.objects.get().config["columns"]["target"], "strength_mpa")
            raw = b"x,y\n" + b"1,2\n"*240
            custom = self.client.post("/datasets/", {"file":SimpleUploadedFile("mine.csv",raw)}, follow=True)
            self.assertEqual([col["role"] for col in custom.context["mapping"]], ["ignored","ignored"])
